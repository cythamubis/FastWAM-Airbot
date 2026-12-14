#!/usr/bin/env python3
"""Convert UMI ROS2 MCAP folders into a LeRobot v2.1 dataset.

This converter is intentionally separate from the FastWAM ROS2 converter because
the UMI recordings expose dual-arm TCP poses through VIO post-processed wrist
pose topics. EEF action columns are forward deltas, while gripper action columns
store the current normalized absolute opening to match the legacy ROS2 datasets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg
from rosbags.typesys.msg import normalize_msgtype


CODEBASE_VERSION = "v2.1"
DEFAULT_CHUNKS_SIZE = 1000
DEFAULT_DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
DEFAULT_VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
DEFAULT_SIDECAR_VIDEO_PATH = "sidecars/videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
DEFAULT_INPUT_ROOTS = (
    Path("/DATA/disk1/shared/mcap0624"),
    Path("/DATA/disk1/shared/mcap0625"),
)
DEFAULT_SYNC_TOLERANCE_MS = 100.0
DEFAULT_FPS = 30
POSE_INTERPOLATION_ORDER = 3

VIDEO_TOPICS = {
    "observation.images.head_left": "/robot/camera/head/left/video_encoded",
    "observation.images.left_wrist_left": "/robot/camera/left_wrist/left/video_encoded",
    "observation.images.right_wrist_left": "/robot/camera/right_wrist/left/video_encoded",
}
SIDECAR_VIDEO_TOPICS = {
    "observation.images.head_right": "/robot/camera/head/right/video_encoded",
    "observation.images.left_wrist_right": "/robot/camera/left_wrist/right/video_encoded",
    "observation.images.right_wrist_right": "/robot/camera/right_wrist/right/video_encoded",
}
POSE_TOPICS = {
    "left": "/robot/camera/left_wrist/left/pose",
    "right": "/robot/camera/right_wrist/left/pose",
}
GRIPPER_TOPICS = {
    "left": "/robot/left_gripper/joint_state",
    "right": "/robot/right_gripper/joint_state",
}
ANCHOR_VIDEO_KEY = "observation.images.head_left"


@dataclass(frozen=True)
class VideoRecord:
    timestamp_ns: int
    bag_timestamp_ns: int
    frame_id: str
    format: str
    data: bytes
    source_index: int


@dataclass(frozen=True)
class PoseStream:
    timestamps_ns: np.ndarray
    xyz: np.ndarray
    euler_unwrapped: np.ndarray
    quat_xyzw: np.ndarray


@dataclass(frozen=True)
class GripperStream:
    timestamps_ns: np.ndarray
    position: np.ndarray


@dataclass
class RawEpisode:
    mcap_path: Path
    episode_id: str
    videos: dict[str, list[VideoRecord]]
    poses: dict[str, PoseStream]
    grippers: dict[str, GripperStream]


@dataclass
class EpisodeBuild:
    episode_index: int
    source_mcap_name: str
    source_episode_id: str
    length: int
    timestamps: np.ndarray
    state: np.ndarray
    action: np.ndarray
    stats: dict[str, dict[str, np.ndarray]]
    video_keys: tuple[str, ...]
    sidecar_video_keys: tuple[str, ...]
    report: dict[str, Any]


@dataclass
class EpisodeSummary:
    episode_index: int
    source_mcap_name: str
    source_episode_id: str
    length: int
    stats: dict[str, dict[str, np.ndarray]]
    report: dict[str, Any]


@dataclass
class EpisodeWorkerResult:
    source_position: int
    build: EpisodeBuild


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert UMI MCAP episode folders into LeRobot v2.1. The output is RGB-anchored: "
            "UMI VIO post-processed TCP poses are locally cubic-interpolated to head-left RGB timestamps."
        )
    )
    parser.add_argument(
        "--input-roots",
        type=Path,
        nargs="+",
        default=list(DEFAULT_INPUT_ROOTS),
        help="Episode roots containing *_with_pose.mcap folders.",
    )
    parser.add_argument("--output-root", type=Path, required=True, help="LeRobot dataset root to create.")
    parser.add_argument("--task-text", type=str, required=True, help="Unified task text for meta/tasks.jsonl.")
    parser.add_argument("--repo-id", type=str, default="zoyo/umi_lerobot_v21")
    parser.add_argument("--robot-type", type=str, default="umi_dual_arm")
    parser.add_argument(
        "--gripper-open-is",
        choices=("min", "max"),
        required=True,
        help=(
            "Which raw gripper position means open. Output gripper state is normalized to "
            "0=closed, 1=open using global per-side min/max."
        ),
    )
    parser.add_argument("--max-sync-offset-ms", type=float, default=DEFAULT_SYNC_TOLERANCE_MS)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Nominal output video fps metadata.")
    parser.add_argument("--min-frames", type=int, default=8, help="Skip episodes shorter than this after alignment.")
    parser.add_argument("--skip-count", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of episode conversion workers. Use >1 to parallelize RGB decode/encode across episodes.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--video-codec", type=str, default="h264", choices=("h264", "libx264", "mpeg4"))
    parser.add_argument("--video-crf", type=int, default=23)
    parser.add_argument("--video-gop", type=int, default=2)
    parser.add_argument(
        "--video-shortfall-policy",
        choices=("trim", "skip"),
        default="trim",
        help=(
            "What to do if a selected video stream decodes fewer frames than RGB anchors. "
            "trim drops anchor frames outside the common decodable video range; "
            "skip raises and skips the episode."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--archive",
        choices=("none", "tar", "tar.gz"),
        default="none",
        help="Optionally archive the completed dataset next to output-root. Default: none.",
    )
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    return parser.parse_args()


def natural_sort_key(value: str) -> list[int | str]:
    parts = re.split(r"(\d+)", value)
    key: list[int | str] = []
    for part in parts:
        if not part:
            continue
        key.append(int(part) if part.isdigit() else part.lower())
    return key


def find_episode_mcaps(input_roots: list[Path]) -> list[Path]:
    mcaps: list[Path] = []
    for root in input_roots:
        if not root.is_dir():
            raise FileNotFoundError(f"input root not found: {root}")
        mcaps.extend(root.glob("*/*_with_pose.mcap/*_with_pose.mcap_0.mcap"))
    return sorted(mcaps, key=lambda path: natural_sort_key(str(path)))


def split_msgdef_sections(msgdef: str, root_name: str) -> list[tuple[str, str]]:
    parts = msgdef.split("\n================================================================================\n")
    sections: list[tuple[str, str]] = []
    for index, part in enumerate(parts):
        lines = part.splitlines()
        section_name = root_name
        if lines and lines[0].startswith("MSG: "):
            section_name = normalize_msgtype(lines[0][5:].strip())
            lines = lines[1:]
        elif index == 0:
            section_name = root_name
        body = "\n".join(line for line in lines if not line.lstrip().startswith("#")).strip()
        if body:
            sections.append((section_name, body + "\n"))
    return sections


def ensure_custom_types_registered(reader: Reader, typestore: Any) -> None:
    for conn in reader.connections:
        normalized = normalize_msgtype(conn.msgtype)
        if normalized in typestore.types or not conn.msgdef.data:
            continue
        for section_name, section_body in split_msgdef_sections(conn.msgdef.data, root_name=normalized):
            if section_name in typestore.types:
                continue
            typestore.register(get_types_from_msg(section_body, section_name))


def stamp_to_ns(stamp: Any) -> int:
    return int(getattr(stamp, "sec", 0)) * 1_000_000_000 + int(getattr(stamp, "nanosec", 0))


def message_timestamp_ns(message: Any, fallback_ns: int) -> int:
    if hasattr(message, "header") and hasattr(message.header, "stamp"):
        return stamp_to_ns(message.header.stamp)
    if hasattr(message, "timestamp"):
        return stamp_to_ns(message.timestamp)
    return int(fallback_ns)


def extract_frame_id(message: Any) -> str:
    if hasattr(message, "header") and hasattr(message.header, "frame_id"):
        return str(message.header.frame_id)
    if hasattr(message, "frame_id"):
        return str(message.frame_id)
    return ""


def quaternion_xyzw_to_euler_xyz(quat_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_xyzw, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm <= 0:
        return np.zeros(3, dtype=np.float32)
    x, y, z, w = q / norm
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return np.asarray([roll, pitch, yaw], dtype=np.float32)


def wrap_angle_delta(delta: np.ndarray) -> np.ndarray:
    return ((delta + np.pi) % (2.0 * np.pi) - np.pi).astype(np.float32, copy=False)


def make_pose_stream(records: list[tuple[int, np.ndarray, np.ndarray]]) -> PoseStream:
    records = sorted(records, key=lambda item: item[0])
    timestamps = np.asarray([item[0] for item in records], dtype=np.int64)
    xyz = np.asarray([item[1] for item in records], dtype=np.float32)
    quat = np.asarray([item[2] for item in records], dtype=np.float32)
    euler = np.stack([quaternion_xyzw_to_euler_xyz(q) for q in quat], axis=0)
    euler_unwrapped = np.unwrap(euler.astype(np.float64), axis=0).astype(np.float32)
    return PoseStream(timestamps_ns=timestamps, xyz=xyz, euler_unwrapped=euler_unwrapped, quat_xyzw=quat)


def make_gripper_stream(records: list[tuple[int, float]]) -> GripperStream:
    records = sorted(records, key=lambda item: item[0])
    return GripperStream(
        timestamps_ns=np.asarray([item[0] for item in records], dtype=np.int64),
        position=np.asarray([item[1] for item in records], dtype=np.float32),
    )


def read_raw_episode(mcap_path: Path) -> RawEpisode:
    video_topics_by_topic = {topic: key for key, topic in {**VIDEO_TOPICS, **SIDECAR_VIDEO_TOPICS}.items()}
    pose_topics_by_topic = {topic: side for side, topic in POSE_TOPICS.items()}
    gripper_topics_by_topic = {topic: side for side, topic in GRIPPER_TOPICS.items()}
    wanted_topics = set(video_topics_by_topic) | set(pose_topics_by_topic) | set(gripper_topics_by_topic)

    videos: dict[str, list[VideoRecord]] = {key: [] for key in [*VIDEO_TOPICS, *SIDECAR_VIDEO_TOPICS]}
    pose_records: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {"left": [], "right": []}
    gripper_records: dict[str, list[tuple[int, float]]] = {"left": [], "right": []}

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    with Reader(mcap_path) as reader:
        ensure_custom_types_registered(reader, typestore)
        connections = [conn for conn in reader.connections if conn.topic in wanted_topics]
        source_index_by_topic: dict[str, int] = {}
        for conn, bag_timestamp_ns, raw in reader.messages(connections=connections):
            topic = conn.topic
            normalized = normalize_msgtype(conn.msgtype)
            message = typestore.deserialize_cdr(raw, normalized)
            timestamp_ns = message_timestamp_ns(message, int(bag_timestamp_ns))
            source_index = source_index_by_topic.get(topic, 0)
            source_index_by_topic[topic] = source_index + 1

            video_key = video_topics_by_topic.get(topic)
            if video_key is not None:
                videos[video_key].append(
                    VideoRecord(
                        timestamp_ns=timestamp_ns,
                        bag_timestamp_ns=int(bag_timestamp_ns),
                        frame_id=extract_frame_id(message),
                        format=str(message.format).lower().strip(),
                        data=np.asarray(message.data, dtype=np.uint8).tobytes(),
                        source_index=source_index,
                    )
                )
                continue

            side = pose_topics_by_topic.get(topic)
            if side is not None:
                position = message.pose.position
                orientation = message.pose.orientation
                xyz = np.asarray([position.x, position.y, position.z], dtype=np.float32)
                quat = np.asarray([orientation.x, orientation.y, orientation.z, orientation.w], dtype=np.float32)
                pose_records[side].append((timestamp_ns, xyz, quat))
                continue

            side = gripper_topics_by_topic.get(topic)
            if side is not None:
                pos = np.asarray(message.position, dtype=np.float32)
                if pos.size > 0:
                    gripper_records[side].append((timestamp_ns, float(pos[0])))

    missing = [key for key, records in videos.items() if not records]
    missing.extend([f"{side}_pose" for side, records in pose_records.items() if len(records) < 4])
    missing.extend([f"{side}_gripper" for side, records in gripper_records.items() if not records])
    if missing:
        raise ValueError(f"missing required streams: {missing}")

    episode_id = mcap_path.parents[1].name
    return RawEpisode(
        mcap_path=mcap_path,
        episode_id=episode_id,
        videos=videos,
        poses={side: make_pose_stream(records) for side, records in pose_records.items()},
        grippers={side: make_gripper_stream(records) for side, records in gripper_records.items()},
    )


def read_gripper_minmax(mcap_path: Path) -> dict[str, tuple[float, float, int]]:
    gripper_topics_by_topic = {topic: side for side, topic in GRIPPER_TOPICS.items()}
    mins = {"left": math.inf, "right": math.inf}
    maxs = {"left": -math.inf, "right": -math.inf}
    counts = {"left": 0, "right": 0}

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    with Reader(mcap_path) as reader:
        ensure_custom_types_registered(reader, typestore)
        connections = [conn for conn in reader.connections if conn.topic in gripper_topics_by_topic]
        for conn, _bag_timestamp_ns, raw in reader.messages(connections=connections):
            message = typestore.deserialize_cdr(raw, normalize_msgtype(conn.msgtype))
            pos = np.asarray(message.position, dtype=np.float32)
            if pos.size == 0:
                continue
            side = gripper_topics_by_topic[conn.topic]
            value = float(pos[0])
            mins[side] = min(mins[side], value)
            maxs[side] = max(maxs[side], value)
            counts[side] += 1

    return {
        side: (mins[side], maxs[side], counts[side])
        for side in ("left", "right")
        if counts[side] > 0
    }


def nearest_indices(sorted_timestamps_ns: np.ndarray, targets_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if sorted_timestamps_ns.ndim != 1 or sorted_timestamps_ns.size == 0:
        raise ValueError("nearest_indices requires a non-empty 1D timestamp array")
    positions = np.searchsorted(sorted_timestamps_ns, targets_ns)
    right = np.clip(positions, 0, sorted_timestamps_ns.size - 1)
    left = np.clip(positions - 1, 0, sorted_timestamps_ns.size - 1)
    right_diff = np.abs(sorted_timestamps_ns[right] - targets_ns)
    left_diff = np.abs(sorted_timestamps_ns[left] - targets_ns)
    use_left = left_diff <= right_diff
    indices = np.where(use_left, left, right).astype(np.int64)
    diffs = np.where(use_left, left_diff, right_diff).astype(np.int64)
    return indices, diffs


def local_cubic_interpolate(
    source_timestamps_ns: np.ndarray,
    values: np.ndarray,
    target_timestamps_ns: np.ndarray,
) -> np.ndarray:
    source_timestamps = np.asarray(source_timestamps_ns, dtype=np.int64)
    target_timestamps = np.asarray(target_timestamps_ns, dtype=np.int64)
    value_array = np.asarray(values, dtype=np.float64)
    original_ndim = value_array.ndim
    if value_array.ndim == 1:
        value_array = value_array[:, None]
    if source_timestamps.ndim != 1 or source_timestamps.size == 0:
        raise ValueError("local_cubic_interpolate requires non-empty 1D source timestamps")
    if target_timestamps.ndim != 1:
        raise ValueError("local_cubic_interpolate requires 1D target timestamps")
    if value_array.shape[0] != source_timestamps.shape[0]:
        raise ValueError("local_cubic_interpolate timestamp/value length mismatch")
    if np.any(np.diff(source_timestamps) < 0):
        raise ValueError("local_cubic_interpolate source timestamps must be nondecreasing")

    unique_timestamps, inverse, counts = np.unique(source_timestamps, return_inverse=True, return_counts=True)
    if unique_timestamps.shape[0] != source_timestamps.shape[0]:
        totals = np.zeros((unique_timestamps.shape[0], value_array.shape[1]), dtype=np.float64)
        np.add.at(totals, inverse, value_array)
        value_array = totals / counts[:, None]
        source_timestamps = unique_timestamps

    origin_ns = int(source_timestamps[0])
    source_seconds = (source_timestamps - origin_ns).astype(np.float64) / 1e9
    target_seconds = (target_timestamps - origin_ns).astype(np.float64) / 1e9

    out = np.zeros((target_seconds.shape[0], value_array.shape[1]), dtype=np.float64)
    sample_count = source_seconds.shape[0]
    fit_count = min(POSE_INTERPOLATION_ORDER + 1, sample_count)
    for out_idx, target_s in enumerate(target_seconds):
        insert_at = int(np.searchsorted(source_seconds, target_s))
        start = insert_at - fit_count // 2
        start = max(0, min(start, sample_count - fit_count))
        end = start + fit_count
        x = source_seconds[start:end] - target_s
        for dim in range(value_array.shape[1]):
            y = value_array[start:end, dim]
            degree = min(POSE_INTERPOLATION_ORDER, fit_count - 1)
            coeff = np.polyfit(x, y, degree)
            out[out_idx, dim] = np.polyval(coeff, 0.0)
    if original_ndim == 1:
        return out[:, 0].astype(np.float32)
    return out.astype(np.float32)


def linear_interpolate(source_timestamps_ns: np.ndarray, values: np.ndarray, targets_ns: np.ndarray) -> np.ndarray:
    source_timestamps = np.asarray(source_timestamps_ns, dtype=np.int64)
    target_timestamps = np.asarray(targets_ns, dtype=np.int64)
    value_array = np.asarray(values, dtype=np.float64)
    original_ndim = value_array.ndim
    if value_array.ndim == 1:
        value_array = value_array[:, None]
    if source_timestamps.ndim != 1 or source_timestamps.size == 0:
        raise ValueError("linear_interpolate requires non-empty 1D source timestamps")
    if target_timestamps.ndim != 1:
        raise ValueError("linear_interpolate requires 1D target timestamps")
    if value_array.shape[0] != source_timestamps.shape[0]:
        raise ValueError("linear_interpolate timestamp/value length mismatch")
    if np.any(np.diff(source_timestamps) < 0):
        raise ValueError("linear_interpolate source timestamps must be nondecreasing")

    unique_timestamps, inverse, counts = np.unique(source_timestamps, return_inverse=True, return_counts=True)
    if unique_timestamps.shape[0] != source_timestamps.shape[0]:
        totals = np.zeros((unique_timestamps.shape[0], value_array.shape[1]), dtype=np.float64)
        np.add.at(totals, inverse, value_array)
        value_array = totals / counts[:, None]
        source_timestamps = unique_timestamps

    origin_ns = int(source_timestamps[0])
    source_seconds = (source_timestamps - origin_ns).astype(np.float64) / 1e9
    target_seconds = (target_timestamps - origin_ns).astype(np.float64) / 1e9
    out = np.stack(
        [np.interp(target_seconds, source_seconds, value_array[:, dim]) for dim in range(value_array.shape[1])],
        axis=1,
    ).astype(np.float32)
    if original_ndim == 1:
        return out[:, 0]
    return out


def select_aligned_targets(
    raw: RawEpisode,
    *,
    tolerance_ns: int,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    anchor_records = raw.videos[ANCHOR_VIDEO_KEY]
    anchor_timestamps = np.asarray([record.timestamp_ns for record in anchor_records], dtype=np.int64)
    all_video_keys = [*VIDEO_TOPICS.keys(), *SIDECAR_VIDEO_TOPICS.keys()]
    video_timestamps_by_key = {
        key: np.asarray([record.timestamp_ns for record in raw.videos[key]], dtype=np.int64)
        for key in all_video_keys
    }

    min_valid_ts = max(
        int(raw.poses["left"].timestamps_ns[0]),
        int(raw.poses["right"].timestamps_ns[0]),
        int(raw.grippers["left"].timestamps_ns[0]),
        int(raw.grippers["right"].timestamps_ns[0]),
    )
    max_valid_ts = min(
        int(raw.poses["left"].timestamps_ns[-1]),
        int(raw.poses["right"].timestamps_ns[-1]),
        int(raw.grippers["left"].timestamps_ns[-1]),
        int(raw.grippers["right"].timestamps_ns[-1]),
    )
    in_range = (anchor_timestamps >= min_valid_ts) & (anchor_timestamps <= max_valid_ts)
    target_timestamps = anchor_timestamps[in_range]
    report: dict[str, Any] = {
        "anchor_video_key": ANCHOR_VIDEO_KEY,
        "anchor_source_frames": int(anchor_timestamps.shape[0]),
        "valid_time_range_ns": [min_valid_ts, max_valid_ts],
        "dropped_outside_pose_or_gripper_range": int(anchor_timestamps.shape[0] - target_timestamps.shape[0]),
        "max_sync_offset_ms": float(tolerance_ns / 1e6),
        "video_sync": {},
    }
    if target_timestamps.size == 0:
        raise ValueError("no RGB anchor frames inside pose/gripper valid range")

    selected_indices: dict[str, np.ndarray] = {}
    keep = np.ones(target_timestamps.shape[0], dtype=bool)
    for key in all_video_keys:
        indices, diffs = nearest_indices(video_timestamps_by_key[key], target_timestamps)
        selected_indices[key] = indices
        keep &= diffs <= tolerance_ns
        report["video_sync"][key] = {
            "source_frames": int(video_timestamps_by_key[key].shape[0]),
            "max_offset_ms_before_filter": float(diffs.max() / 1e6) if diffs.size else 0.0,
            "mean_offset_ms_before_filter": float(diffs.mean() / 1e6) if diffs.size else 0.0,
        }

    dropped_by_sync = int(target_timestamps.shape[0] - int(keep.sum()))
    target_timestamps = target_timestamps[keep]
    selected_indices = {key: indices[keep] for key, indices in selected_indices.items()}
    report["dropped_by_video_sync"] = dropped_by_sync
    report["output_frames"] = int(target_timestamps.shape[0])
    if target_timestamps.size == 0:
        raise ValueError("all RGB anchor frames failed video sync tolerance")
    return target_timestamps, selected_indices, report


def iter_decoded_video_frames(records: list[VideoRecord]):
    """Yield decoded frames with the source MCAP message index that produced them."""
    if not records:
        raise ValueError("cannot decode an empty video stream")
    decoder = av.CodecContext.create(codec_name_from_format(records[0].format), "r")
    seen_source_indices: set[int] = set()

    def frame_with_source_index(frame: av.VideoFrame) -> tuple[int, av.VideoFrame]:
        if frame.pts is None:
            raise ValueError("decoded video frame is missing the source-index PTS")
        source_index = int(frame.pts)
        if not (0 <= source_index < len(records)):
            raise ValueError(
                f"decoded video frame source index out of range: index={source_index}, records={len(records)}"
            )
        if source_index in seen_source_indices:
            raise ValueError(f"multiple decoded video frames mapped to source index {source_index}")
        seen_source_indices.add(source_index)
        return source_index, frame

    for source_index, record in enumerate(records):
        packet = av.Packet(record.data)
        # Foxglove CompressedVideo stores one access unit per MCAP message. Carry
        # that message index through FFmpeg so packet loss does not shift every
        # subsequent decoded frame onto the wrong source timestamp.
        packet.pts = source_index
        packet.dts = source_index
        packet.time_base = Fraction(1, 1)
        try:
            frames = decoder.decode(packet)
        except av.error.InvalidDataError:
            continue
        for frame in frames:
            yield frame_with_source_index(frame)

    for frame in decoder.decode(None):
        yield frame_with_source_index(frame)


def decodable_video_source_indices(records: list[VideoRecord]) -> np.ndarray:
    return np.asarray(
        [source_index for source_index, _frame in iter_decoded_video_frames(records)],
        dtype=np.int64,
    )


def count_decodable_video_frames(records: list[VideoRecord]) -> int:
    return int(decodable_video_source_indices(records).shape[0])


def trim_targets_to_decodable_videos(
    *,
    raw: RawEpisode,
    target_timestamps_ns: np.ndarray,
    selected_indices: dict[str, np.ndarray],
    report: dict[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    all_video_keys = [*VIDEO_TOPICS.keys(), *SIDECAR_VIDEO_TOPICS.keys()]
    decoded_source_indices = {
        key: decodable_video_source_indices(raw.videos[key])
        for key in all_video_keys
    }
    keep = np.ones(target_timestamps_ns.shape[0], dtype=bool)
    dropped_by_key: dict[str, int] = {}
    for key in all_video_keys:
        key_keep = np.isin(selected_indices[key], decoded_source_indices[key])
        dropped_by_key[key] = int(key_keep.shape[0] - int(key_keep.sum()))
        keep &= key_keep

    trimmed_timestamps = target_timestamps_ns[keep]
    trimmed_indices = {key: indices[keep] for key, indices in selected_indices.items()}
    report["video_decoded_range_trim"] = {
        "decoded_frame_counts": {
            key: int(indices.shape[0])
            for key, indices in decoded_source_indices.items()
        },
        "mapping": "decoded frame PTS preserves the original MCAP video-message source index",
        "dropped_frames": int(target_timestamps_ns.shape[0] - trimmed_timestamps.shape[0]),
        "dropped_frames_by_video_key": dropped_by_key,
        "output_frames_after_trim": int(trimmed_timestamps.shape[0]),
    }
    if trimmed_timestamps.size == 0:
        raise ValueError("all RGB anchor frames were outside decodable video range")
    return trimmed_timestamps, trimmed_indices, report


def scan_gripper_ranges(mcap_paths: list[Path]) -> dict[str, dict[str, float]]:
    mins = {"left": math.inf, "right": math.inf}
    maxs = {"left": -math.inf, "right": -math.inf}
    counts = {"left": 0, "right": 0}
    for index, mcap_path in enumerate(mcap_paths, start=1):
        side_ranges = read_gripper_minmax(mcap_path)
        for side, (side_min, side_max, side_count) in side_ranges.items():
            mins[side] = min(mins[side], side_min)
            maxs[side] = max(maxs[side], side_max)
            counts[side] += side_count
        print(f"[SCAN] {index}/{len(mcap_paths)} {mcap_path.parents[1].name}", flush=True)
    ranges: dict[str, dict[str, float]] = {}
    for side in ("left", "right"):
        if counts[side] == 0 or not math.isfinite(mins[side]) or not math.isfinite(maxs[side]):
            raise ValueError(f"no gripper samples for side={side}")
        ranges[side] = {"min": mins[side], "max": maxs[side], "count": counts[side]}
    return ranges


def normalize_gripper(raw_values: np.ndarray, side: str, ranges: dict[str, dict[str, float]], open_is: str) -> np.ndarray:
    lo = float(ranges[side]["min"])
    hi = float(ranges[side]["max"])
    denom = hi - lo
    if denom <= 1e-9:
        return np.zeros_like(raw_values, dtype=np.float32)
    if open_is == "max":
        normalized = (raw_values - lo) / denom
    else:
        normalized = (hi - raw_values) / denom
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def build_state_and_action(
    raw: RawEpisode,
    target_timestamps_ns: np.ndarray,
    *,
    gripper_ranges: dict[str, dict[str, float]],
    gripper_open_is: str,
) -> tuple[np.ndarray, np.ndarray]:
    side_arrays: list[np.ndarray] = []
    for side in ("left", "right"):
        pose = raw.poses[side]
        xyz = local_cubic_interpolate(pose.timestamps_ns, pose.xyz, target_timestamps_ns)
        euler = local_cubic_interpolate(pose.timestamps_ns, pose.euler_unwrapped, target_timestamps_ns)
        grip_raw = linear_interpolate(
            raw.grippers[side].timestamps_ns,
            raw.grippers[side].position,
            target_timestamps_ns,
        )
        grip = normalize_gripper(grip_raw, side, gripper_ranges, gripper_open_is)[:, None]
        side_arrays.append(np.concatenate([xyz, euler, grip], axis=1).astype(np.float32, copy=False))

    state = np.concatenate(side_arrays, axis=1).astype(np.float32, copy=False)
    action = np.zeros_like(state, dtype=np.float32)
    if state.shape[0] > 1:
        action[:-1] = state[1:] - state[:-1]
        action[:-1, 3:6] = wrap_angle_delta(state[1:, 3:6] - state[:-1, 3:6])
        action[:-1, 10:13] = wrap_angle_delta(state[1:, 10:13] - state[:-1, 10:13])
    action[:, 6] = state[:, 6]
    action[:, 13] = state[:, 13]
    return state, action


def codec_name_from_format(fmt: str) -> str:
    text = fmt.lower().strip()
    if text in {"h264", "h265", "hevc", "vp9", "av1"}:
        return "h265" if text == "hevc" else text
    raise ValueError(f"unsupported video format: {fmt}")


def output_codec(codec: str) -> str:
    return "h264" if codec == "libx264" else codec


def encode_selected_video(
    *,
    records: list[VideoRecord],
    selected_indices: np.ndarray,
    output_path: Path,
    fps: int,
    args: argparse.Namespace,
    rotate_180: bool = False,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    selected_by_source: dict[int, int] = {}
    if np.any(np.diff(selected_indices) < 0):
        raise ValueError(f"selected video source indices must be nondecreasing: {output_path}")
    for source_index in selected_indices.tolist():
        selected_by_source[int(source_index)] = selected_by_source.get(int(source_index), 0) + 1

    container: av.container.OutputContainer | None = None
    stream: av.video.stream.VideoStream | None = None
    written = 0
    expected_frames = int(selected_indices.shape[0])

    def write_rgb_frame(rgb: np.ndarray, repeat: int) -> None:
        nonlocal container, stream, written
        if rotate_180:
            rgb = np.ascontiguousarray(rgb[::-1, ::-1, :])
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        if container is None:
            container = av.open(str(tmp_path), "w", format="mp4")
            stream = container.add_stream(
                output_codec(args.video_codec),
                rate=fps,
                options={"crf": str(args.video_crf), "g": str(args.video_gop)},
            )
            stream.width = frame.width
            stream.height = frame.height
            stream.pix_fmt = "yuv420p"
            stream.time_base = Fraction(1, fps)
        assert container is not None and stream is not None
        for _ in range(repeat):
            for packet in stream.encode(frame):
                container.mux(packet)
            written += 1

    def consume_decoded_frame(source_index: int, decoded_frame: av.VideoFrame) -> None:
        rgb = decoded_frame.to_ndarray(format="rgb24")
        repeat = selected_by_source.get(source_index, 0)
        if repeat > 0:
            write_rgb_frame(rgb, repeat)

    try:
        for source_index, frame in iter_decoded_video_frames(records):
            consume_decoded_frame(source_index, frame)

        if written < expected_frames:
            raise ValueError(
                f"decoded fewer selected frames for {output_path}: "
                f"encoded={written}, expected={expected_frames}"
            )
        if written > expected_frames:
            raise RuntimeError(f"encoded too many frames for {output_path}: encoded={written}, expected={expected_frames}")

        if container is None or stream is None:
            raise RuntimeError(f"no frames encoded for {output_path}")
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        tmp_path.replace(output_path)
    except Exception:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return written


def feature_stats(array: np.ndarray, *, keepdims: bool) -> dict[str, np.ndarray]:
    arr = np.asarray(array)
    if arr.ndim == 1:
        values = arr[:, None]
    else:
        values = arr.reshape(arr.shape[0], -1)
    stats = {
        "min": np.min(values, axis=0),
        "max": np.max(values, axis=0),
        "mean": np.mean(values, axis=0),
        "std": np.std(values, axis=0),
        "count": np.asarray([arr.shape[0]], dtype=np.int64),
    }
    if keepdims:
        stats = {
            key: value.reshape(1).astype(np.float32 if key != "count" else np.int64)
            for key, value in stats.items()
        }
    else:
        stats = {
            key: value.astype(np.float32 if key != "count" else np.int64, copy=False)
            for key, value in stats.items()
        }
    return stats


def build_stats(
    *,
    timestamps: np.ndarray,
    episode_index: int,
    global_start_index: int,
    state: np.ndarray,
    action: np.ndarray,
    video_keys: tuple[str, ...],
) -> dict[str, dict[str, np.ndarray]]:
    length = int(state.shape[0])
    stats = {
        "timestamp": feature_stats(timestamps.astype(np.float32), keepdims=True),
        "frame_index": feature_stats(np.arange(length, dtype=np.int64), keepdims=True),
        "episode_index": feature_stats(np.full((length,), episode_index, dtype=np.int64), keepdims=True),
        "index": feature_stats(np.arange(global_start_index, global_start_index + length, dtype=np.int64), keepdims=True),
        "coarse_task_index": feature_stats(np.zeros((length,), dtype=np.int64), keepdims=True),
        "task_index": feature_stats(np.zeros((length,), dtype=np.int64), keepdims=True),
        "coarse_quality_index": feature_stats(np.zeros((length,), dtype=np.int64), keepdims=True),
        "quality_index": feature_stats(np.zeros((length,), dtype=np.int64), keepdims=True),
        "observation.state": feature_stats(state, keepdims=False),
        "action": feature_stats(action, keepdims=False),
    }
    for video_key in video_keys:
        stats[video_key] = {
            "min": np.zeros((3, 1, 1), dtype=np.float32),
            "max": np.ones((3, 1, 1), dtype=np.float32),
            "mean": np.full((3, 1, 1), 0.5, dtype=np.float32),
            "std": np.full((3, 1, 1), 0.5, dtype=np.float32),
            "count": np.asarray([length], dtype=np.int64),
        }
    return stats


def state_names() -> list[str]:
    names: list[str] = []
    for side in ("left", "right"):
        names.extend(
            [
                f"{side}_eef_x",
                f"{side}_eef_y",
                f"{side}_eef_z",
                f"{side}_eef_roll",
                f"{side}_eef_pitch",
                f"{side}_eef_yaw",
                f"{side}_gripper_open",
            ]
        )
    return names


def action_names() -> list[str]:
    names: list[str] = []
    for side in ("left", "right"):
        names.extend(
            [
                f"{side}_delta_x",
                f"{side}_delta_y",
                f"{side}_delta_z",
                f"{side}_delta_roll",
                f"{side}_delta_pitch",
                f"{side}_delta_yaw",
                f"{side}_gripper_open",
            ]
        )
    return names


def build_arrow_schema(state_dim: int, action_dim: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("timestamp", pa.float32()),
            pa.field("frame_index", pa.int64()),
            pa.field("episode_index", pa.int64()),
            pa.field("index", pa.int64()),
            pa.field("task_index", pa.int64()),
            pa.field("coarse_task_index", pa.int64()),
            pa.field("quality_index", pa.int64()),
            pa.field("coarse_quality_index", pa.int64()),
            pa.field("observation.state", pa.list_(pa.float32(), list_size=state_dim)),
            pa.field("action", pa.list_(pa.float32(), list_size=action_dim)),
        ]
    )


def array_for_column(value: Any, dtype: pa.DataType) -> pa.Array:
    if pa.types.is_fixed_size_list(dtype):
        return pa.array(np.asarray(value).tolist(), type=dtype)
    return pa.array(value, type=dtype)


def write_episode_parquet(root: Path, build: EpisodeBuild, global_start_index: int) -> None:
    length = build.length
    rows: dict[str, Any] = {
        "timestamp": build.timestamps.astype(np.float32),
        "frame_index": np.arange(length, dtype=np.int64),
        "episode_index": np.full((length,), build.episode_index, dtype=np.int64),
        "index": np.arange(global_start_index, global_start_index + length, dtype=np.int64),
        "task_index": np.zeros((length,), dtype=np.int64),
        "coarse_task_index": np.zeros((length,), dtype=np.int64),
        "quality_index": np.zeros((length,), dtype=np.int64),
        "coarse_quality_index": np.zeros((length,), dtype=np.int64),
        "observation.state": build.state.astype(np.float32, copy=False),
        "action": build.action.astype(np.float32, copy=False),
    }
    schema = build_arrow_schema(build.state.shape[1], build.action.shape[1])
    arrays = [array_for_column(rows[name], schema.field(name).type) for name in schema.names]
    table = pa.Table.from_arrays(arrays, schema=schema)
    path = root / DEFAULT_DATA_PATH.format(
        episode_chunk=build.episode_index // DEFAULT_CHUNKS_SIZE,
        episode_index=build.episode_index,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def video_path_for(root: Path, episode_index: int, video_key: str, *, sidecar: bool) -> Path:
    template = DEFAULT_SIDECAR_VIDEO_PATH if sidecar else DEFAULT_VIDEO_PATH
    return root / template.format(
        episode_chunk=episode_index // DEFAULT_CHUNKS_SIZE,
        video_key=video_key,
        episode_index=episode_index,
    )


def video_info(video_path: Path) -> dict[str, Any]:
    with av.open(str(video_path), "r") as container:
        stream = container.streams.video[0]
        return {
            "video.height": int(stream.height),
            "video.width": int(stream.width),
            "video.codec": str(stream.codec_context.name),
            "video.pix_fmt": str(stream.pix_fmt),
            "video.is_depth_map": False,
            "video.fps": int(round(float(stream.average_rate or stream.base_rate or DEFAULT_FPS))),
            "video.channels": 3,
            "has_audio": False,
        }


def convert_episode(
    *,
    raw: RawEpisode,
    episode_index: int,
    global_start_index: int,
    root: Path,
    gripper_ranges: dict[str, dict[str, float]],
    args: argparse.Namespace,
) -> EpisodeBuild:
    tolerance_ns = int(float(args.max_sync_offset_ms) * 1e6)
    target_timestamps_ns, selected_indices, alignment_report = select_aligned_targets(raw, tolerance_ns=tolerance_ns)
    if args.video_shortfall_policy == "trim":
        target_timestamps_ns, selected_indices, alignment_report = trim_targets_to_decodable_videos(
            raw=raw,
            target_timestamps_ns=target_timestamps_ns,
            selected_indices=selected_indices,
            report=alignment_report,
        )
    if target_timestamps_ns.shape[0] < int(args.min_frames):
        raise ValueError(f"episode too short after RGB alignment: {target_timestamps_ns.shape[0]}")

    state, action = build_state_and_action(
        raw,
        target_timestamps_ns,
        gripper_ranges=gripper_ranges,
        gripper_open_is=args.gripper_open_is,
    )
    timestamps = ((target_timestamps_ns - target_timestamps_ns[0]).astype(np.float64) / 1e9).astype(np.float32)
    video_keys = tuple(VIDEO_TOPICS.keys())
    sidecar_video_keys = tuple(SIDECAR_VIDEO_TOPICS.keys())

    encoded_counts: dict[str, int] = {}
    for video_key in video_keys:
        path = video_path_for(root, episode_index, video_key, sidecar=False)
        count = encode_selected_video(
            records=raw.videos[video_key],
            selected_indices=selected_indices[video_key],
            output_path=path,
            fps=int(args.fps),
            args=args,
        )
        encoded_counts[video_key] = count
    for video_key in sidecar_video_keys:
        path = video_path_for(root, episode_index, video_key, sidecar=True)
        count = encode_selected_video(
            records=raw.videos[video_key],
            selected_indices=selected_indices[video_key],
            output_path=path,
            fps=int(args.fps),
            args=args,
        )
        encoded_counts[video_key] = count

    for video_key, count in encoded_counts.items():
        if count != int(target_timestamps_ns.shape[0]):
            raise ValueError(
                f"encoded frame count mismatch for {video_key}: "
                f"encoded={count}, expected={target_timestamps_ns.shape[0]}"
            )

    stats = build_stats(
        timestamps=timestamps,
        episode_index=episode_index,
        global_start_index=global_start_index,
        state=state,
        action=action,
        video_keys=video_keys,
    )
    report = {
        "episode_index": episode_index,
        "source_episode_id": raw.episode_id,
        "source_mcap_path": str(raw.mcap_path),
        "eef_pose_source": {
            "left": POSE_TOPICS["left"],
            "right": POSE_TOPICS["right"],
            "semantics": "UMI VIO post-processed TCP pose from wrist pose topics",
        },
        "pose_interpolation": {
            "target": "RGB anchor timestamps",
            "order": POSE_INTERPOLATION_ORDER,
            "method": "local polynomial interpolation on xyz and unwrapped xyz Euler angles",
        },
        "action_semantics": (
            "EEF forward delta with absolute gripper: pose action[t] = pose state[t+1] - pose state[t]; "
            "gripper action[t] = normalized absolute gripper state[t]; final EEF delta row is zero"
        ),
        "gripper": {
            "normalized": True,
            "output_range": [0.0, 1.0],
            "semantics": "0=closed, 1=open",
            "action_semantics": "current normalized absolute opening; not a delta",
            "open_is_raw": args.gripper_open_is,
            "global_raw_ranges": gripper_ranges,
        },
        "video_shortfall_policy": args.video_shortfall_policy,
        "alignment": alignment_report,
        "encoded_frame_counts": encoded_counts,
    }
    return EpisodeBuild(
        episode_index=episode_index,
        source_mcap_name=raw.mcap_path.name,
        source_episode_id=raw.episode_id,
        length=int(state.shape[0]),
        timestamps=timestamps,
        state=state,
        action=action,
        stats=stats,
        video_keys=video_keys,
        sidecar_video_keys=sidecar_video_keys,
        report=report,
    )


def write_episode_artifacts(root: Path, build: EpisodeBuild, global_start_index: int) -> EpisodeSummary:
    write_episode_parquet(root, build, global_start_index)
    return EpisodeSummary(
        episode_index=build.episode_index,
        source_mcap_name=build.source_mcap_name,
        source_episode_id=build.source_episode_id,
        length=build.length,
        stats=build.stats,
        report=build.report,
    )


def move_episode_video_artifacts(root: Path, source_episode_index: int, target_episode_index: int) -> None:
    if source_episode_index == target_episode_index:
        return
    for video_key in VIDEO_TOPICS.keys():
        source = video_path_for(root, source_episode_index, video_key, sidecar=False)
        target = video_path_for(root, target_episode_index, video_key, sidecar=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        if source.exists():
            source.replace(target)
    for video_key in SIDECAR_VIDEO_TOPICS.keys():
        source = video_path_for(root, source_episode_index, video_key, sidecar=True)
        target = video_path_for(root, target_episode_index, video_key, sidecar=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        if source.exists():
            source.replace(target)


def finalize_episode_build(
    *,
    root: Path,
    build: EpisodeBuild,
    final_episode_index: int,
    global_start_index: int,
) -> EpisodeSummary:
    provisional_episode_index = build.episode_index
    move_episode_video_artifacts(root, provisional_episode_index, final_episode_index)
    build.episode_index = final_episode_index
    build.stats = build_stats(
        timestamps=build.timestamps,
        episode_index=final_episode_index,
        global_start_index=global_start_index,
        state=build.state,
        action=build.action,
        video_keys=build.video_keys,
    )
    build.report["episode_index"] = final_episode_index
    if provisional_episode_index != final_episode_index:
        build.report["provisional_episode_index"] = provisional_episode_index
    return write_episode_artifacts(root, build, global_start_index)


def cleanup_episode_artifacts(root: Path, episode_index: int) -> None:
    parquet_path = root / DEFAULT_DATA_PATH.format(
        episode_chunk=episode_index // DEFAULT_CHUNKS_SIZE,
        episode_index=episode_index,
    )
    if parquet_path.exists():
        parquet_path.unlink()
    for video_key in [*VIDEO_TOPICS.keys(), *SIDECAR_VIDEO_TOPICS.keys()]:
        for sidecar in (False, True):
            path = video_path_for(root, episode_index, video_key, sidecar=sidecar)
            if path.exists():
                path.unlink()
            tmp = path.with_suffix(path.suffix + ".tmp")
            if tmp.exists():
                tmp.unlink()


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_jsonable(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for record in records:
            fp.write(json.dumps(to_jsonable(record), ensure_ascii=False) + "\n")


def aggregate_feature_stats(items: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    counts = np.stack([np.asarray(item["count"], dtype=np.float64) for item in items], axis=0)
    means = np.stack([np.asarray(item["mean"], dtype=np.float64) for item in items], axis=0)
    stds = np.stack([np.asarray(item["std"], dtype=np.float64) for item in items], axis=0)
    mins = np.stack([np.asarray(item["min"]) for item in items], axis=0)
    maxs = np.stack([np.asarray(item["max"]) for item in items], axis=0)
    total_count = counts.sum(axis=0)
    expanded_counts = counts
    while expanded_counts.ndim < means.ndim:
        expanded_counts = np.expand_dims(expanded_counts, axis=-1)
    weighted_mean = (means * expanded_counts).sum(axis=0) / np.maximum(total_count, 1.0)
    variance = ((stds**2 + (means - weighted_mean) ** 2) * expanded_counts).sum(axis=0) / np.maximum(total_count, 1.0)
    return {
        "min": np.min(mins, axis=0),
        "max": np.max(maxs, axis=0),
        "mean": weighted_mean.astype(np.float32, copy=False),
        "std": np.sqrt(variance).astype(np.float32, copy=False),
        "count": total_count.astype(np.int64, copy=False),
    }


def aggregate_stats(summaries: list[EpisodeSummary]) -> dict[str, dict[str, np.ndarray]]:
    stats_by_key: dict[str, list[dict[str, np.ndarray]]] = {}
    for summary in summaries:
        for key, stats in summary.stats.items():
            stats_by_key.setdefault(key, []).append(stats)
    return {key: aggregate_feature_stats(items) for key, items in stats_by_key.items()}


def split_ranges(total_episodes: int, train_ratio: float) -> dict[str, str]:
    if total_episodes <= 0:
        return {}
    if train_ratio <= 0.0:
        return {"val": f"0:{total_episodes}"}
    if train_ratio >= 1.0 or total_episodes == 1:
        return {"train": f"0:{total_episodes}"}
    train_count = int(total_episodes * train_ratio)
    train_count = min(max(train_count, 1), total_episodes - 1)
    return {"train": f"0:{train_count}", "val": f"{train_count}:{total_episodes}"}


def feature_definition(first_summary: EpisodeSummary, first_video_infos: dict[str, dict[str, Any]]) -> dict[str, Any]:
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [14], "names": state_names()},
        "action": {"dtype": "float32", "shape": [14], "names": action_names()},
    }
    for video_key, info in first_video_infos.items():
        features[video_key] = {
            "dtype": "video",
            "shape": [int(info["video.height"]), int(info["video.width"]), 3],
            "names": ["height", "width", "channels"],
            "info": info,
        }
    features.update(
        {
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "coarse_task_index": {"dtype": "int64", "shape": [1], "names": None},
            "quality_index": {"dtype": "int64", "shape": [1], "names": None},
            "coarse_quality_index": {"dtype": "int64", "shape": [1], "names": None},
        }
    )
    return features


def write_metadata(
    *,
    root: Path,
    summaries: list[EpisodeSummary],
    skipped: list[dict[str, Any]],
    gripper_ranges: dict[str, dict[str, float]],
    args: argparse.Namespace,
) -> None:
    if not summaries:
        raise ValueError("no converted episodes")
    first_index = summaries[0].episode_index
    first_video_infos = {
        key: video_info(video_path_for(root, first_index, key, sidecar=False))
        for key in VIDEO_TOPICS.keys()
    }
    features = feature_definition(summaries[0], first_video_infos)
    total_frames = sum(summary.length for summary in summaries)
    info = {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": args.robot_type,
        "repo_id": args.repo_id,
        "total_episodes": len(summaries),
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": len(summaries) * len(VIDEO_TOPICS),
        "total_chunks": math.ceil(len(summaries) / DEFAULT_CHUNKS_SIZE),
        "chunks_size": DEFAULT_CHUNKS_SIZE,
        "fps": int(args.fps),
        "splits": split_ranges(len(summaries), float(args.train_ratio)),
        "data_path": DEFAULT_DATA_PATH,
        "video_path": DEFAULT_VIDEO_PATH,
        "features": features,
    }
    write_json(root / "meta/info.json", info)
    write_jsonl(root / "meta/tasks.jsonl", [{"task_index": 0, "task": args.task_text}])
    write_jsonl(
        root / "meta/episodes.jsonl",
        [
            {
                "episode_index": summary.episode_index,
                "tasks": [args.task_text],
                "length": summary.length,
                "raw_file_name": summary.source_mcap_name,
                "source_episode_id": summary.source_episode_id,
            }
            for summary in summaries
        ],
    )
    write_jsonl(
        root / "meta/episodes_stats.jsonl",
        [{"episode_index": summary.episode_index, "stats": summary.stats} for summary in summaries],
    )
    write_json(root / "meta/stats.json", aggregate_stats(summaries))
    write_json(
        root / "meta/fastwam_shape_meta_suggestion.json",
        {
            "shape_meta": {
                "images": [
                    {
                        "key": key.removeprefix("observation.images."),
                        "raw_shape": [3, features[key]["shape"][0], features[key]["shape"][1]],
                        "shape": [3, 224, 224],
                    }
                    for key in VIDEO_TOPICS.keys()
                ],
                "action": [{"key": "default", "raw_shape": 14, "shape": 14}],
                "state": [{"key": "default", "raw_shape": 14, "shape": 14}],
            },
            "num_output_cameras": len(VIDEO_TOPICS),
        },
    )
    write_json(
        root / "meta/umi_conversion_report.json",
        {
            "schema": "umi_mcap_to_lerobot_v21_report_v2",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "input_roots": [str(path.resolve()) for path in args.input_roots],
            "output_root": str(root.resolve()),
            "task": args.task_text,
            "archive": {
                "optional": True,
                "requested_mode": args.archive,
            },
            "converted_episode_count": len(summaries),
            "skipped_episode_count": len(skipped),
            "skipped": skipped,
            "rgb_anchor": {
                "mode": "head_left RGB timestamps",
                "primary_video_keys": list(VIDEO_TOPICS.keys()),
                "sidecar_video_keys": list(SIDECAR_VIDEO_TOPICS.keys()),
                "sidecar_video_path": DEFAULT_SIDECAR_VIDEO_PATH,
                "max_sync_offset_ms": float(args.max_sync_offset_ms),
            },
            "eef_pose_source": {
                "left": POSE_TOPICS["left"],
                "right": POSE_TOPICS["right"],
                "semantics": "UMI VIO post-processed TCP pose from wrist pose topics",
            },
            "pose_interpolation": {
                "order": POSE_INTERPOLATION_ORDER,
                "method": "local cubic polynomial interpolation on xyz and unwrapped xyz Euler angles",
            },
            "action_semantics": (
                "EEF forward delta with absolute gripper: pose action[t] = pose state[t+1] - pose state[t]; "
                "gripper action[t] = normalized absolute gripper state[t]; final EEF delta row is zero"
            ),
            "video_shortfall_policy": args.video_shortfall_policy,
            "gripper": {
                "normalized": True,
                "semantics": "0=closed, 1=open",
                "action_semantics": "current normalized absolute opening; not a delta",
                "open_is_raw": args.gripper_open_is,
                "global_raw_ranges": gripper_ranges,
            },
            "episodes": [summary.report for summary in summaries],
        },
    )


def make_archive(root: Path, mode: str) -> Path | None:
    if mode == "none":
        return None
    archive_path = root.with_suffix(root.suffix + f".{mode}" if root.suffix else f".{mode}")
    if archive_path.exists():
        archive_path.unlink()
    tar_mode = "w:gz" if mode == "tar.gz" else "w"
    with tarfile.open(archive_path, tar_mode) as tf:
        tf.add(root, arcname=root.name)
    return archive_path


def validate_args(args: argparse.Namespace) -> None:
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.num_workers <= 0:
        raise ValueError("--num-workers must be positive")
    if args.max_sync_offset_ms <= 0:
        raise ValueError("--max-sync-offset-ms must be positive")
    if args.min_frames <= 1:
        raise ValueError("--min-frames must be greater than 1")
    if not (0.0 <= args.train_ratio <= 1.0):
        raise ValueError("--train-ratio must be in [0, 1]")
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(f"output root exists; pass --overwrite to replace: {args.output_root}")


def convert_episode_from_mcap(
    *,
    source_position: int,
    mcap_path: Path,
    root: Path,
    gripper_ranges: dict[str, dict[str, float]],
    args: argparse.Namespace,
) -> EpisodeWorkerResult:
    raw = read_raw_episode(mcap_path)
    build = convert_episode(
        raw=raw,
        episode_index=source_position,
        global_start_index=0,
        root=root,
        gripper_ranges=gripper_ranges,
        args=args,
    )
    build.report["source_position"] = source_position
    return EpisodeWorkerResult(source_position=source_position, build=build)


def convert_all_serial(
    *,
    mcaps: list[Path],
    output_root: Path,
    gripper_ranges: dict[str, dict[str, float]],
    args: argparse.Namespace,
) -> tuple[list[EpisodeSummary], list[dict[str, Any]], int]:
    summaries: list[EpisodeSummary] = []
    skipped: list[dict[str, Any]] = []
    global_start_index = 0
    for source_position, mcap_path in enumerate(mcaps):
        episode_index = len(summaries)
        try:
            raw = read_raw_episode(mcap_path)
            build = convert_episode(
                raw=raw,
                episode_index=episode_index,
                global_start_index=global_start_index,
                root=output_root,
                gripper_ranges=gripper_ranges,
                args=args,
            )
            build.report["source_position"] = source_position
            summary = write_episode_artifacts(output_root, build, global_start_index)
            summaries.append(summary)
            global_start_index += summary.length
            print(
                f"[OK] {len(summaries)}/{len(mcaps)} episode_index={episode_index} "
                f"source={raw.episode_id} frames={summary.length}",
                flush=True,
            )
        except Exception as exc:
            cleanup_episode_artifacts(output_root, episode_index)
            record = {
                "source_position": source_position,
                "mcap_path": str(mcap_path),
                "episode_id": mcap_path.parents[1].name,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            skipped.append(record)
            print(f"[SKIP] {record['episode_id']}: {type(exc).__name__}: {exc}", flush=True)
            if not args.continue_on_error:
                raise
    return summaries, skipped, global_start_index


def convert_all_parallel(
    *,
    mcaps: list[Path],
    output_root: Path,
    gripper_ranges: dict[str, dict[str, float]],
    args: argparse.Namespace,
) -> tuple[list[EpisodeSummary], list[dict[str, Any]], int]:
    results: dict[int, EpisodeBuild] = {}
    skipped: list[dict[str, Any]] = []
    worker_count = min(int(args.num_workers), len(mcaps))
    print(f"[INFO] converting episodes with num_workers={worker_count}", flush=True)
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        future_to_source = {
            executor.submit(
                convert_episode_from_mcap,
                source_position=source_position,
                mcap_path=mcap_path,
                root=output_root,
                gripper_ranges=gripper_ranges,
                args=args,
            ): (source_position, mcap_path)
            for source_position, mcap_path in enumerate(mcaps)
        }
        completed = 0
        for future in as_completed(future_to_source):
            source_position, mcap_path = future_to_source[future]
            try:
                result = future.result()
                results[result.source_position] = result.build
                completed += 1
                print(
                    f"[OK] worker {completed}/{len(mcaps)} source_position={result.source_position} "
                    f"source={result.build.source_episode_id} frames={result.build.length}",
                    flush=True,
                )
            except Exception as exc:
                cleanup_episode_artifacts(output_root, source_position)
                record = {
                    "source_position": source_position,
                    "mcap_path": str(mcap_path),
                    "episode_id": mcap_path.parents[1].name,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                skipped.append(record)
                print(f"[SKIP] {record['episode_id']}: {type(exc).__name__}: {exc}", flush=True)
                if not args.continue_on_error:
                    for pending in future_to_source:
                        pending.cancel()
                    raise

    summaries: list[EpisodeSummary] = []
    global_start_index = 0
    for source_position in sorted(results):
        build = results[source_position]
        final_episode_index = len(summaries)
        summary = finalize_episode_build(
            root=output_root,
            build=build,
            final_episode_index=final_episode_index,
            global_start_index=global_start_index,
        )
        summaries.append(summary)
        global_start_index += summary.length
        print(
            f"[FINALIZE] {len(summaries)}/{len(results)} episode_index={final_episode_index} "
            f"source_position={source_position} source={summary.source_episode_id} frames={summary.length}",
            flush=True,
        )
    return summaries, skipped, global_start_index


def main() -> None:
    args = parse_args()
    validate_args(args)
    output_root = args.output_root.resolve()
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    mcaps = find_episode_mcaps([path.resolve() for path in args.input_roots])
    if args.skip_count:
        mcaps = mcaps[int(args.skip_count) :]
    if args.max_episodes is not None:
        mcaps = mcaps[: int(args.max_episodes)]
    if not mcaps:
        raise SystemExit("No MCAP files found")
    print(f"[INFO] found_episodes={len(mcaps)}")

    print("[INFO] scanning gripper global min/max")
    gripper_ranges = scan_gripper_ranges(mcaps)
    print(f"[INFO] gripper_ranges={gripper_ranges}")

    if args.num_workers == 1:
        summaries, skipped, global_start_index = convert_all_serial(
            mcaps=mcaps,
            output_root=output_root,
            gripper_ranges=gripper_ranges,
            args=args,
        )
    else:
        summaries, skipped, global_start_index = convert_all_parallel(
            mcaps=mcaps,
            output_root=output_root,
            gripper_ranges=gripper_ranges,
            args=args,
        )

    write_metadata(root=output_root, summaries=summaries, skipped=skipped, gripper_ranges=gripper_ranges, args=args)
    archive_path = make_archive(output_root, args.archive)
    print("[DONE] UMI LeRobot v2.1 conversion")
    print(f"  output_root={output_root}")
    print(f"  converted_episodes={len(summaries)}")
    print(f"  skipped_episodes={len(skipped)}")
    print(f"  total_frames={global_start_index}")
    if archive_path is not None:
        print(f"  archive={archive_path}")


if __name__ == "__main__":
    main()
