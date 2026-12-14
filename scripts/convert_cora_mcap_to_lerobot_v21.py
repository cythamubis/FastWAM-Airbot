#!/usr/bin/env python3
"""Convert Cora cart Foxglove-flatbuffer MCAP files into LeRobot v2.1.

The default output follows the UMI converter's state/action semantics:

  state per arm = absolute xyz(3) + roll/pitch/yaw(3) + gripper_open(1)
  action per arm = delta xyz(3) + delta roll/pitch/yaw(3) + absolute gripper_open(1)
  dual-arm state/action = 14 dimensions

Pass ``--use-rot6d`` to write an experimental 6D rotation representation:

  state per arm = absolute xyz(3) + rot6d(6) + gripper_open(1)
  action per arm = delta xyz(3) + delta rot6d(6) + absolute gripper_open(1)
  dual-arm state/action = 20 dimensions

EEF action columns are UMI-style forward deltas, while gripper action is the
current normalized absolute opening:

  action_pose[t] = state_pose[t + 1] - state_pose[t]
  action_gripper[t] = state_gripper[t]
  action_pose[-1] = 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import tarfile
import tempfile
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from flatbuffers.table import Table
from foxglove_schemas_flatbuffer.CompressedVideo import CompressedVideo
from foxglove_schemas_flatbuffer.PoseInFrame import PoseInFrame
from mcap.reader import make_reader

import convert_umi_mcap_to_lerobot_v21 as umi_base


CODEBASE_VERSION = "v2.1"
DEFAULT_ROBOT_TYPE = "cora_cart_dual_arm"
DEFAULT_CHUNKS_SIZE = umi_base.DEFAULT_CHUNKS_SIZE
DEFAULT_DATA_PATH = umi_base.DEFAULT_DATA_PATH
DEFAULT_VIDEO_PATH = umi_base.DEFAULT_VIDEO_PATH
DEFAULT_SIDECAR_VIDEO_PATH = umi_base.DEFAULT_SIDECAR_VIDEO_PATH
DEFAULT_SYNC_TOLERANCE_MS = 100.0
DEFAULT_FPS = 20
ROT6D_REFERENCE = "https://arxiv.org/abs/1812.07035"
RGB_PROCESSING_RECORDED = "recorded"
RGB_PROCESSING_UPSTREAM_RECTIFIED = "upstream-rectified"
CAMERA_PROFILE_ALL = "all"
CAMERA_PROFILE_ACTIVE_ARM = "active-arm"
CAMERA_PROFILE_HEAD_ONLY = "head-only"
VIDEO_SHORTFALL_POLICY_RESAMPLE = "resample"
DEFAULT_MAX_VIDEO_FILL_GAP_MS = 150.0
DEFAULT_GATE_MIN_RECORDED_JOINT_RAD = 3.0
DEFAULT_GATE_MAX_OTHER_JOINT_RAD = 1.0
DEFAULT_GATE_MIN_WRIST_ENERGY = 4.0
DEFAULT_GATE_WRIST_ENERGY_RATIO = 1.5
DEFAULT_GATE_WRIST_SAMPLE_FRAMES = 40
DEFAULT_ACTION_IDLE_KEEP_SECONDS = 1.0
DEFAULT_ACTION_MOTION_THRESHOLD = 1e-4

VIDEO_TOPICS = {
    "observation.images.head_left": "/camera/coracam_head_left/left_h264/video",
    "observation.images.left_wrist_left": "/camera/coracam_left_arm_left/left_h264/video",
    "observation.images.right_wrist_left": "/camera/coracam_right_arm_left/left_h264/video",
}
SIDECAR_VIDEO_TOPICS = {
    "observation.images.head_right": "/camera/coracam_head_right/right_h264/video",
    "observation.images.left_wrist_right": "/camera/coracam_left_arm_right/right_h264/video",
    "observation.images.right_wrist_right": "/camera/coracam_right_arm_right/right_h264/video",
}
SIDECAR_VIDEO_TOPIC_CANDIDATES = {
    "observation.images.head_right": (
        "/camera/coracam_head_right/right_h264/video",
        "/camera/coracam_head_right/left_h264/video",
    ),
    "observation.images.left_wrist_right": (
        "/camera/coracam_left_arm_right/right_h264/video",
        "/camera/coracam_left_arm_right/left_h264/video",
    ),
    "observation.images.right_wrist_right": (
        "/camera/coracam_right_arm_right/right_h264/video",
        "/camera/coracam_right_arm_right/left_h264/video",
    ),
}
CAMERA_INFO_METADATA_KEYS = {
    "observation.images.head_left": "camera_head_left",
    "observation.images.head_right": "camera_head_right",
    "observation.images.left_wrist_left": "camera_left_wrist_left",
    "observation.images.left_wrist_right": "camera_left_wrist_right",
    "observation.images.right_wrist_left": "camera_right_wrist_left",
    "observation.images.right_wrist_right": "camera_right_wrist_right",
}
POSE_TOPICS = {
    "left": "/observation/arm_left/arm/end_effector_pose",
    "right": "/observation/arm_right/arm/end_effector_pose",
}
LEADER_POSE_TOPICS = {
    "left": "/observation/arm_left/arm/leader_pose",
    "right": "/observation/arm_right/arm/leader_pose",
}
GRIPPER_POSITION_TOPICS = {
    "left": "/observation/arm_left/arm/joint_position",
    "right": "/observation/arm_right/arm/joint_position",
}
ANCHOR_VIDEO_KEY = "observation.images.head_left"
HEAD_VIDEO_KEYS = frozenset({"observation.images.head_left", "observation.images.head_right"})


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
    joint_names: tuple[str, ...]
    joint_index: int


@dataclass(frozen=True)
class JointStream:
    timestamps_ns: np.ndarray
    position: np.ndarray
    joint_names: tuple[str, ...]


@dataclass
class RawEpisode:
    mcap_path: Path
    episode_id: str
    videos: dict[str, list[VideoRecord]]
    poses: dict[str, PoseStream]
    grippers: dict[str, GripperStream]
    leader_poses: dict[str, PoseStream]
    metadata_records: dict[str, dict[str, str]]
    video_topics: dict[str, str] = field(default_factory=dict)
    joints: dict[str, JointStream] = field(default_factory=dict)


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
    joint_state: np.ndarray | None = None
    joint_action: np.ndarray | None = None


@dataclass
class EpisodeSummary:
    episode_index: int
    source_mcap_name: str
    source_episode_id: str
    length: int
    stats: dict[str, dict[str, np.ndarray]]
    report: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert Cora cart / small-cart Foxglove-flatbuffer MCAP files into "
            "UMI-style LeRobot v2.1 EEF state/action."
        )
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--mcap-file", type=Path, help="Single .mcap file.")
    group.add_argument("--mcaps-root", type=Path, help="Directory containing extracted .mcap files recursively.")
    group.add_argument("--mcap-archive", type=Path, help="Compatibility path for a tar/tar.xz/tar.gz archive containing .mcap files.")
    parser.add_argument("--output-root", type=Path, required=True, help="LeRobot dataset root to create.")
    parser.add_argument("--task-text", type=str, required=True, help="Unified task text for meta/tasks.jsonl.")
    parser.add_argument("--repo-id", type=str, default="zoyo/cora_cart_lerobot_v21")
    parser.add_argument(
        "--robot-type",
        type=str,
        default=None,
        help="Robot type metadata. Defaults to cora_cart_dual_arm, or cora_cart_<side>_arm for single-arm exports.",
    )
    parser.add_argument(
        "--gripper-open-is",
        choices=("min", "max"),
        required=True,
        help="Which raw j7/G2P value means open; output is normalized to 0=closed, 1=open.",
    )
    parser.add_argument(
        "--gripper-joint-index",
        type=int,
        default=7,
        help="Joint index used as G2P gripper in joint_position messages. Default: 7.",
    )
    parser.add_argument(
        "--arm-sides",
        nargs="+",
        choices=("left", "right"),
        default=["left", "right"],
        help="Arm sides to export, in output order. Default: left right. Use '--arm-sides right' for one-arm cart data.",
    )
    parser.add_argument(
        "--skip-right-eye-sidecars",
        action="store_true",
        help="Do not write right-eye stereo videos to sidecars. By default, right-eye MP4 sidecars are saved.",
    )
    parser.add_argument(
        "--head-only",
        action="store_true",
        help="Export only head-left RGB and, unless skipped, the head-right sidecar.",
    )
    parser.add_argument(
        "--camera-profile",
        choices=(CAMERA_PROFILE_ALL, CAMERA_PROFILE_ACTIVE_ARM, CAMERA_PROFILE_HEAD_ONLY),
        default=CAMERA_PROFILE_ALL,
        help=(
            "Select exported cameras: all six Cora streams, active-arm head/wrist streams, "
            "or legacy head-only stereo. --head-only is kept as an alias for head-only."
        ),
    )
    parser.add_argument(
        "--source-id-from-parent",
        action="store_true",
        help="Use the MCAP parent directory name as source_episode_id instead of metadata episode_index.",
    )
    parser.add_argument(
        "--rotate-head-180-from-start-time-us",
        type=int,
        default=None,
        help=(
            "Rotate head-left/head-right output frames by 180 degrees when episode metadata "
            "start_time_us is greater than or equal to this cutoff."
        ),
    )
    parser.add_argument(
        "--include-joint-absolute",
        action="store_true",
        help=(
            "Also write observation.state.joint_absolute as interpolated raw joint positions and "
            "action.joint_absolute as the next absolute joint state."
        ),
    )
    parser.add_argument(
        "--rgb-processing",
        choices=(RGB_PROCESSING_RECORDED, RGB_PROCESSING_UPSTREAM_RECTIFIED),
        default=RGB_PROCESSING_RECORDED,
        help="Declare whether the recorded H264 is unchanged or already undistorted/stereo-rectified upstream.",
    )
    parser.add_argument(
        "--inherit-missing-camera-info",
        action="store_true",
        help=(
            "For episodes missing camera_info, inherit the dominant batch calibration; "
            "complete per-episode calibration variants are preserved."
        ),
    )
    parser.add_argument("--max-sync-offset-ms", type=float, default=DEFAULT_SYNC_TOLERANCE_MS)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Nominal output video fps metadata.")
    parser.add_argument("--min-frames", type=int, default=8, help="Skip episodes shorter than this after alignment.")
    parser.add_argument("--skip-count", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Deterministically shuffle episodes before assigning contiguous train/eval ranges.",
    )
    parser.add_argument(
        "--eval-split-name",
        choices=("val", "eval"),
        default="val",
        help="Name of the held-out split in meta/info.json.",
    )
    parser.add_argument("--video-codec", type=str, default="h264", choices=("h264", "libx264", "mpeg4"))
    parser.add_argument("--video-crf", type=int, default=23)
    parser.add_argument("--video-gop", type=int, default=2)
    parser.add_argument(
        "--num-workers",
        "--workers",
        dest="num_workers",
        type=int,
        default=0,
        help="Episode conversion workers. 0 uses all CPUs available to this process; 1 forces serial conversion.",
    )
    parser.add_argument(
        "--use-rot6d",
        action="store_true",
        help=(
            "Write experimental xyz+rot6d+gripper state/action. "
            "Default keeps the UMI xyz+rpy+gripper representation."
        ),
    )
    parser.add_argument(
        "--video-shortfall-policy",
        choices=(VIDEO_SHORTFALL_POLICY_RESAMPLE, "trim", "skip"),
        default=VIDEO_SHORTFALL_POLICY_RESAMPLE,
        help=(
            "resample builds a fixed-rate timeline and repeats the nearest decodable frame across source gaps; "
            "trim drops timestamps without a decodable frame; skip rejects the episode."
        ),
    )
    parser.add_argument(
        "--max-video-fill-gap-ms",
        type=float,
        default=DEFAULT_MAX_VIDEO_FILL_GAP_MS,
        help="Maximum nearest-frame offset allowed by resample. 0 disables the limit.",
    )
    parser.add_argument(
        "--trim-action-idle",
        action="store_true",
        help=(
            "Trim leading and trailing idle spans around detected action while keeping a configurable "
            "amount of context on each side. State, action, video indices, and timestamps are cropped together."
        ),
    )
    parser.add_argument(
        "--action-idle-keep-seconds",
        type=float,
        default=DEFAULT_ACTION_IDLE_KEEP_SECONDS,
        help="Idle context retained before the first action and after the last action. Default: 1.0 second.",
    )
    parser.add_argument(
        "--action-motion-threshold",
        type=float,
        default=DEFAULT_ACTION_MOTION_THRESHOLD,
        help=(
            "Per-frame threshold for EEF delta or normalized gripper delta to count as action. "
            "The absolute gripper action column itself is never treated as motion."
        ),
    )
    parser.add_argument(
        "--active-arm-gate",
        action="store_true",
        help=(
            "Reject episodes where the arm being recorded is not the arm that actually moved. "
            "Catches dead-motion takes, dual-arm takes, and takes whose motion landed on the "
            "other arm's topics. Requires single --arm-sides."
        ),
    )
    parser.add_argument(
        "--gate-min-recorded-joint-rad",
        type=float,
        default=DEFAULT_GATE_MIN_RECORDED_JOINT_RAD,
        help="Minimum total joint travel on the recorded arm. Rejects dead-motion episodes.",
    )
    parser.add_argument(
        "--gate-max-other-joint-rad",
        type=float,
        default=DEFAULT_GATE_MAX_OTHER_JOINT_RAD,
        help="Maximum total joint travel allowed on the arm that is not recorded. Rejects dual-arm episodes.",
    )
    parser.add_argument(
        "--gate-min-wrist-energy",
        type=float,
        default=DEFAULT_GATE_MIN_WRIST_ENERGY,
        help=(
            "Minimum wrist-camera frame-difference energy on the busier wrist. Rejects episodes "
            "whose joint topics move but whose cameras show no real motion."
        ),
    )
    parser.add_argument(
        "--gate-wrist-energy-ratio",
        type=float,
        default=DEFAULT_GATE_WRIST_ENERGY_RATIO,
        help=(
            "The recorded arm's wrist camera must exceed the other wrist by this factor. "
            "Rejects wrong-arm and both-arms-moving episodes."
        ),
    )
    parser.add_argument(
        "--gate-wrist-sample-frames",
        type=int,
        default=DEFAULT_GATE_WRIST_SAMPLE_FRAMES,
        help="Number of frames sampled per wrist camera when measuring gate energy.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--archive", choices=("none", "tar", "tar.gz"), default="none")
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    return parser.parse_args()


def natural_sort_key(value: str) -> list[tuple[int, int | str]]:
    key: list[tuple[int, int | str]] = []
    for part in re.split(r"(\d+)", value):
        if part:
            key.append((0, int(part)) if part.isdigit() else (1, part.lower()))
    return key


def discover_mcap_files(root: Path) -> list[Path]:
    """Recursively discover MCAP files below ``root``.

    ``Path.rglob("*.mcap")`` is case-sensitive on Linux, while recordings
    copied from removable disks occasionally use an upper-case extension.  Do
    the suffix check explicitly so nested ``.mcap``/``.MCAP`` files are both
    accepted, and sort by the path relative to the input root for deterministic
    episode ordering.
    """
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.casefold() == ".mcap"
        ),
        key=lambda path: natural_sort_key(str(path.relative_to(root))),
    )


def _source_episode_ids_for_paths(
    mcaps: list[Path],
    *,
    root: Path | None,
) -> dict[str, str]:
    """Build stable source IDs and disambiguate duplicate parent names.

    The open-door adapter historically used the immediate MCAP parent as the
    source ID.  Keep that behavior for the common layout
    ``root/episode_x/episode.mcap``.  If several files have the same parent
    name (for example ``root/day_a/episode_001/data.mcap`` and
    ``root/day_b/episode_001/data.mcap``), use the relative parent path and,
    when needed, the file stem so metadata remains unique.
    """
    candidates = {path.resolve(): path.parent.name or path.stem for path in mcaps}
    counts: Counter[str] = Counter(candidates.values())
    parent_counts: Counter[str] = Counter(str(path.parent.resolve()) for path in mcaps)
    result: dict[str, str] = {}
    for path in mcaps:
        resolved = path.resolve()
        candidate = candidates[resolved]
        if counts[candidate] == 1:
            result[str(resolved)] = candidate
            continue

        if root is not None:
            try:
                relative_parent = path.parent.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                relative_parent = path.parent.name
        else:
            relative_parent = path.parent.name
        if relative_parent == ".":
            relative_parent = ""
        identifier = relative_parent or path.stem
        if relative_parent and parent_counts[str(path.parent.resolve())] > 1:
            identifier = f"{identifier}__{path.stem}"
        result[str(resolved)] = identifier

    # A relative path can still collide in unusual cases (e.g. duplicate
    # names through symlinks); make the final fallback deterministic.
    used: set[str] = set()
    for path in mcaps:
        key = str(path.resolve())
        identifier = result[key]
        if identifier in used:
            suffix = 2
            base = identifier
            while f"{base}__{suffix}" in used:
                suffix += 1
            identifier = f"{base}__{suffix}"
            result[key] = identifier
        used.add(identifier)
    return result


def source_episode_id_for_path(mcap_path: Path, args: argparse.Namespace) -> str:
    """Return the configured source episode ID for an MCAP path."""
    if bool(getattr(args, "source_id_from_parent", False)):
        overrides = getattr(args, "_source_episode_ids", None)
        if isinstance(overrides, dict):
            resolved_id = overrides.get(str(mcap_path.resolve()))
            if resolved_id:
                return str(resolved_id)
        return mcap_path.parent.name or mcap_path.stem
    return mcap_path.parent.name or mcap_path.stem


def selected_arm_sides(args: argparse.Namespace) -> tuple[str, ...]:
    sides = tuple(str(side) for side in args.arm_sides)
    if not sides:
        raise ValueError("--arm-sides must include at least one side")
    if len(set(sides)) != len(sides):
        raise ValueError("--arm-sides contains duplicate sides")
    return sides


def resolved_robot_type(args: argparse.Namespace) -> str:
    if args.robot_type:
        return str(args.robot_type)
    sides = selected_arm_sides(args)
    if sides == ("left", "right"):
        return DEFAULT_ROBOT_TYPE
    return f"cora_cart_{'_'.join(sides)}_arm"


def selected_video_keys(args: argparse.Namespace) -> tuple[str, ...]:
    profile = str(getattr(args, "camera_profile", CAMERA_PROFILE_ALL))
    if bool(getattr(args, "head_only", False)) or profile == CAMERA_PROFILE_HEAD_ONLY:
        return (ANCHOR_VIDEO_KEY,)
    if profile == CAMERA_PROFILE_ACTIVE_ARM:
        sides = selected_arm_sides(args)
        if sides == ("right",):
            return (ANCHOR_VIDEO_KEY, "observation.images.right_wrist_left")
        if sides == ("left",):
            return (ANCHOR_VIDEO_KEY, "observation.images.left_wrist_left")
        if sides == ("left", "right"):
            return tuple(VIDEO_TOPICS.keys())
        raise ValueError(f"unsupported active-arm camera profile sides: {sides}")
    return tuple(VIDEO_TOPICS.keys())


def selected_sidecar_video_keys(args: argparse.Namespace) -> tuple[str, ...]:
    if bool(args.skip_right_eye_sidecars):
        return tuple()
    profile = str(getattr(args, "camera_profile", CAMERA_PROFILE_ALL))
    if bool(getattr(args, "head_only", False)) or profile == CAMERA_PROFILE_HEAD_ONLY:
        key = "observation.images.head_right"
        return (key,) if key in SIDECAR_VIDEO_TOPICS else tuple()
    if profile == CAMERA_PROFILE_ACTIVE_ARM:
        sides = selected_arm_sides(args)
        if sides == ("right",):
            return ("observation.images.head_right", "observation.images.right_wrist_right")
        if sides == ("left",):
            return ("observation.images.head_right", "observation.images.left_wrist_right")
        if sides == ("left", "right"):
            return tuple(SIDECAR_VIDEO_TOPICS.keys())
        raise ValueError(f"unsupported active-arm camera profile sides: {sides}")
    return tuple(SIDECAR_VIDEO_TOPICS.keys())


def selected_video_topic_map(
    args: argparse.Namespace,
    *,
    available_topics: set[str] | None = None,
) -> dict[str, str]:
    topics = {key: VIDEO_TOPICS[key] for key in selected_video_keys(args)}
    for video_key in selected_sidecar_video_keys(args):
        candidates = SIDECAR_VIDEO_TOPIC_CANDIDATES[video_key]
        if candidates:
            selected = candidates[0]
            if available_topics is not None:
                selected = next((topic for topic in candidates if topic in available_topics), selected)
            topics[video_key] = selected
    return topics


def read_available_topics(mcap_path: Path) -> set[str]:
    with mcap_path.open("rb") as fp:
        summary = make_reader(fp).get_summary()
    if summary is None:
        return set()
    return {channel.topic for channel in summary.channels.values()}


def extract_archive_mcaps(archive: Path, extract_dir: Path) -> list[Path]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tf:
        tf.extractall(extract_dir, filter="data")
    return discover_mcap_files(extract_dir)


def resolve_mcap_files(args: argparse.Namespace, tmp_root: Path) -> list[Path]:
    source_root: Path | None = None
    if args.mcap_file is not None:
        mcaps = [args.mcap_file.resolve()]
    elif args.mcaps_root is not None:
        root = args.mcaps_root.resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"--mcaps-root is not a directory: {root}")
        source_root = root
        mcaps = discover_mcap_files(root)
    else:
        archive = args.mcap_archive.resolve()
        if not archive.is_file():
            raise FileNotFoundError(f"--mcap-archive not found: {archive}")
        source_root = tmp_root / "archive"
        mcaps = extract_archive_mcaps(archive, source_root)

    if args.skip_count < 0:
        raise ValueError("--skip-count must be >= 0")
    if args.max_episodes is not None and args.max_episodes < 0:
        raise ValueError("--max-episodes must be >= 0")
    split_seed = getattr(args, "split_seed", None)
    if split_seed is not None and len(mcaps) > 1:
        random.Random(int(split_seed)).shuffle(mcaps)
    if args.skip_count:
        mcaps = mcaps[int(args.skip_count) :]
    if args.max_episodes is not None:
        mcaps = mcaps[: int(args.max_episodes)]
    # The open-door adapter derives source IDs from parent directories.  Keep
    # an explicit path-to-ID map on argparse.Namespace so nested datasets with
    # repeated episode directory names remain valid in both serial and worker
    # conversion paths.
    if bool(getattr(args, "source_id_from_parent", False)):
        args._source_episode_ids = _source_episode_ids_for_paths(mcaps, root=source_root)
    return mcaps


def ns_from_foxglove_time(timestamp: Any) -> int:
    return int(timestamp.Sec()) * 1_000_000_000 + int(timestamp.Nsec())


def decode_compressed_video(data: bytes, *, fallback_ns: int, source_index: int) -> VideoRecord:
    message = CompressedVideo.GetRootAs(data, 0)
    frame_id_raw = message.FrameId()
    fmt_raw = message.Format()
    return VideoRecord(
        timestamp_ns=ns_from_foxglove_time(message.Timestamp()),
        bag_timestamp_ns=int(fallback_ns),
        frame_id=frame_id_raw.decode("utf-8", errors="replace") if frame_id_raw else "",
        format=fmt_raw.decode("utf-8", errors="replace").lower().strip() if fmt_raw else "",
        data=message.DataAsNumpy().tobytes(),
        source_index=int(source_index),
    )


def decode_pose(data: bytes) -> tuple[int, str, np.ndarray, np.ndarray]:
    message = PoseInFrame.GetRootAs(data, 0)
    pose = message.Pose()
    position = pose.Position()
    orientation = pose.Orientation()
    frame_id_raw = message.FrameId()
    xyz = np.asarray([position.X(), position.Y(), position.Z()], dtype=np.float32)
    quat = np.asarray([orientation.X(), orientation.Y(), orientation.Z(), orientation.W()], dtype=np.float32)
    frame_id = frame_id_raw.decode("utf-8", errors="replace") if frame_id_raw else ""
    return ns_from_foxglove_time(message.Timestamp()), frame_id, xyz, quat


def flatbuffer_root_table(data: bytes) -> Table:
    return Table(data, struct.unpack_from("<I", data, 0)[0])


def decode_jointstates_position_field(data: bytes) -> tuple[int, tuple[str, ...], np.ndarray]:
    root = flatbuffer_root_table(data)

    timestamp_offset = root.Offset(4)
    if not timestamp_offset:
        raise ValueError("JointStates message missing timestamp")
    timestamp_pos = root.Pos + timestamp_offset
    sec = struct.unpack_from("<I", root.Bytes, timestamp_pos)[0]
    nsec = struct.unpack_from("<I", root.Bytes, timestamp_pos + 4)[0]
    timestamp_ns = int(sec) * 1_000_000_000 + int(nsec)

    joints_offset = root.Offset(6)
    if not joints_offset:
        raise ValueError("JointStates message missing joints vector")
    vector_start = root.Vector(joints_offset)
    vector_len = root.VectorLen(joints_offset)

    names: list[str] = []
    values: list[float] = []
    for index in range(vector_len):
        elem = vector_start + index * 4
        joint = Table(root.Bytes, elem + struct.unpack_from("<I", root.Bytes, elem)[0])

        name_offset = joint.Offset(4)
        names.append(joint.String(joint.Pos + name_offset).decode("utf-8", errors="replace") if name_offset else "")

        # The current Cora MCAP stores the per-topic numeric value in the
        # JointState.position field, even for the joint_velocity/joint_effort topics.
        value_offset = joint.Offset(6)
        values.append(float(struct.unpack_from("<d", joint.Bytes, joint.Pos + value_offset)[0]) if value_offset else math.nan)

    return timestamp_ns, tuple(names), np.asarray(values, dtype=np.float32)


def make_pose_stream(records: list[tuple[int, np.ndarray, np.ndarray]]) -> PoseStream:
    records = sorted(records, key=lambda item: item[0])
    timestamps = np.asarray([item[0] for item in records], dtype=np.int64)
    xyz = np.asarray([item[1] for item in records], dtype=np.float32)
    quat = np.asarray([item[2] for item in records], dtype=np.float32)
    euler = np.stack([umi_base.quaternion_xyzw_to_euler_xyz(q) for q in quat], axis=0)
    euler_unwrapped = np.unwrap(euler.astype(np.float64), axis=0).astype(np.float32)
    return PoseStream(timestamps_ns=timestamps, xyz=xyz, euler_unwrapped=euler_unwrapped, quat_xyzw=quat)


def make_gripper_stream(records: list[tuple[int, tuple[str, ...], float]], joint_index: int) -> GripperStream:
    records = sorted(records, key=lambda item: item[0])
    names = records[0][1] if records else tuple()
    return GripperStream(
        timestamps_ns=np.asarray([item[0] for item in records], dtype=np.int64),
        position=np.asarray([item[2] for item in records], dtype=np.float32),
        joint_names=tuple(names),
        joint_index=int(joint_index),
    )


def make_joint_stream(records: list[tuple[int, tuple[str, ...], np.ndarray]]) -> JointStream:
    records = sorted(records, key=lambda item: item[0])
    if not records:
        raise ValueError("cannot build an empty joint stream")
    joint_names = tuple(records[0][1])
    joint_dim = int(records[0][2].shape[0])
    for _timestamp_ns, names, values in records:
        if tuple(names) != joint_names:
            raise ValueError(f"joint names changed within an episode: {joint_names} -> {tuple(names)}")
        if values.shape != (joint_dim,):
            raise ValueError(f"joint dimension changed within an episode: expected {joint_dim}, got {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("joint stream contains non-finite positions")
    return JointStream(
        timestamps_ns=np.asarray([item[0] for item in records], dtype=np.int64),
        position=np.stack([item[2] for item in records], axis=0).astype(np.float32, copy=False),
        joint_names=joint_names,
    )


def validate_video_stream_formats(videos: dict[str, list[VideoRecord]]) -> None:
    for video_key, records in videos.items():
        formats = {record.format for record in records}
        if "" in formats:
            raise ValueError(f"missing video encoding format for {video_key}")
        if len(formats) != 1:
            raise ValueError(f"video encoding format changed within {video_key}: {sorted(formats)}")
        if formats:
            umi_base.codec_name_from_format(next(iter(formats)))


def read_metadata_records(mcap_path: Path) -> dict[str, dict[str, str]]:
    records: dict[str, dict[str, str]] = {}
    with mcap_path.open("rb") as fp:
        reader = make_reader(fp)
        for metadata in reader.iter_metadata():
            records[metadata.name] = {str(key): str(value) for key, value in metadata.metadata.items()}
    return records


def parse_camera_info_metadata(metadata_records: dict[str, dict[str, str]]) -> dict[str, dict[str, Any]]:
    parsed: dict[str, dict[str, Any]] = {}
    for key, raw_value in metadata_records.get("camera_info", {}).items():
        value = json.loads(raw_value)
        if not isinstance(value, dict):
            raise TypeError(f"camera_info entry must decode to an object: {key}")
        parsed[str(key)] = value
    return parsed


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def selected_camera_info_metadata_keys(args: argparse.Namespace) -> dict[str, str]:
    video_keys = (*selected_video_keys(args), *selected_sidecar_video_keys(args))
    return {video_key: CAMERA_INFO_METADATA_KEYS[video_key] for video_key in video_keys}


def scan_batch_camera_info(mcap_paths: list[Path], args: argparse.Namespace) -> dict[str, Any]:
    required_by_video = selected_camera_info_metadata_keys(args)
    required_keys = tuple(required_by_video.values())
    variants: dict[str, dict[str, Any]] = {}
    missing: list[dict[str, str]] = []

    for mcap_path in mcap_paths:
        metadata_records = read_metadata_records(mcap_path)
        parsed = parse_camera_info_metadata(metadata_records)
        absent = [key for key in required_keys if key not in parsed]
        if absent:
            missing.append(
                {
                    "episode_id": mcap_path.parent.name,
                    "mcap_path": str(mcap_path.resolve()),
                    "missing_keys": ",".join(absent),
                }
            )
            continue
        selected = {key: parsed[key] for key in required_keys}
        digest = canonical_json_sha256(selected)
        variant = variants.setdefault(
            digest,
            {
                "sha256": digest,
                "camera_info": selected,
                "source_mcap_path": str(mcap_path.resolve()),
                "episode_ids": [],
            },
        )
        variant["episode_ids"].append(mcap_path.parent.name)

    # A collection day may contain multiple camera calibrations (for example
    # after a camera or lens change). Keep every complete variant so each
    # episode can retain the calibration embedded in its own MCAP. The largest
    # variant remains the fallback for episodes with missing metadata.
    inheritance_enabled = bool(getattr(args, "inherit_missing_camera_info", False))
    if not variants and inheritance_enabled:
        raise ValueError(
            "--inherit-missing-camera-info requires at least one episode with all required camera_info entries"
        )
    canonical = max(variants.values(), key=lambda item: len(item["episode_ids"])) if variants else None
    return {
        "schema": "cora_batch_camera_info_v1",
        "required_by_video_key": required_by_video,
        "canonical_sha256": None if canonical is None else canonical["sha256"],
        "canonical_source_mcap_path": None if canonical is None else canonical["source_mcap_path"],
        "camera_info": None if canonical is None else canonical["camera_info"],
        "embedded_episode_count": 0 if canonical is None else len(canonical["episode_ids"]),
        "missing_episode_count": len(missing),
        "missing_episodes": missing,
        "inheritance_enabled": inheritance_enabled,
        "inherited_episode_count": len(missing) if inheritance_enabled else 0,
        "inherited_episodes": missing if inheritance_enabled else [],
        "total_episode_count": len(mcap_paths),
        "variant_count": len(variants),
        "variants": {
            digest: {
                "sha256": item["sha256"],
                "camera_info": item["camera_info"],
                "source_mcap_path": item["source_mcap_path"],
                "episode_ids": item["episode_ids"],
            }
            for digest, item in variants.items()
        },
    }


def episode_camera_info_report(raw: RawEpisode, args: argparse.Namespace) -> dict[str, Any] | None:
    batch = getattr(args, "_batch_camera_info", None)
    if batch is None:
        return None
    required_by_video = batch["required_by_video_key"]
    parsed = parse_camera_info_metadata(raw.metadata_records)
    required_keys = tuple(required_by_video.values())
    missing_keys = [key for key in required_keys if key not in parsed]
    if all(key in parsed for key in required_keys):
        selected = {key: parsed[key] for key in required_keys}
        digest = canonical_json_sha256(selected)
        variant = batch.get("variants", {}).get(digest)
        if variant is None:
            raise ValueError(f"episode camera_info variant was not registered in batch scan: {digest}")
        source = "embedded"
        source_mcap_path = variant["source_mcap_path"]
    elif bool(getattr(args, "inherit_missing_camera_info", False)):
        if batch.get("canonical_sha256") is None:
            raise ValueError("cannot inherit camera_info because this batch has no complete calibration variant")
        source = "inherited_batch_canonical"
        digest = batch["canonical_sha256"]
        source_mcap_path = batch["canonical_source_mcap_path"]
    else:
        source = "partial_or_missing"
        digest = None
        source_mcap_path = None
    return {
        "source": source,
        "canonical_sha256": batch["canonical_sha256"],
        "camera_info_sha256": digest,
        "camera_info_source_mcap_path": source_mcap_path,
        "canonical_source_mcap_path": batch["canonical_source_mcap_path"],
        "required_by_video_key": required_by_video,
        "missing_keys": missing_keys,
        "available_keys": sorted(parsed),
    }


def episode_start_time_us(raw: RawEpisode) -> int | None:
    raw_value = raw.metadata_records.get("episode", {}).get("start_time_us")
    return int(raw_value) if raw_value is not None else None


WRIST_VIDEO_TOPIC_BY_SIDE = {
    "left": "/camera/coracam_left_arm_left/left_h264/video",
    "right": "/camera/coracam_right_arm_left/left_h264/video",
}


def joint_travel_by_side(mcap_path: Path) -> dict[str, float]:
    """Total absolute joint travel for both arms, read straight from the raw MCAP.

    Read independently of --arm-sides: the gate has to see the arm that is NOT being
    recorded, which is exactly the arm read_raw_episode skips.
    """
    values: dict[str, list[np.ndarray]] = {side: [] for side in GRIPPER_POSITION_TOPICS}
    topics_by_name = {topic: side for side, topic in GRIPPER_POSITION_TOPICS.items()}
    with mcap_path.open("rb") as fp:
        for _schema, channel, message in make_reader(fp).iter_messages(topics=list(topics_by_name)):
            side = topics_by_name.get(channel.topic)
            if side is None:
                continue
            _timestamp_ns, _names, positions = decode_jointstates_position_field(message.data)
            values[side].append(positions[:7].copy())
    travel: dict[str, float] = {}
    for side, frames in values.items():
        if len(frames) < 2:
            travel[side] = 0.0
            continue
        stacked = np.asarray(frames, dtype=np.float64)
        travel[side] = float(np.abs(np.diff(stacked, axis=0)).sum())
    return travel


def wrist_camera_energy(mcap_path: Path, *, sample_frames: int) -> dict[str, float | None]:
    """Mean frame-to-frame pixel change for each arm's wrist camera.

    A wrist camera is bolted to its arm, so it only sees large change when that arm
    moves. This is what separates a genuinely active arm from joint topics that
    merely drift, and it is independent of how the head camera is oriented.
    """
    packets: dict[str, list[bytes]] = {side: [] for side in WRIST_VIDEO_TOPIC_BY_SIDE}
    topics_by_name = {topic: side for side, topic in WRIST_VIDEO_TOPIC_BY_SIDE.items()}
    with mcap_path.open("rb") as fp:
        for _schema, channel, message in make_reader(fp).iter_messages(topics=list(topics_by_name)):
            side = topics_by_name.get(channel.topic)
            if side is None:
                continue
            record = decode_compressed_video(message.data, fallback_ns=int(message.log_time), source_index=0)
            packets[side].append(record.data)

    energy: dict[str, float | None] = {}
    for side, side_packets in packets.items():
        if len(side_packets) < 6:
            energy[side] = None
            continue
        codec = av.CodecContext.create("h264", "r")
        frames: list[np.ndarray] = []
        stride = max(1, len(side_packets) // max(sample_frames, 1))
        for index, data in enumerate(side_packets):
            if index % stride:
                continue
            try:
                for frame in codec.decode(av.packet.Packet(data)):
                    frames.append(frame.to_ndarray(format="gray")[::8, ::8].astype(np.float32))
            except Exception:  # noqa: BLE001 - a broken packet must not fail the gate
                continue
        if len(frames) < 4 or len({frame.shape for frame in frames}) != 1:
            energy[side] = None
            continue
        energy[side] = float(np.abs(np.diff(np.stack(frames), axis=0)).mean())
    return energy


def gate_thresholds(args: argparse.Namespace) -> dict[str, float]:
    return {
        "min_recorded_joint_rad": float(
            getattr(args, "gate_min_recorded_joint_rad", DEFAULT_GATE_MIN_RECORDED_JOINT_RAD)
        ),
        "max_other_joint_rad": float(
            getattr(args, "gate_max_other_joint_rad", DEFAULT_GATE_MAX_OTHER_JOINT_RAD)
        ),
        "min_wrist_energy": float(getattr(args, "gate_min_wrist_energy", DEFAULT_GATE_MIN_WRIST_ENERGY)),
        "wrist_energy_ratio": float(
            getattr(args, "gate_wrist_energy_ratio", DEFAULT_GATE_WRIST_ENERGY_RATIO)
        ),
    }


def decide_active_arm_gate(
    *,
    recorded_side: str,
    joint_travel: dict[str, float],
    load_wrist_energy: Callable[[], dict[str, float | None]],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Pure gate decision, split out from MCAP reading so it can be tested directly.

    `load_wrist_energy` stays a callable because decoding both wrist cameras costs
    seconds per episode: the joint-travel checks reject most bad episodes first and
    the video is only touched when they pass.
    """
    other_side = "left" if recorded_side == "right" else "right"
    report: dict[str, Any] = {
        "recorded_side": recorded_side,
        "joint_travel_rad": {side: round(value, 4) for side, value in joint_travel.items()},
        "thresholds": dict(thresholds),
    }

    def reject(reason: str) -> dict[str, Any]:
        report["verdict"] = "reject"
        report["reason"] = reason
        return report

    if joint_travel.get(recorded_side, 0.0) < thresholds["min_recorded_joint_rad"]:
        return reject("recorded_arm_inactive")
    if joint_travel.get(other_side, 0.0) > thresholds["max_other_joint_rad"]:
        return reject("other_arm_moved")

    energy = load_wrist_energy()
    report["wrist_energy"] = {
        side: None if value is None else round(value, 3) for side, value in energy.items()
    }
    recorded_energy = energy.get(recorded_side)
    other_energy = energy.get(other_side)
    if recorded_energy is None or other_energy is None:
        return reject("wrist_camera_undecodable")
    if max(recorded_energy, other_energy) < thresholds["min_wrist_energy"]:
        return reject("no_visible_motion")
    ratio = thresholds["wrist_energy_ratio"]
    if other_energy > recorded_energy * ratio:
        return reject("wrong_arm_moved")
    if recorded_energy <= other_energy * ratio:
        return reject("both_wrists_active")

    report["verdict"] = "accept"
    return report


def active_arm_gate_report(
    mcap_path: Path,
    *,
    recorded_side: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Decide whether the recorded arm is really the arm that performed the take."""
    sample_frames = int(getattr(args, "gate_wrist_sample_frames", DEFAULT_GATE_WRIST_SAMPLE_FRAMES))
    return decide_active_arm_gate(
        recorded_side=recorded_side,
        joint_travel=joint_travel_by_side(mcap_path),
        load_wrist_energy=lambda: wrist_camera_energy(mcap_path, sample_frames=sample_frames),
        thresholds=gate_thresholds(args),
    )


def should_rotate_head_180(raw: RawEpisode, args: argparse.Namespace) -> bool:
    cutoff = getattr(args, "rotate_head_180_from_start_time_us", None)
    if cutoff is None:
        return False
    start_time_us = episode_start_time_us(raw)
    if start_time_us is None:
        raise ValueError(f"episode metadata is missing start_time_us required for head rotation: {raw.mcap_path}")
    return start_time_us >= int(cutoff)


def rotate_180_pixel_homography(width: int, height: int) -> list[list[float]]:
    return [
        [-1.0, 0.0, float(width - 1)],
        [0.0, -1.0, float(height - 1)],
        [0.0, 0.0, 1.0],
    ]


def read_raw_episode(
    mcap_path: Path,
    *,
    gripper_joint_index: int,
    arm_sides: tuple[str, ...],
    args: argparse.Namespace,
) -> RawEpisode:
    video_topics = selected_video_topic_map(
        args,
        available_topics=read_available_topics(mcap_path),
    )
    video_topics_by_topic = {topic: key for key, topic in video_topics.items()}
    pose_topics_by_topic = {POSE_TOPICS[side]: side for side in arm_sides}
    leader_topics_by_topic = {LEADER_POSE_TOPICS[side]: side for side in arm_sides}
    gripper_topics_by_topic = {GRIPPER_POSITION_TOPICS[side]: side for side in arm_sides}
    wanted_topics = set(video_topics_by_topic) | set(pose_topics_by_topic) | set(leader_topics_by_topic) | set(gripper_topics_by_topic)

    videos: dict[str, list[VideoRecord]] = {key: [] for key in video_topics}
    pose_records: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {side: [] for side in arm_sides}
    leader_records: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {side: [] for side in arm_sides}
    gripper_records: dict[str, list[tuple[int, tuple[str, ...], float]]] = {side: [] for side in arm_sides}
    joint_records: dict[str, list[tuple[int, tuple[str, ...], np.ndarray]]] = {side: [] for side in arm_sides}
    source_index_by_topic: dict[str, int] = {}

    with mcap_path.open("rb") as fp:
        reader = make_reader(fp)
        for _schema, channel, message in reader.iter_messages(topics=list(wanted_topics)):
            topic = channel.topic
            source_index = source_index_by_topic.get(topic, 0)
            source_index_by_topic[topic] = source_index + 1

            video_key = video_topics_by_topic.get(topic)
            if video_key is not None:
                videos[video_key].append(
                    decode_compressed_video(message.data, fallback_ns=int(message.log_time), source_index=source_index)
                )
                continue

            side = pose_topics_by_topic.get(topic)
            if side is not None:
                timestamp_ns, _frame_id, xyz, quat = decode_pose(message.data)
                pose_records[side].append((timestamp_ns, xyz, quat))
                continue

            leader_side = leader_topics_by_topic.get(topic)
            if leader_side is not None:
                timestamp_ns, _frame_id, xyz, quat = decode_pose(message.data)
                leader_records[leader_side].append((timestamp_ns, xyz, quat))
                continue

            gripper_side = gripper_topics_by_topic.get(topic)
            if gripper_side is not None:
                timestamp_ns, joint_names, values = decode_jointstates_position_field(message.data)
                if gripper_joint_index >= values.shape[0]:
                    raise ValueError(
                        f"gripper joint index {gripper_joint_index} out of range for {topic}: "
                        f"dim={values.shape[0]} names={joint_names}"
                    )
                gripper_records[gripper_side].append((timestamp_ns, joint_names, float(values[gripper_joint_index])))
                joint_records[gripper_side].append((timestamp_ns, joint_names, values.copy()))

    missing = [key for key, records in videos.items() if not records]
    missing.extend([f"{side}_eef_pose" for side, records in pose_records.items() if len(records) < 4])
    missing.extend([f"{side}_gripper" for side, records in gripper_records.items() if not records])
    if missing:
        raise ValueError(f"missing required streams: {missing}")
    validate_video_stream_formats(videos)

    metadata_records = read_metadata_records(mcap_path)
    episode_meta = metadata_records.get("episode", {})
    episode_id = (
        source_episode_id_for_path(mcap_path, args)
        if bool(getattr(args, "source_id_from_parent", False))
        else str(episode_meta.get("episode_index") or mcap_path.parent.name)
    )
    return RawEpisode(
        mcap_path=mcap_path,
        episode_id=episode_id,
        videos=videos,
        poses={side: make_pose_stream(records) for side, records in pose_records.items()},
        grippers={side: make_gripper_stream(records, gripper_joint_index) for side, records in gripper_records.items()},
        leader_poses={side: make_pose_stream(records) for side, records in leader_records.items() if len(records) >= 4},
        metadata_records=metadata_records,
        video_topics=video_topics,
        joints={side: make_joint_stream(records) for side, records in joint_records.items()},
    )


def read_gripper_minmax(
    mcap_path: Path,
    *,
    gripper_joint_index: int,
    arm_sides: tuple[str, ...],
) -> dict[str, tuple[float, float, int, tuple[str, ...]]]:
    gripper_topics_by_topic = {GRIPPER_POSITION_TOPICS[side]: side for side in arm_sides}
    mins = {side: math.inf for side in arm_sides}
    maxs = {side: -math.inf for side in arm_sides}
    counts = {side: 0 for side in arm_sides}
    names_by_side: dict[str, tuple[str, ...]] = {}

    with mcap_path.open("rb") as fp:
        reader = make_reader(fp)
        for _schema, channel, message in reader.iter_messages(topics=list(gripper_topics_by_topic)):
            timestamp_ns, joint_names, values = decode_jointstates_position_field(message.data)
            del timestamp_ns
            side = gripper_topics_by_topic[channel.topic]
            if gripper_joint_index >= values.shape[0]:
                raise ValueError(
                    f"gripper joint index {gripper_joint_index} out of range for {channel.topic}: dim={values.shape[0]}"
                )
            value = float(values[gripper_joint_index])
            mins[side] = min(mins[side], value)
            maxs[side] = max(maxs[side], value)
            counts[side] += 1
            names_by_side.setdefault(side, tuple(joint_names))

    return {
        side: (mins[side], maxs[side], counts[side], names_by_side.get(side, tuple()))
        for side in arm_sides
        if counts[side] > 0
    }


def scan_gripper_ranges(
    mcap_paths: list[Path],
    *,
    gripper_joint_index: int,
    arm_sides: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    mins = {side: math.inf for side in arm_sides}
    maxs = {side: -math.inf for side in arm_sides}
    counts = {side: 0 for side in arm_sides}
    names_by_side: dict[str, tuple[str, ...]] = {}
    for index, mcap_path in enumerate(mcap_paths, start=1):
        side_ranges = read_gripper_minmax(
            mcap_path,
            gripper_joint_index=gripper_joint_index,
            arm_sides=arm_sides,
        )
        for side, (side_min, side_max, side_count, joint_names) in side_ranges.items():
            names = tuple(joint_names)
            expected_names = names_by_side.get(side)
            if expected_names is not None and names != expected_names:
                raise ValueError(
                    f"joint names differ across episodes for side={side}: "
                    f"expected={expected_names}, got={names}, mcap={mcap_path}"
                )
            mins[side] = min(mins[side], side_min)
            maxs[side] = max(maxs[side], side_max)
            counts[side] += int(side_count)
            names_by_side.setdefault(side, names)
        print(f"[SCAN] {index}/{len(mcap_paths)} {mcap_path}", flush=True)

    ranges: dict[str, dict[str, Any]] = {}
    for side in arm_sides:
        if counts[side] == 0 or not math.isfinite(mins[side]) or not math.isfinite(maxs[side]):
            raise ValueError(
                f"no gripper samples for requested side={side}; "
                f"requested arm_sides={list(arm_sides)}. "
                "For one-arm recordings, pass for example '--arm-sides right'."
            )
        ranges[side] = {
            "min": float(mins[side]),
            "max": float(maxs[side]),
            "count": int(counts[side]),
            "joint_index": int(gripper_joint_index),
            "joint_name": names_by_side.get(side, tuple())[gripper_joint_index]
            if len(names_by_side.get(side, tuple())) > gripper_joint_index
            else f"joint_{gripper_joint_index}",
            "joint_names": list(names_by_side.get(side, tuple())),
        }
    return ranges


def normalize_gripper(raw_values: np.ndarray, side: str, ranges: dict[str, dict[str, Any]], open_is: str) -> np.ndarray:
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


def euler_xyz_to_matrix(euler: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = [float(v) for v in euler]
    cx, sx = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cz, sz = math.cos(yaw), math.sin(yaw)

    rx = np.asarray([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    ry = np.asarray([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rz = np.asarray([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (rz @ ry @ rx).astype(np.float32, copy=False)


def euler_xyz_to_rot6d(euler_values: np.ndarray) -> np.ndarray:
    values = np.asarray(euler_values, dtype=np.float32)
    if values.ndim == 1:
        values = values[None, :]
    out = np.zeros((values.shape[0], 6), dtype=np.float32)
    for index, euler in enumerate(values):
        matrix = euler_xyz_to_matrix(euler)
        out[index] = np.concatenate([matrix[:, 0], matrix[:, 1]], axis=0)
    return out


def rotation_representation_report(use_rot6d: bool, arm_sides: tuple[str, ...]) -> dict[str, Any]:
    state_action_dim = len(arm_sides) * (10 if use_rot6d else 7)
    if use_rot6d:
        return {
            "type": "rot6d",
            "enabled_by": "--use-rot6d",
            "definition": "first two columns of the xyz-Euler-derived rotation matrix, concatenated column-wise",
            "reference": ROT6D_REFERENCE,
            "state_action_dim": state_action_dim,
        }
    return {
        "type": "euler_xyz",
        "default": True,
        "definition": "UMI-compatible xyz + roll/pitch/yaw + gripper_open per arm",
        "state_action_dim": state_action_dim,
    }


def action_semantics(use_rot6d: bool, arm_sides: tuple[str, ...]) -> str:
    dim = len(arm_sides) * (10 if use_rot6d else 7)
    sides = ",".join(arm_sides)
    if use_rot6d:
        return (
            f"UMI-style EEF forward delta with absolute gripper on {dim}D {sides} state: "
            "xyz+rot6d action[t] = state[t+1] - state[t]; gripper action[t] = normalized absolute "
            "gripper state[t]; final EEF delta row is zero"
        )
    return (
        f"UMI-style EEF forward delta with absolute gripper on {dim}D {sides} state: xyz+rpy action[t] = "
        "state[t+1] - state[t]; Euler deltas are angle-wrapped; gripper action[t] = normalized absolute "
        "gripper state[t]; final EEF delta row is zero"
    )


def action_idle_trim_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "enabled": bool(getattr(args, "trim_action_idle", False)),
        "keep_seconds_each_side": float(
            getattr(args, "action_idle_keep_seconds", DEFAULT_ACTION_IDLE_KEEP_SECONDS)
        ),
        "motion_threshold": float(
            getattr(args, "action_motion_threshold", DEFAULT_ACTION_MOTION_THRESHOLD)
        ),
        "motion_source": (
            "per-frame EEF delta action plus frame-to-frame normalized gripper change; "
            "absolute gripper action values are excluded"
        ),
    }


def action_motion_columns(
    *,
    use_rot6d: bool,
    arm_sides: tuple[str, ...],
) -> tuple[list[int], list[int]]:
    side_dim = 10 if use_rot6d else 7
    pose_dim = side_dim - 1
    pose_columns: list[int] = []
    gripper_columns: list[int] = []
    for side_index, _side in enumerate(arm_sides):
        start = side_index * side_dim
        pose_columns.extend(range(start, start + pose_dim))
        gripper_columns.append(start + pose_dim)
    return pose_columns, gripper_columns


def action_idle_trim_indices(
    action: np.ndarray,
    *,
    use_rot6d: bool,
    arm_sides: tuple[str, ...],
    fps: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    source_count = int(action.shape[0])
    full_indices = np.arange(source_count, dtype=np.int64)
    config = action_idle_trim_config(args)
    keep_frames = int(round(float(config["keep_seconds_each_side"]) * int(fps)))
    report: dict[str, Any] = {
        **config,
        "keep_frames_each_side": keep_frames,
        "source_frame_count": source_count,
        "output_frame_count": source_count,
        "applied": False,
        "motion_detected": False,
        "detected_motion_frames": 0,
        "first_motion_frame_index": None,
        "last_motion_frame_index": None,
        "crop_start_frame_index": 0,
        "crop_stop_frame_index_exclusive": source_count,
        "dropped_prefix_frames": 0,
        "dropped_suffix_frames": 0,
        "dropped_frames": 0,
        "max_motion_signal": 0.0,
    }
    if not config["enabled"] or source_count == 0:
        return full_indices, report

    expected_dim = len(arm_sides) * (10 if use_rot6d else 7)
    if action.ndim != 2 or int(action.shape[1]) != expected_dim:
        raise ValueError(
            f"action shape is incompatible with action-idle trim: expected=(*,{expected_dim}) actual={action.shape}"
        )
    pose_columns, gripper_columns = action_motion_columns(use_rot6d=use_rot6d, arm_sides=arm_sides)
    pose_signal = np.max(np.abs(action[:, pose_columns]), axis=1) if pose_columns else np.zeros(source_count)
    gripper_signal = np.zeros(source_count, dtype=np.float32)
    if source_count > 1 and gripper_columns:
        gripper_signal[:-1] = np.max(
            np.abs(np.diff(action[:, gripper_columns], axis=0)),
            axis=1,
        )
    motion_signal = np.maximum(pose_signal, gripper_signal)
    if not np.isfinite(motion_signal).all():
        raise ValueError("action-idle trim motion signal contains non-finite values")
    report["max_motion_signal"] = float(motion_signal.max(initial=0.0))
    moving = np.flatnonzero(motion_signal > float(config["motion_threshold"]))
    report["detected_motion_frames"] = int(moving.shape[0])
    if moving.size == 0:
        return full_indices, report

    first_motion = int(moving[0])
    last_motion = int(moving[-1])
    crop_start = max(0, first_motion - keep_frames)
    crop_stop = min(source_count, last_motion + keep_frames + 1)
    indices = np.arange(crop_start, crop_stop, dtype=np.int64)
    report.update(
        {
            "motion_detected": True,
            "first_motion_frame_index": first_motion,
            "last_motion_frame_index": last_motion,
            "crop_start_frame_index": crop_start,
            "crop_stop_frame_index_exclusive": crop_stop,
            "dropped_prefix_frames": crop_start,
            "dropped_suffix_frames": source_count - crop_stop,
            "dropped_frames": source_count - int(indices.shape[0]),
            "output_frame_count": int(indices.shape[0]),
            "applied": crop_start > 0 or crop_stop < source_count,
        }
    )
    return indices, report


def repair_terminal_actions(
    *,
    state: np.ndarray,
    action: np.ndarray,
    use_rot6d: bool,
    arm_sides: tuple[str, ...],
) -> None:
    if action.shape[0] == 0:
        return
    pose_columns, gripper_columns = action_motion_columns(use_rot6d=use_rot6d, arm_sides=arm_sides)
    action[-1, pose_columns] = 0.0
    action[:, gripper_columns] = state[:, gripper_columns]


def build_state_and_action_euler(
    raw: RawEpisode,
    target_timestamps_ns: np.ndarray,
    *,
    gripper_ranges: dict[str, dict[str, Any]],
    gripper_open_is: str,
    arm_sides: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    side_arrays: list[np.ndarray] = []
    for side in arm_sides:
        pose = raw.poses[side]
        xyz = umi_base.linear_interpolate(pose.timestamps_ns, pose.xyz, target_timestamps_ns)
        euler = umi_base.linear_interpolate(pose.timestamps_ns, pose.euler_unwrapped, target_timestamps_ns)
        grip_raw = umi_base.linear_interpolate(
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
        side_dim = 7
        for side_index, _side in enumerate(arm_sides):
            start = side_index * side_dim
            action[:-1, start + 3 : start + 6] = umi_base.wrap_angle_delta(
                state[1:, start + 3 : start + 6] - state[:-1, start + 3 : start + 6]
            )
    for side_index, _side in enumerate(arm_sides):
        gripper_index = side_index * 7 + 6
        action[:, gripper_index] = state[:, gripper_index]
    return state, action


def build_state_and_action_rot6d(
    raw: RawEpisode,
    target_timestamps_ns: np.ndarray,
    *,
    gripper_ranges: dict[str, dict[str, Any]],
    gripper_open_is: str,
    arm_sides: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    side_arrays: list[np.ndarray] = []
    for side in arm_sides:
        pose = raw.poses[side]
        xyz = umi_base.linear_interpolate(pose.timestamps_ns, pose.xyz, target_timestamps_ns)
        euler = umi_base.linear_interpolate(pose.timestamps_ns, pose.euler_unwrapped, target_timestamps_ns)
        rot6d = euler_xyz_to_rot6d(euler)
        grip_raw = umi_base.linear_interpolate(
            raw.grippers[side].timestamps_ns,
            raw.grippers[side].position,
            target_timestamps_ns,
        )
        grip = normalize_gripper(grip_raw, side, gripper_ranges, gripper_open_is)[:, None]
        side_arrays.append(np.concatenate([xyz, rot6d, grip], axis=1).astype(np.float32, copy=False))

    state = np.concatenate(side_arrays, axis=1).astype(np.float32, copy=False)
    action = np.zeros_like(state, dtype=np.float32)
    if state.shape[0] > 1:
        action[:-1] = state[1:] - state[:-1]
    for side_index, _side in enumerate(arm_sides):
        gripper_index = side_index * 10 + 9
        action[:, gripper_index] = state[:, gripper_index]
    return state, action


def build_joint_absolute_state_and_action(
    raw: RawEpisode,
    target_timestamps_ns: np.ndarray,
    *,
    arm_sides: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    side_arrays: list[np.ndarray] = []
    for side in arm_sides:
        if side not in raw.joints:
            raise ValueError(f"missing {side} joint stream required by --include-joint-absolute")
        stream = raw.joints[side]
        side_arrays.append(
            umi_base.linear_interpolate(stream.timestamps_ns, stream.position, target_timestamps_ns).astype(
                np.float32,
                copy=False,
            )
        )
    state = np.concatenate(side_arrays, axis=1).astype(np.float32, copy=False)
    action = state.copy()
    if state.shape[0] > 1:
        action[:-1] = state[1:]
    return state, action


def joint_absolute_names(
    *,
    arm_sides: tuple[str, ...],
    joint_names_by_side: dict[str, tuple[str, ...] | list[str]],
) -> list[str]:
    names: list[str] = []
    single_arm = len(arm_sides) == 1
    for side in arm_sides:
        side_names = [str(name) for name in joint_names_by_side[side]]
        names.extend(side_names if single_arm else [f"{side}_{name}" for name in side_names])
    return names


def joint_names_by_side_from_summaries(
    summaries: list[EpisodeSummary],
    *,
    arm_sides: tuple[str, ...],
) -> dict[str, tuple[str, ...]]:
    expected: dict[str, tuple[str, ...]] | None = None
    for summary in summaries:
        joint_report = summary.report.get("joint_absolute")
        if not isinstance(joint_report, dict) or not joint_report.get("enabled"):
            raise ValueError(
                f"episode {summary.episode_index} is missing enabled joint_absolute metadata"
            )
        raw_names = joint_report.get("joint_names")
        if not isinstance(raw_names, dict):
            raise ValueError(f"episode {summary.episode_index} is missing joint names")
        current = {
            side: tuple(str(name) for name in raw_names.get(side, []))
            for side in arm_sides
        }
        missing = [side for side, names in current.items() if not names]
        if missing:
            raise ValueError(
                f"episode {summary.episode_index} is missing joint names for sides: {missing}"
            )
        if expected is None:
            expected = current
        elif current != expected:
            raise ValueError(
                f"joint names differ across episodes: expected={expected} "
                f"episode={summary.episode_index} actual={current}"
            )
    if expected is None:
        raise ValueError("cannot resolve joint names without episode summaries")
    return expected


def image_rectification_report(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "rgb_processing", RGB_PROCESSING_RECORDED) == RGB_PROCESSING_UPSTREAM_RECTIFIED:
        return {
            "undistorted": True,
            "stereo_rectified": True,
            "applied_by": "upstream camera pipeline",
            "converter_remap_applied": False,
            "reason": "Recorded H264 already corresponds to rectified image streams; applying calibration again is incorrect.",
        }
    return {
        "undistorted": False,
        "stereo_rectified": False,
        "applied_by": "none declared",
        "converter_remap_applied": False,
        "reason": "RGB is written exactly as recorded without an additional remap.",
    }


def split_ranges(total_episodes: int, train_ratio: float, eval_split_name: str) -> dict[str, str]:
    if total_episodes <= 0:
        return {}
    if train_ratio <= 0.0:
        return {eval_split_name: f"0:{total_episodes}"}
    if train_ratio >= 1.0 or total_episodes == 1:
        return {"train": f"0:{total_episodes}"}
    train_count = int(round(total_episodes * train_ratio))
    train_count = min(max(train_count, 1), total_episodes - 1)
    return {"train": f"0:{train_count}", eval_split_name: f"{train_count}:{total_episodes}"}


def episode_split(
    episode_index: int,
    *,
    total_episodes: int,
    train_ratio: float,
    eval_split_name: str,
) -> str:
    ranges = split_ranges(total_episodes, train_ratio, eval_split_name)
    if "train" not in ranges:
        return eval_split_name
    train_stop = int(ranges["train"].split(":", maxsplit=1)[1])
    return "train" if episode_index < train_stop else eval_split_name


def sensor_valid_time_range(raw: RawEpisode) -> tuple[int, int]:
    min_valid_ts = max(
        [int(stream.timestamps_ns[0]) for stream in raw.poses.values()]
        + [int(stream.timestamps_ns[0]) for stream in raw.grippers.values()]
    )
    max_valid_ts = min(
        [int(stream.timestamps_ns[-1]) for stream in raw.poses.values()]
        + [int(stream.timestamps_ns[-1]) for stream in raw.grippers.values()]
    )
    if min_valid_ts > max_valid_ts:
        raise ValueError("pose/gripper streams have no common valid time range")
    return min_valid_ts, max_valid_ts


def select_aligned_targets(raw: RawEpisode, *, tolerance_ns: int) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    anchor_records = raw.videos[ANCHOR_VIDEO_KEY]
    anchor_timestamps = np.asarray([record.timestamp_ns for record in anchor_records], dtype=np.int64)
    all_video_keys = list(raw.videos.keys())
    video_timestamps_by_key = {
        key: np.asarray([record.timestamp_ns for record in raw.videos[key]], dtype=np.int64)
        for key in all_video_keys
    }

    min_valid_ts, max_valid_ts = sensor_valid_time_range(raw)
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
        indices, diffs = umi_base.nearest_indices(video_timestamps_by_key[key], target_timestamps)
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


def count_decodable_video_frames(records: list[VideoRecord]) -> int:
    return int(umi_base.decodable_video_source_indices(records).shape[0])


def trim_targets_to_decodable_videos(
    *,
    raw: RawEpisode,
    target_timestamps_ns: np.ndarray,
    selected_indices: dict[str, np.ndarray],
    report: dict[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    all_video_keys = list(raw.videos.keys())
    decoded_source_indices = {
        key: umi_base.decodable_video_source_indices(raw.videos[key])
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


def contiguous_index_ranges(indices: np.ndarray) -> list[list[int]]:
    values = np.asarray(indices, dtype=np.int64)
    if values.size == 0:
        return []
    if np.any(np.diff(values) <= 0):
        raise ValueError("index ranges require strictly increasing values")
    starts = np.concatenate(([0], np.flatnonzero(np.diff(values) > 1) + 1))
    ends = np.concatenate((starts[1:] - 1, [values.shape[0] - 1]))
    return [[int(values[start]), int(values[end])] for start, end in zip(starts, ends, strict=True)]


def uniform_ticks_between(
    *,
    origin_ns: int,
    start_ns: int,
    end_ns: int,
    fps: int,
) -> np.ndarray:
    if fps <= 0:
        raise ValueError("fps must be positive")
    if end_ns < start_ns:
        raise ValueError("uniform time range is empty")
    fps = int(fps)

    def tick_timestamp_ns(tick: int) -> int:
        return int(origin_ns) + (int(tick) * 1_000_000_000 + fps // 2) // fps

    first_tick = (int(start_ns - origin_ns) * fps) // 1_000_000_000
    while tick_timestamp_ns(first_tick) < start_ns:
        first_tick += 1
    while tick_timestamp_ns(first_tick - 1) >= start_ns:
        first_tick -= 1

    last_tick = (int(end_ns - origin_ns) * fps) // 1_000_000_000
    while tick_timestamp_ns(last_tick + 1) <= end_ns:
        last_tick += 1
    while tick_timestamp_ns(last_tick) > end_ns:
        last_tick -= 1
    if last_tick < first_tick:
        raise ValueError("uniform time range contains no complete output ticks")
    ticks = np.arange(first_tick, last_tick + 1, dtype=np.int64)
    offsets_ns = (ticks * 1_000_000_000 + fps // 2) // fps
    return np.asarray(origin_ns, dtype=np.int64) + offsets_ns


def select_uniform_decodable_targets(
    raw: RawEpisode,
    *,
    fps: int,
    sync_tolerance_ns: int,
    max_fill_gap_ns: int | None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    all_video_keys = list(raw.videos.keys())
    anchor_records = raw.videos[ANCHOR_VIDEO_KEY]
    sensor_start_ns, sensor_end_ns = sensor_valid_time_range(raw)
    decoded_source_indices: dict[str, np.ndarray] = {}
    decoded_timestamps_ns: dict[str, np.ndarray] = {}

    for key in all_video_keys:
        source_indices = umi_base.decodable_video_source_indices(raw.videos[key])
        if source_indices.size == 0:
            raise ValueError(f"no decodable video frames for {key}")
        if np.any(np.diff(source_indices) <= 0):
            raise ValueError(f"decoded source indices are not strictly increasing for {key}")
        decoded_source_indices[key] = source_indices
        decoded_timestamps_ns[key] = np.asarray(
            [raw.videos[key][int(index)].timestamp_ns for index in source_indices],
            dtype=np.int64,
        )

    raw_common_start_ns = max(
        sensor_start_ns,
        *[int(records[0].timestamp_ns) for records in raw.videos.values()],
    )
    raw_common_end_ns = min(
        sensor_end_ns,
        *[int(records[-1].timestamp_ns) for records in raw.videos.values()],
    )
    decoded_common_start_ns = max(
        sensor_start_ns,
        *[int(timestamps[0]) for timestamps in decoded_timestamps_ns.values()],
    )
    decoded_common_end_ns = min(
        sensor_end_ns,
        *[int(timestamps[-1]) for timestamps in decoded_timestamps_ns.values()],
    )
    anchor_origin_ns = int(anchor_records[0].timestamp_ns)
    raw_common_ticks = uniform_ticks_between(
        origin_ns=anchor_origin_ns,
        start_ns=raw_common_start_ns,
        end_ns=raw_common_end_ns,
        fps=fps,
    )
    target_timestamps_ns = uniform_ticks_between(
        origin_ns=anchor_origin_ns,
        start_ns=decoded_common_start_ns,
        end_ns=decoded_common_end_ns,
        fps=fps,
    )

    selected_indices: dict[str, np.ndarray] = {}
    video_sync: dict[str, dict[str, Any]] = {}
    for key in all_video_keys:
        nearest_decoded_positions, offsets_ns = umi_base.nearest_indices(
            decoded_timestamps_ns[key],
            target_timestamps_ns,
        )
        max_offset_ns = int(offsets_ns.max()) if offsets_ns.size else 0
        if max_fill_gap_ns is not None and max_offset_ns > max_fill_gap_ns:
            raise ValueError(
                f"video gap exceeds max fill threshold for {key}: "
                f"max_offset_ms={max_offset_ns / 1e6:.3f}, limit_ms={max_fill_gap_ns / 1e6:.3f}"
            )
        source_indices = decoded_source_indices[key][nearest_decoded_positions]
        if np.any(np.diff(source_indices) < 0):
            raise ValueError(f"nearest decodable video mapping regressed for {key}")
        selected_indices[key] = source_indices
        undecodable = np.setdiff1d(
            np.arange(len(raw.videos[key]), dtype=np.int64),
            decoded_source_indices[key],
            assume_unique=True,
        )
        video_sync[key] = {
            "source_frames": len(raw.videos[key]),
            "decoded_frames": int(decoded_source_indices[key].shape[0]),
            "undecodable_source_frames": int(undecodable.shape[0]),
            "undecodable_source_index_ranges": contiguous_index_ranges(undecodable),
            "selected_unique_decoded_frames": int(np.unique(source_indices).shape[0]),
            "repeated_output_frames": int(target_timestamps_ns.shape[0] - np.unique(source_indices).shape[0]),
            "max_offset_ms": float(max_offset_ns / 1e6),
            "mean_offset_ms": float(offsets_ns.mean() / 1e6) if offsets_ns.size else 0.0,
            "target_frames_over_half_period": int((offsets_ns * 2 > 1_000_000_000 // int(fps)).sum()),
            "target_frames_over_sync_tolerance": int((offsets_ns > sync_tolerance_ns).sum()),
        }

    anchor_timestamps_ns = np.asarray([record.timestamp_ns for record in anchor_records], dtype=np.int64)
    return target_timestamps_ns, selected_indices, {
        "anchor_video_key": ANCHOR_VIDEO_KEY,
        "anchor_source_frames": int(anchor_timestamps_ns.shape[0]),
        "valid_time_range_ns": [sensor_start_ns, sensor_end_ns],
        "dropped_outside_pose_or_gripper_range": int(
            ((anchor_timestamps_ns < sensor_start_ns) | (anchor_timestamps_ns > sensor_end_ns)).sum()
        ),
        "max_sync_offset_ms": float(sync_tolerance_ns / 1e6),
        "timeline": {
            "mode": "uniform_30hz_nearest_decodable_video",
            "fps": int(fps),
            "period_ns": 1_000_000_000 / int(fps),
            "source_common_range_ns": [raw_common_start_ns, raw_common_end_ns],
            "decoded_common_range_ns": [decoded_common_start_ns, decoded_common_end_ns],
            "boundary_ticks_removed_by_decode_availability": int(
                raw_common_ticks.shape[0] - target_timestamps_ns.shape[0]
            ),
            "max_fill_gap_ms": None if max_fill_gap_ns is None else float(max_fill_gap_ns / 1e6),
        },
        "video_sync": video_sync,
        "dropped_by_video_sync": 0,
        "output_frames": int(target_timestamps_ns.shape[0]),
    }


def state_names(*, use_rot6d: bool, arm_sides: tuple[str, ...]) -> list[str]:
    names: list[str] = []
    for side in arm_sides:
        names.extend([f"{side}_eef_x", f"{side}_eef_y", f"{side}_eef_z"])
        if use_rot6d:
            names.extend(
                [
                    f"{side}_eef_rot6d_c0_x",
                    f"{side}_eef_rot6d_c0_y",
                    f"{side}_eef_rot6d_c0_z",
                    f"{side}_eef_rot6d_c1_x",
                    f"{side}_eef_rot6d_c1_y",
                    f"{side}_eef_rot6d_c1_z",
                ]
            )
        else:
            names.extend([f"{side}_eef_roll", f"{side}_eef_pitch", f"{side}_eef_yaw"])
        names.append(f"{side}_gripper_open")
    return names


def action_names(*, use_rot6d: bool, arm_sides: tuple[str, ...]) -> list[str]:
    names: list[str] = []
    for side in arm_sides:
        names.extend([f"{side}_delta_x", f"{side}_delta_y", f"{side}_delta_z"])
        if use_rot6d:
            names.extend(
                [
                    f"{side}_delta_rot6d_c0_x",
                    f"{side}_delta_rot6d_c0_y",
                    f"{side}_delta_rot6d_c0_z",
                    f"{side}_delta_rot6d_c1_x",
                    f"{side}_delta_rot6d_c1_y",
                    f"{side}_delta_rot6d_c1_z",
                ]
            )
        else:
            names.extend([f"{side}_delta_roll", f"{side}_delta_pitch", f"{side}_delta_yaw"])
        names.append(f"{side}_gripper_open")
    return names


def feature_definition(
    first_summary: EpisodeSummary,
    first_video_infos: dict[str, dict[str, Any]],
    *,
    use_rot6d: bool,
    arm_sides: tuple[str, ...],
    include_joint_absolute: bool = False,
    joint_feature_names: list[str] | None = None,
) -> dict[str, Any]:
    del first_summary
    state_feature_names = state_names(use_rot6d=use_rot6d, arm_sides=arm_sides)
    action_feature_names = action_names(use_rot6d=use_rot6d, arm_sides=arm_sides)
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [len(state_feature_names)], "names": state_feature_names},
        "action": {"dtype": "float32", "shape": [len(action_feature_names)], "names": action_feature_names},
    }
    if include_joint_absolute:
        if not joint_feature_names:
            raise ValueError("joint feature names are required when joint absolute features are enabled")
        features["observation.state.joint_absolute"] = {
            "dtype": "float32",
            "shape": [len(joint_feature_names)],
            "names": joint_feature_names,
        }
        features["action.joint_absolute"] = {
            "dtype": "float32",
            "shape": [len(joint_feature_names)],
            "names": joint_feature_names,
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


def convert_episode(
    *,
    raw: RawEpisode,
    episode_index: int,
    global_start_index: int,
    root: Path,
    gripper_ranges: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> EpisodeBuild:
    tolerance_ns = int(float(args.max_sync_offset_ms) * 1e6)
    arm_sides = selected_arm_sides(args)
    gate_report: dict[str, Any] | None = None
    if bool(getattr(args, "active_arm_gate", False)):
        gate_report = active_arm_gate_report(
            raw.mcap_path,
            recorded_side=arm_sides[0],
            args=args,
        )
        if gate_report["verdict"] == "reject":
            raise ValueError(
                f"active-arm gate rejected episode: {gate_report['reason']} "
                f"(joint_travel_rad={gate_report['joint_travel_rad']}, "
                f"wrist_energy={gate_report.get('wrist_energy')})"
            )
    if args.video_shortfall_policy == VIDEO_SHORTFALL_POLICY_RESAMPLE:
        max_fill_gap_ms = float(getattr(args, "max_video_fill_gap_ms", DEFAULT_MAX_VIDEO_FILL_GAP_MS))
        max_fill_gap_ns = int(max_fill_gap_ms * 1e6) if max_fill_gap_ms > 0.0 else None
        target_timestamps_ns, selected_indices, alignment_report = select_uniform_decodable_targets(
            raw,
            fps=int(args.fps),
            sync_tolerance_ns=tolerance_ns,
            max_fill_gap_ns=max_fill_gap_ns,
        )
    else:
        target_timestamps_ns, selected_indices, alignment_report = select_aligned_targets(
            raw,
            tolerance_ns=tolerance_ns,
        )
    if args.video_shortfall_policy == "trim":
        target_timestamps_ns, selected_indices, alignment_report = trim_targets_to_decodable_videos(
            raw=raw,
            target_timestamps_ns=target_timestamps_ns,
            selected_indices=selected_indices,
            report=alignment_report,
        )
    if target_timestamps_ns.shape[0] < int(args.min_frames):
        raise ValueError(f"episode too short after RGB alignment: {target_timestamps_ns.shape[0]}")

    if args.use_rot6d:
        state, action = build_state_and_action_rot6d(
            raw,
            target_timestamps_ns,
            gripper_ranges=gripper_ranges,
            gripper_open_is=args.gripper_open_is,
            arm_sides=arm_sides,
        )
    else:
        state, action = build_state_and_action_euler(
            raw,
            target_timestamps_ns,
            gripper_ranges=gripper_ranges,
            gripper_open_is=args.gripper_open_is,
            arm_sides=arm_sides,
        )
    joint_state: np.ndarray | None = None
    joint_action: np.ndarray | None = None
    if bool(getattr(args, "include_joint_absolute", False)):
        joint_state, joint_action = build_joint_absolute_state_and_action(
            raw,
            target_timestamps_ns,
            arm_sides=arm_sides,
        )
    trim_indices, action_trim_report = action_idle_trim_indices(
        action,
        use_rot6d=bool(args.use_rot6d),
        arm_sides=arm_sides,
        fps=int(args.fps),
        args=args,
    )
    alignment_report["output_frames_before_action_idle_trim"] = int(target_timestamps_ns.shape[0])
    alignment_report["action_idle_trim"] = action_trim_report
    if action_trim_report["applied"]:
        target_timestamps_ns = target_timestamps_ns[trim_indices]
        selected_indices = {
            video_key: indices[trim_indices]
            for video_key, indices in selected_indices.items()
        }
        state = state[trim_indices].copy()
        action = action[trim_indices].copy()
        repair_terminal_actions(
            state=state,
            action=action,
            use_rot6d=bool(args.use_rot6d),
            arm_sides=arm_sides,
        )
        if joint_state is not None and joint_action is not None:
            joint_state = joint_state[trim_indices].copy()
            joint_action = joint_action[trim_indices].copy()
            joint_action[-1] = joint_state[-1]
    alignment_report["output_frames"] = int(target_timestamps_ns.shape[0])
    if target_timestamps_ns.shape[0] < int(args.min_frames):
        raise ValueError(f"episode too short after action-idle trim: {target_timestamps_ns.shape[0]}")
    if args.video_shortfall_policy == VIDEO_SHORTFALL_POLICY_RESAMPLE:
        timestamps = (np.arange(target_timestamps_ns.shape[0], dtype=np.float64) / float(args.fps)).astype(np.float32)
    else:
        timestamps = ((target_timestamps_ns - target_timestamps_ns[0]).astype(np.float64) / 1e9).astype(np.float32)
    video_keys = selected_video_keys(args)
    sidecar_video_keys = selected_sidecar_video_keys(args)
    rotate_head_180 = should_rotate_head_180(raw, args)

    def encode_video(video_key: str, *, sidecar: bool) -> int:
        encode_kwargs: dict[str, Any] = {
            "records": raw.videos[video_key],
            "selected_indices": selected_indices[video_key],
            "output_path": umi_base.video_path_for(root, episode_index, video_key, sidecar=sidecar),
            "fps": int(args.fps),
            "args": args,
        }
        if rotate_head_180 and video_key in HEAD_VIDEO_KEYS:
            encode_kwargs["rotate_180"] = True
        return int(umi_base.encode_selected_video(**encode_kwargs))

    encoded_counts: dict[str, int] = {}
    for video_key in video_keys:
        encoded_counts[video_key] = encode_video(video_key, sidecar=False)
    for video_key in sidecar_video_keys:
        encoded_counts[video_key] = encode_video(video_key, sidecar=True)

    for video_key, count in encoded_counts.items():
        if count != int(target_timestamps_ns.shape[0]):
            raise ValueError(
                f"encoded frame count mismatch for {video_key}: "
                f"encoded={count}, expected={target_timestamps_ns.shape[0]}"
            )

    stats = umi_base.build_stats(
        timestamps=timestamps,
        episode_index=episode_index,
        global_start_index=global_start_index,
        state=state,
        action=action,
        video_keys=video_keys,
    )
    if joint_state is not None and joint_action is not None:
        stats["observation.state.joint_absolute"] = umi_base.feature_stats(joint_state, keepdims=False)
        stats["action.joint_absolute"] = umi_base.feature_stats(joint_action, keepdims=False)
    camera_info_report = episode_camera_info_report(raw, args)
    report = {
        "episode_index": episode_index,
        "source_episode_id": raw.episode_id,
        "source_mcap_path": str(raw.mcap_path),
        "platform": "Cora cart / small-cart data collection platform",
        "image_rectification": image_rectification_report(args),
        "head_orientation_correction": {
            "applied": rotate_head_180,
            "selection_field": "episode.start_time_us",
            "episode_start_time_us": episode_start_time_us(raw),
            "cutoff_start_time_us": getattr(args, "rotate_head_180_from_start_time_us", None),
            "operation": "rotate decoded RGB by 180 degrees after upstream stereo rectification"
            if rotate_head_180
            else "identity",
            "applied_video_keys": [
                key
                for key in (*video_keys, *sidecar_video_keys)
                if rotate_head_180 and key in HEAD_VIDEO_KEYS
            ],
            "pixel_mapping": "u_out = width - 1 - u_source; v_out = height - 1 - v_source"
            if rotate_head_180
            else "identity",
        },
        "camera_info": camera_info_report,
        "active_arm_sides": list(arm_sides),
        "active_arm_gate": gate_report if gate_report is not None else {"enabled": False},
        "action_idle_trim": action_trim_report,
        "rotation_representation": rotation_representation_report(bool(args.use_rot6d), arm_sides),
        "eef_pose_source": POSE_TOPICS,
        "leader_pose_source": LEADER_POSE_TOPICS,
        "pose_interpolation": {
            "target": "RGB anchor timestamps",
            "method": (
                "piecewise linear interpolation on xyz and unwrapped xyz Euler angles, then Euler -> rot6d"
                if args.use_rot6d
                else "piecewise linear interpolation on xyz and unwrapped xyz Euler angles"
            ),
        },
        "action_semantics": action_semantics(bool(args.use_rot6d), arm_sides),
        "gripper": {
            "normalized": True,
            "output_range": [0.0, 1.0],
            "semantics": "0=closed, 1=open",
            "action_semantics": "current normalized absolute opening; not a delta",
            "open_is_raw": args.gripper_open_is,
            "global_raw_ranges": gripper_ranges,
        },
        "joint_absolute": (
            {
                "enabled": True,
                "state_semantics": "raw absolute joint position interpolated to the head-left RGB timestamp",
                "action_semantics": "next raw absolute joint position; final row repeats the terminal state",
                "normalized": False,
                "source_topics": {side: GRIPPER_POSITION_TOPICS[side] for side in arm_sides},
                "joint_names": {side: list(raw.joints[side].joint_names) for side in arm_sides},
            }
            if joint_state is not None
            else {"enabled": False}
        ),
        "video_shortfall_policy": args.video_shortfall_policy,
        "parquet_timestamp_policy": (
            "uniform_frame_index_over_fps"
            if args.video_shortfall_policy == VIDEO_SHORTFALL_POLICY_RESAMPLE
            else "source_head_left_relative_time"
        ),
        "video_source_topics": raw.video_topics,
        "alignment": alignment_report,
        "encoded_frame_counts": encoded_counts,
        "metadata_records": raw.metadata_records,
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
        joint_state=joint_state,
        joint_action=joint_action,
    )


def build_arrow_schema(
    state_dim: int,
    action_dim: int,
    *,
    joint_dim: int | None,
) -> pa.Schema:
    fields = [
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
    if joint_dim is not None:
        fields.extend(
            [
                pa.field("observation.state.joint_absolute", pa.list_(pa.float32(), list_size=joint_dim)),
                pa.field("action.joint_absolute", pa.list_(pa.float32(), list_size=joint_dim)),
            ]
        )
    return pa.schema(fields)


def write_episode_parquet(root: Path, build: EpisodeBuild, global_start_index: int) -> None:
    if (build.joint_state is None) != (build.joint_action is None):
        raise ValueError("joint state and action must either both be present or both be absent")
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
    joint_dim: int | None = None
    if build.joint_state is not None and build.joint_action is not None:
        joint_dim = int(build.joint_state.shape[1])
        rows["observation.state.joint_absolute"] = build.joint_state.astype(np.float32, copy=False)
        rows["action.joint_absolute"] = build.joint_action.astype(np.float32, copy=False)
    schema = build_arrow_schema(build.state.shape[1], build.action.shape[1], joint_dim=joint_dim)
    arrays = [umi_base.array_for_column(rows[name], schema.field(name).type) for name in schema.names]
    table = pa.Table.from_arrays(arrays, schema=schema)
    path = root / DEFAULT_DATA_PATH.format(
        episode_chunk=build.episode_index // DEFAULT_CHUNKS_SIZE,
        episode_index=build.episode_index,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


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


def cleanup_episode_artifacts(root: Path, episode_index: int) -> None:
    parquet_path = root / DEFAULT_DATA_PATH.format(
        episode_chunk=episode_index // DEFAULT_CHUNKS_SIZE,
        episode_index=episode_index,
    )
    if parquet_path.exists():
        parquet_path.unlink()
    for video_key in [*VIDEO_TOPICS.keys(), *SIDECAR_VIDEO_TOPICS.keys()]:
        for sidecar in (False, True):
            path = umi_base.video_path_for(root, episode_index, video_key, sidecar=sidecar)
            if path.exists():
                path.unlink()
            tmp = path.with_suffix(path.suffix + ".tmp")
            if tmp.exists():
                tmp.unlink()


def batch_video_topic_report(
    summaries: list[EpisodeSummary],
    video_keys: tuple[str, ...],
) -> tuple[dict[str, str | None], dict[str, list[str]]]:
    variants: dict[str, list[str]] = {}
    for video_key in video_keys:
        selected = sorted(
            {
                str(summary.report["video_source_topics"][video_key])
                for summary in summaries
            }
        )
        if not selected:
            raise ValueError(f"no source topic recorded for video key: {video_key}")
        variants[video_key] = selected
    resolved = {
        video_key: topics[0] if len(topics) == 1 else None
        for video_key, topics in variants.items()
    }
    return resolved, variants


def batch_action_idle_trim_report(
    summaries: list[EpisodeSummary],
    args: argparse.Namespace,
) -> dict[str, Any]:
    reports = [
        summary.report.get("action_idle_trim", {})
        for summary in summaries
    ]
    return {
        **action_idle_trim_config(args),
        "episode_count": len(reports),
        "motion_detected_episode_count": sum(bool(report.get("motion_detected")) for report in reports),
        "no_motion_detected_episode_count": sum(not bool(report.get("motion_detected")) for report in reports),
        "trimmed_episode_count": sum(bool(report.get("applied")) for report in reports),
        "total_source_frames": sum(int(report.get("source_frame_count", 0)) for report in reports),
        "total_output_frames": sum(int(report.get("output_frame_count", 0)) for report in reports),
        "total_dropped_frames": sum(int(report.get("dropped_frames", 0)) for report in reports),
        "total_dropped_prefix_frames": sum(
            int(report.get("dropped_prefix_frames", 0)) for report in reports
        ),
        "total_dropped_suffix_frames": sum(
            int(report.get("dropped_suffix_frames", 0)) for report in reports
        ),
    }


def write_metadata(
    *,
    root: Path,
    summaries: list[EpisodeSummary],
    skipped: list[dict[str, Any]],
    gripper_ranges: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    if not summaries:
        raise ValueError("no converted episodes")
    arm_sides = selected_arm_sides(args)
    video_keys = selected_video_keys(args)
    sidecar_video_keys = selected_sidecar_video_keys(args)
    primary_video_topics, primary_video_topic_variants = batch_video_topic_report(summaries, video_keys)
    sidecar_video_topics, sidecar_video_topic_variants = batch_video_topic_report(
        summaries,
        sidecar_video_keys,
    )
    include_joint_absolute = bool(getattr(args, "include_joint_absolute", False))
    joint_feature_names = (
        joint_absolute_names(
            arm_sides=arm_sides,
            joint_names_by_side=joint_names_by_side_from_summaries(
                summaries,
                arm_sides=arm_sides,
            ),
        )
        if include_joint_absolute
        else None
    )
    first_index = summaries[0].episode_index
    first_video_infos = {
        key: umi_base.video_info(umi_base.video_path_for(root, first_index, key, sidecar=False))
        for key in video_keys
    }
    head_video_info = first_video_infos[ANCHOR_VIDEO_KEY]
    head_width = int(head_video_info["video.width"])
    head_height = int(head_video_info["video.height"])
    orientation_cutoff_us = getattr(args, "rotate_head_180_from_start_time_us", None)
    rotated_episode_count = sum(
        bool(summary.report["head_orientation_correction"]["applied"])
        for summary in summaries
    )
    batch_camera_info = getattr(args, "_batch_camera_info", None)
    camera_info_document = (
        {
            **batch_camera_info,
            "canonical_applies_to_missing_episodes": bool(batch_camera_info["inheritance_enabled"]),
            "output_image_orientation": {
                "source_camera_info_applies_before_orientation_correction": True,
                "identity_pixel_homography": [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "rotate_180_pixel_homography": rotate_180_pixel_homography(head_width, head_height),
                "rotated_projection_composition": "P_output = H_rotate_180 @ P_source",
                "rotated_intrinsics_composition": "K_output = H_rotate_180 @ K_source",
                "per_episode_transform_field": (
                    "meta/cora_cart_conversion_report.json:episodes[].head_orientation_correction"
                ),
            },
        }
        if batch_camera_info is not None
        else None
    )
    features = feature_definition(
        summaries[0],
        first_video_infos,
        use_rot6d=bool(args.use_rot6d),
        arm_sides=arm_sides,
        include_joint_absolute=include_joint_absolute,
        joint_feature_names=joint_feature_names,
    )
    state_dim = int(features["observation.state"]["shape"][0])
    action_dim = int(features["action"]["shape"][0])
    joint_dim = (
        int(features["observation.state.joint_absolute"]["shape"][0])
        if include_joint_absolute
        else None
    )
    total_frames = sum(summary.length for summary in summaries)
    action_trim_summary = batch_action_idle_trim_report(summaries, args)
    unique_source_ids = {summary.source_episode_id for summary in summaries}
    if bool(getattr(args, "source_id_from_parent", False)) and len(unique_source_ids) != len(summaries):
        raise ValueError("source episode IDs derived from MCAP parent directories are not unique")
    eval_split_name = str(getattr(args, "eval_split_name", "val"))
    splits = split_ranges(len(summaries), float(args.train_ratio), eval_split_name)
    info = {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": resolved_robot_type(args),
        "repo_id": args.repo_id,
        "total_episodes": len(summaries),
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": len(summaries) * len(video_keys),
        "total_chunks": math.ceil(len(summaries) / DEFAULT_CHUNKS_SIZE),
        "chunks_size": DEFAULT_CHUNKS_SIZE,
        "fps": int(args.fps),
        "splits": splits,
        "data_path": DEFAULT_DATA_PATH,
        "video_path": DEFAULT_VIDEO_PATH,
        "features": features,
    }
    umi_base.write_json(root / "meta/info.json", info)
    umi_base.write_jsonl(root / "meta/tasks.jsonl", [{"task_index": 0, "task": args.task_text}])
    umi_base.write_jsonl(
        root / "meta/episodes.jsonl",
        [
            {
                "episode_index": summary.episode_index,
                "tasks": [args.task_text],
                "length": summary.length,
                "raw_file_name": summary.source_mcap_name,
                "source_episode_id": summary.source_episode_id,
                "source_mcap_path": summary.report["source_mcap_path"],
                "split": episode_split(
                    summary.episode_index,
                    total_episodes=len(summaries),
                    train_ratio=float(args.train_ratio),
                    eval_split_name=eval_split_name,
                ),
            }
            for summary in summaries
        ],
    )
    umi_base.write_jsonl(
        root / "meta/episodes_stats.jsonl",
        [{"episode_index": summary.episode_index, "stats": summary.stats} for summary in summaries],
    )
    umi_base.write_json(root / "meta/stats.json", umi_base.aggregate_stats(summaries))
    umi_base.write_json(
        root / "meta/fastwam_shape_meta_suggestion.json",
        {
            "shape_meta": {
                "images": [
                    {
                        "key": key.removeprefix("observation.images."),
                        "raw_shape": [3, features[key]["shape"][0], features[key]["shape"][1]],
                        "shape": [3, 224, 224],
                    }
                    for key in video_keys
                ],
                "action": [
                    {"key": "default", "raw_shape": action_dim, "shape": action_dim},
                    *(
                        [{"key": "joint_absolute", "raw_shape": joint_dim, "shape": joint_dim}]
                        if joint_dim is not None
                        else []
                    ),
                ],
                "state": [
                    {"key": "default", "raw_shape": state_dim, "shape": state_dim},
                    *(
                        [{"key": "joint_absolute", "raw_shape": joint_dim, "shape": joint_dim}]
                        if joint_dim is not None
                        else []
                    ),
                ],
            },
            "num_output_cameras": len(video_keys),
        },
    )
    umi_base.write_json(
        root / "meta/cora_cart_conversion_report.json",
        {
            "schema": "cora_cart_mcap_to_lerobot_v21_report_v3",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "input": {
                "mcap_file": str(args.mcap_file.resolve()) if args.mcap_file is not None else None,
                "mcaps_root": str(args.mcaps_root.resolve()) if args.mcaps_root is not None else None,
                "mcap_archive": str(args.mcap_archive.resolve()) if args.mcap_archive is not None else None,
            },
            "output_root": str(root.resolve()),
            "platform": "Cora cart / small-cart data collection platform",
            "task": args.task_text,
            "source_episode_id": {
                "mode": "mcap_parent_directory"
                if bool(getattr(args, "source_id_from_parent", False))
                else "episode_metadata_with_parent_fallback",
                "unique_count": len(unique_source_ids),
            },
            "split": {
                "ratio": float(args.train_ratio),
                "seed": getattr(args, "split_seed", None),
                "ranges": splits,
                "assignment": "deterministic shuffled episode order followed by contiguous ranges"
                if getattr(args, "split_seed", None) is not None
                else "source order followed by contiguous ranges",
            },
            "converted_episode_count": len(summaries),
            "skipped_episode_count": len(skipped),
            "skipped": skipped,
            "parallel_conversion": {
                "num_workers_requested": int(getattr(args, "num_workers", 0)),
                "num_workers_effective": int(getattr(args, "_resolved_num_workers", 1)),
            },
            "state_action": {
                "style": "UMI EEF forward delta with absolute gripper",
                "active_arm_sides": list(arm_sides),
                "state_dim": state_dim,
                "action_dim": action_dim,
                "rotation_representation": rotation_representation_report(bool(args.use_rot6d), arm_sides),
                "action_semantics": action_semantics(bool(args.use_rot6d), arm_sides),
                "joint_absolute": (
                    {
                        "state_key": "observation.state.joint_absolute",
                        "action_key": "action.joint_absolute",
                        "dim": joint_dim,
                        "feature_names": joint_feature_names,
                        "state_semantics": "raw absolute joint position at the RGB timestamp",
                        "action_semantics": "next raw absolute joint position; final row repeats the terminal state",
                        "normalized": False,
                    }
                    if include_joint_absolute
                    else {"enabled": False}
                ),
            },
            "rgb_anchor": {
                "mode": "head_left RGB timestamps",
                "primary_video_keys": list(video_keys),
                "primary_video_topics": primary_video_topics,
                "primary_video_topic_variants": primary_video_topic_variants,
                "sidecar_video_keys": list(sidecar_video_keys),
                "sidecar_video_topics": sidecar_video_topics,
                "sidecar_video_topic_variants": sidecar_video_topic_variants,
                "sidecar_video_topic_candidates": {
                    key: list(candidates)
                    for key, candidates in SIDECAR_VIDEO_TOPIC_CANDIDATES.items()
                    if key in sidecar_video_keys
                },
                "sidecar_video_path": DEFAULT_SIDECAR_VIDEO_PATH,
                "right_eye_sidecars_enabled": bool(sidecar_video_keys),
                "max_sync_offset_ms": float(args.max_sync_offset_ms),
            },
            "head_orientation_correction": {
                "enabled": orientation_cutoff_us is not None,
                "selection": "episode.start_time_us >= cutoff_start_time_us",
                "cutoff_start_time_us": orientation_cutoff_us,
                "cutoff_utc": (
                    datetime.fromtimestamp(
                        int(orientation_cutoff_us) / 1e6, timezone.utc
                    ).isoformat()
                    if orientation_cutoff_us is not None
                    else None
                ),
                "rotated_episode_count": rotated_episode_count,
                "identity_episode_count": len(summaries) - rotated_episode_count,
                "video_keys": [
                    key for key in (*video_keys, *sidecar_video_keys) if key in HEAD_VIDEO_KEYS
                ],
                "operation": "180-degree pixel rotation after upstream stereo rectification",
                "pixel_homography": rotate_180_pixel_homography(head_width, head_height),
            },
            "image_rectification": image_rectification_report(args),
            "camera_info": camera_info_document,
            "hand_eye_calibration": {
                "available": False,
                "notes": "No camera-to-EEF or base-to-head transform is present in this batch.",
            },
            "eef_pose_source": {side: POSE_TOPICS[side] for side in arm_sides},
            "leader_pose_source": {side: LEADER_POSE_TOPICS[side] for side in arm_sides},
            "pose_interpolation": {
                "method": (
                    "piecewise linear interpolation on xyz and unwrapped xyz Euler angles, followed by Euler -> rot6d"
                    if args.use_rot6d
                    else "piecewise linear interpolation on xyz and unwrapped xyz Euler angles"
                ),
            },
            "video_shortfall_policy": args.video_shortfall_policy,
            "video_timeline": {
                "timestamp_policy": (
                    "uniform_frame_index_over_fps"
                    if args.video_shortfall_policy == VIDEO_SHORTFALL_POLICY_RESAMPLE
                    else "source_head_left_relative_time"
                ),
                "max_video_fill_gap_ms": float(
                    getattr(args, "max_video_fill_gap_ms", DEFAULT_MAX_VIDEO_FILL_GAP_MS)
                ),
                "quality_failure": "episode is skipped when a nearest decodable video frame exceeds the limit",
            },
            "video_quality_gate": {
                "enabled": args.video_shortfall_policy == VIDEO_SHORTFALL_POLICY_RESAMPLE,
                "criterion": "maximum nearest decoded-frame offset across all selected cameras",
                "max_allowed_offset_ms": float(
                    getattr(args, "max_video_fill_gap_ms", DEFAULT_MAX_VIDEO_FILL_GAP_MS)
                ),
                "accepted_episode_count": len(summaries),
                "rejected_episode_count": len(skipped),
            },
            "action_idle_trim": action_trim_summary,
            "active_arm_gate": {
                "enabled": bool(getattr(args, "active_arm_gate", False)),
                "criterion": (
                    "the recorded arm must be the arm that moved: joint travel on the recorded arm, "
                    "no appreciable travel on the other arm, and the recorded arm's wrist camera "
                    "must dominate the other wrist camera"
                ),
                "thresholds": {
                    "min_recorded_joint_rad": float(
                        getattr(args, "gate_min_recorded_joint_rad", DEFAULT_GATE_MIN_RECORDED_JOINT_RAD)
                    ),
                    "max_other_joint_rad": float(
                        getattr(args, "gate_max_other_joint_rad", DEFAULT_GATE_MAX_OTHER_JOINT_RAD)
                    ),
                    "min_wrist_energy": float(
                        getattr(args, "gate_min_wrist_energy", DEFAULT_GATE_MIN_WRIST_ENERGY)
                    ),
                    "wrist_energy_ratio": float(
                        getattr(args, "gate_wrist_energy_ratio", DEFAULT_GATE_WRIST_ENERGY_RATIO)
                    ),
                },
                "rejected_by_reason": dict(
                    sorted(
                        Counter(
                            str(record.get("error", "")).split("active-arm gate rejected episode: ")[-1].split(" (")[0]
                            for record in skipped
                            if "active-arm gate rejected episode" in str(record.get("error", ""))
                        ).items()
                    )
                ),
            },
            "gripper": {
                "normalized": True,
                "semantics": "0=closed, 1=open",
                "action_semantics": "current normalized absolute opening; not a delta",
                "joint_absolute": {
                    "normalized": False,
                    "semantics": "raw source j7/G2P position",
                },
                "open_is_raw": args.gripper_open_is,
                "global_raw_ranges": gripper_ranges,
            },
            "episodes": [summary.report for summary in summaries],
        },
    )
    if camera_info_document is not None:
        umi_base.write_json(root / "meta/camera_info.json", camera_info_document)


def validate_args(args: argparse.Namespace) -> None:
    selected_arm_sides(args)
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.max_sync_offset_ms <= 0:
        raise ValueError("--max-sync-offset-ms must be positive")
    if float(getattr(args, "max_video_fill_gap_ms", DEFAULT_MAX_VIDEO_FILL_GAP_MS)) < 0.0:
        raise ValueError("--max-video-fill-gap-ms must be >= 0")
    if float(getattr(args, "action_idle_keep_seconds", DEFAULT_ACTION_IDLE_KEEP_SECONDS)) < 0.0:
        raise ValueError("--action-idle-keep-seconds must be >= 0")
    if float(getattr(args, "action_motion_threshold", DEFAULT_ACTION_MOTION_THRESHOLD)) < 0.0:
        raise ValueError("--action-motion-threshold must be >= 0")
    if args.min_frames <= 1:
        raise ValueError("--min-frames must be greater than 1")
    if args.gripper_joint_index < 0:
        raise ValueError("--gripper-joint-index must be >= 0")
    if int(getattr(args, "num_workers", 0)) < 0:
        raise ValueError("--num-workers must be >= 0")
    if not (0.0 <= args.train_ratio <= 1.0):
        raise ValueError("--train-ratio must be in [0, 1]")
    if bool(getattr(args, "inherit_missing_camera_info", False)) and (
        getattr(args, "rgb_processing", RGB_PROCESSING_RECORDED) != RGB_PROCESSING_UPSTREAM_RECTIFIED
    ):
        raise ValueError("--inherit-missing-camera-info requires --rgb-processing upstream-rectified")
    rotation_cutoff = getattr(args, "rotate_head_180_from_start_time_us", None)
    if rotation_cutoff is not None and int(rotation_cutoff) <= 0:
        raise ValueError("--rotate-head-180-from-start-time-us must be positive")
    if bool(getattr(args, "active_arm_gate", False)):
        if len(selected_arm_sides(args)) != 1:
            raise ValueError("--active-arm-gate requires exactly one --arm-sides value")
        if float(getattr(args, "gate_min_recorded_joint_rad", DEFAULT_GATE_MIN_RECORDED_JOINT_RAD)) <= 0.0:
            raise ValueError("--gate-min-recorded-joint-rad must be positive")
        if float(getattr(args, "gate_max_other_joint_rad", DEFAULT_GATE_MAX_OTHER_JOINT_RAD)) < 0.0:
            raise ValueError("--gate-max-other-joint-rad must be >= 0")
        if float(getattr(args, "gate_min_wrist_energy", DEFAULT_GATE_MIN_WRIST_ENERGY)) < 0.0:
            raise ValueError("--gate-min-wrist-energy must be >= 0")
        if float(getattr(args, "gate_wrist_energy_ratio", DEFAULT_GATE_WRIST_ENERGY_RATIO)) < 1.0:
            raise ValueError("--gate-wrist-energy-ratio must be >= 1")
        if int(getattr(args, "gate_wrist_sample_frames", DEFAULT_GATE_WRIST_SAMPLE_FRAMES)) < 4:
            raise ValueError("--gate-wrist-sample-frames must be >= 4")
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(f"output root exists; pass --overwrite to replace: {args.output_root}")


def resolve_num_workers(requested: int, total_episodes: int) -> int:
    if requested < 0:
        raise ValueError("--num-workers must be >= 0")
    if total_episodes <= 1:
        return 1
    if requested == 0:
        try:
            requested = len(os.sched_getaffinity(0))
        except (AttributeError, NotImplementedError, OSError):
            requested = os.cpu_count() or 1
    return max(1, min(int(requested), int(total_episodes)))


def convert_all_serial(
    *,
    mcaps: list[Path],
    output_root: Path,
    gripper_ranges: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[EpisodeSummary], list[dict[str, Any]], int]:
    summaries: list[EpisodeSummary] = []
    skipped: list[dict[str, Any]] = []
    global_start_index = 0
    for source_position, mcap_path in enumerate(mcaps):
        episode_index = len(summaries)
        try:
            raw = read_raw_episode(
                mcap_path,
                gripper_joint_index=int(args.gripper_joint_index),
                arm_sides=selected_arm_sides(args),
                args=args,
            )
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
                "episode_id": source_episode_id_for_path(mcap_path, args),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            skipped.append(record)
            print(f"[SKIP] {record['episode_id']}: {type(exc).__name__}: {exc}", flush=True)
            if not args.continue_on_error:
                raise
    return summaries, skipped, global_start_index


def convert_one_episode_worker(
    *,
    source_position: int,
    mcap_path: Path,
    output_root: Path,
    gripper_ranges: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[int, EpisodeBuild]:
    raw = read_raw_episode(
        mcap_path,
        gripper_joint_index=int(args.gripper_joint_index),
        arm_sides=selected_arm_sides(args),
        args=args,
    )
    build = convert_episode(
        raw=raw,
        episode_index=source_position,
        global_start_index=0,
        root=output_root,
        gripper_ranges=gripper_ranges,
        args=args,
    )
    build.report["source_position"] = source_position
    return source_position, build


def move_episode_video_artifacts(
    root: Path,
    source_episode_index: int,
    target_episode_index: int,
    *,
    video_keys: tuple[str, ...],
    sidecar_video_keys: tuple[str, ...],
) -> None:
    if source_episode_index == target_episode_index:
        return
    for sidecar, keys in ((False, video_keys), (True, sidecar_video_keys)):
        for video_key in keys:
            source = umi_base.video_path_for(root, source_episode_index, video_key, sidecar=sidecar)
            target = umi_base.video_path_for(root, target_episode_index, video_key, sidecar=sidecar)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                target.unlink()
            if not source.exists():
                raise FileNotFoundError(f"missing encoded video before episode reindex: {source}")
            source.replace(target)


def finalize_episode_build(
    *,
    root: Path,
    build: EpisodeBuild,
    final_episode_index: int,
    global_start_index: int,
) -> EpisodeSummary:
    provisional_episode_index = build.episode_index
    move_episode_video_artifacts(
        root,
        provisional_episode_index,
        final_episode_index,
        video_keys=build.video_keys,
        sidecar_video_keys=build.sidecar_video_keys,
    )
    build.episode_index = final_episode_index
    build.stats = umi_base.build_stats(
        timestamps=build.timestamps,
        episode_index=final_episode_index,
        global_start_index=global_start_index,
        state=build.state,
        action=build.action,
        video_keys=build.video_keys,
    )
    if build.joint_state is not None and build.joint_action is not None:
        build.stats["observation.state.joint_absolute"] = umi_base.feature_stats(
            build.joint_state,
            keepdims=False,
        )
        build.stats["action.joint_absolute"] = umi_base.feature_stats(
            build.joint_action,
            keepdims=False,
        )
    build.report["episode_index"] = final_episode_index
    if provisional_episode_index != final_episode_index:
        build.report["provisional_episode_index"] = provisional_episode_index
    return write_episode_artifacts(root, build, global_start_index)


def convert_all_parallel(
    *,
    mcaps: list[Path],
    output_root: Path,
    gripper_ranges: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[EpisodeSummary], list[dict[str, Any]], int]:
    worker_count = resolve_num_workers(int(getattr(args, "num_workers", 0)), len(mcaps))
    args._resolved_num_workers = worker_count
    if worker_count <= 1:
        return convert_all_serial(
            mcaps=mcaps,
            output_root=output_root,
            gripper_ranges=gripper_ranges,
            args=args,
        )

    print(f"[INFO] converting episodes in parallel num_workers={worker_count}", flush=True)
    results: dict[int, EpisodeBuild] = {}
    skipped: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        future_to_source = {
            executor.submit(
                convert_one_episode_worker,
                source_position=source_position,
                mcap_path=mcap_path,
                output_root=output_root,
                gripper_ranges=gripper_ranges,
                args=args,
            ): (source_position, mcap_path)
            for source_position, mcap_path in enumerate(mcaps)
        }
        completed = 0
        for future in as_completed(future_to_source):
            source_position, mcap_path = future_to_source[future]
            try:
                result_source_position, build = future.result()
                results[result_source_position] = build
                completed += 1
                print(
                    f"[OK] worker {completed}/{len(mcaps)} source_position={result_source_position} "
                    f"source={build.source_episode_id} frames={build.length}",
                    flush=True,
                )
            except Exception as exc:
                cleanup_episode_artifacts(output_root, source_position)
                record = {
                    "source_position": source_position,
                    "mcap_path": str(mcap_path),
                    "episode_id": source_episode_id_for_path(mcap_path, args),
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

    with tempfile.TemporaryDirectory(prefix="cora_mcap_lerobot_") as tmp:
        tmp_root = Path(tmp)
        mcaps = resolve_mcap_files(args, tmp_root)
        if not mcaps:
            raise SystemExit("No .mcap files found")
        print(f"[INFO] found_episodes={len(mcaps)}")
        for mcap_path in mcaps:
            print(f"  {mcap_path}")

        if getattr(args, "rgb_processing", RGB_PROCESSING_RECORDED) == RGB_PROCESSING_UPSTREAM_RECTIFIED:
            print("[INFO] scanning batch camera_info", flush=True)
            args._batch_camera_info = scan_batch_camera_info(mcaps, args)
            print(
                "[INFO] camera_info "
                f"sha256={args._batch_camera_info['canonical_sha256']} "
                f"embedded={args._batch_camera_info['embedded_episode_count']} "
                f"inherited={args._batch_camera_info['inherited_episode_count']} "
                f"variants={args._batch_camera_info['variant_count']}",
                flush=True,
            )

        if output_root.exists():
            shutil.rmtree(output_root)
        output_root.mkdir(parents=True, exist_ok=True)

        print("[INFO] scanning gripper global min/max")
        gripper_ranges = scan_gripper_ranges(
            mcaps,
            gripper_joint_index=int(args.gripper_joint_index),
            arm_sides=selected_arm_sides(args),
        )
        print(f"[INFO] gripper_ranges={gripper_ranges}")

        summaries, skipped, global_start_index = convert_all_parallel(
            mcaps=mcaps,
            output_root=output_root,
            gripper_ranges=gripper_ranges,
            args=args,
        )

    write_metadata(root=output_root, summaries=summaries, skipped=skipped, gripper_ranges=gripper_ranges, args=args)
    archive_path = umi_base.make_archive(output_root, args.archive)
    print("[DONE] Cora cart LeRobot v2.1 conversion")
    print(f"  output_root={output_root}")
    print(f"  converted_episodes={len(summaries)}")
    print(f"  skipped_episodes={len(skipped)}")
    print(f"  total_frames={global_start_index}")
    print(f"  num_workers={getattr(args, '_resolved_num_workers', 1)}")
    if archive_path is not None:
        print(f"  archive={archive_path}")


if __name__ == "__main__":
    main()
