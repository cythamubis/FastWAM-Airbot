#!/usr/bin/env python3
"""Convert Cora/AIRBOT open-door MCAP batches into LeRobot v2.1.

This adapter covers the new-workstation July batches, including raw RGB and
upstream-rectified inputs. It exports the single right arm using the same
dual-representation contract as the Cora push-cart datasets:

  observation.state = absolute xyz + roll/pitch/yaw + gripper_open
  action_pose[t] = observation.state_pose[t + 1] - observation.state_pose[t]
  action_gripper[t] = observation.state_gripper[t]
  action_pose[-1] = 0
  observation.state.joint_absolute = raw arm joints + raw gripper
  action.joint_absolute[t] = observation.state.joint_absolute[t + 1]
  action.joint_absolute[-1] = observation.state.joint_absolute[-1]

The recorded H264 streams in the original batch are stored upside down, so
output MP4 frames are rotated 180 degrees by default while encoding. Use
``--no-rotate-180`` for already upright input. Input rectification is declared
explicitly because some batches are raw while newer batches are rectified and
center-cropped upstream.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import av
import cv2
import numpy as np
import yaml

import convert_cora_mcap_to_lerobot_v21 as cora_base


DATA_ROOT = Path("/DATA/disk1/home/zoyo/data")
DEFAULT_MCAPS_ROOT = DATA_ROOT / "7_extracted"
DEFAULT_OUTPUT_ROOT = DATA_ROOT / "7_lerobot_v21_open_door"
DEFAULT_TASK_TEXT = "open the door"
DEFAULT_REPO_ID = "zoyo/cora_airbot_open_door_lerobot_v21"
DEFAULT_ROBOT_TYPE = "cora_airbot_right_arm"
DEFAULT_FPS = 30
INPUT_RGB_PROCESSING_RAW = "raw"
INPUT_RGB_PROCESSING_RECTIFIED_CENTER_CROP = "stereo-rectified-center-crop"
INPUT_RGB_PROCESSING_CONVERTER_RECTIFY_CENTER_CROP = "raw-stereo-rectify-center-crop"
CALIBRATION_IMAGE_SIZE = (640, 512)
RECORDED_IMAGE_SIZE = (640, 480)
CENTER_CROP_TOP = 16
CALIBRATION_MEMBERS = {
    "observation.images.head_left": "calibration/head/stereo.yaml",
    "observation.images.right_wrist_left": "calibration/right_wrist/stereo.yaml",
}
SENSITIVE_METADATA_KEY_TOKENS = (
    "token",
    "secret",
    "password",
    "credential",
    "api_key",
    "access_key",
)

VIDEO_TOPICS = {
    "observation.images.head_left": "/camera/coracam_head/left_h264/video",
    "observation.images.right_wrist_left": "/camera/coracam_left_wrist/left_h264/video",
}
POSE_TOPICS = {
    "right": "/observation/airbot_play/arm/end_effector_pose",
}
GRIPPER_POSITION_TOPICS = {
    "right": "/observation/airbot_play/g2t/parallel_position",
}
ARM_JOINT_POSITION_TOPICS = {
    "right": "/observation/airbot_play/arm/joint_position",
}
JOINT_ABSOLUTE_NAMES = {
    "right": ("j0", "j1", "j2", "j3", "j4", "j5", "j6"),
}
_BASE_READ_RAW_EPISODE = cora_base.read_raw_episode


def natural_sort_key(value: str) -> list[tuple[int, int | str]]:
    key: list[tuple[int, int | str]] = []
    for part in re.split(r"(\d+)", value):
        if not part:
            continue
        if part.isdigit():
            key.append((0, int(part)))
        else:
            key.append((1, part.lower()))
    return key


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert the new workstation Cora/AIRBOT open-door MCAP batch into "
            "a FastWAM-compatible LeRobot v2.1 dataset."
        )
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mcap-file", type=Path, help="Single .mcap file.")
    group.add_argument(
        "--mcaps-root",
        type=Path,
        default=DEFAULT_MCAPS_ROOT,
        help=(
            "Root directory to scan recursively for episode MCAPs "
            f"(.mcap and .MCAP). Default: {DEFAULT_MCAPS_ROOT}"
        ),
    )
    group.add_argument("--mcap-archive", type=Path, help="tar/tar.xz/tar.gz archive containing .mcap files.")

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"LeRobot dataset root to create. Default: {DEFAULT_OUTPUT_ROOT}",
    )
    parser.add_argument("--task-text", type=str, default=DEFAULT_TASK_TEXT)
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--robot-type", type=str, default=DEFAULT_ROBOT_TYPE)
    parser.add_argument(
        "--input-rgb-processing",
        choices=(
            INPUT_RGB_PROCESSING_RAW,
            INPUT_RGB_PROCESSING_RECTIFIED_CENTER_CROP,
            INPUT_RGB_PROCESSING_CONVERTER_RECTIFY_CENTER_CROP,
        ),
        default=INPUT_RGB_PROCESSING_RAW,
        help=(
            "How RGB is processed. stereo-rectified-center-crop declares upstream correction; "
            "raw-stereo-rectify-center-crop applies the external main stereo calibrations in this converter. "
            "Both calibrated modes use the 640x512 to 640x480 center-crop convention."
        ),
    )
    parser.add_argument(
        "--calibration-archive",
        type=Path,
        help="External calibration archive; required for both calibrated RGB processing modes.",
    )
    parser.add_argument(
        "--gripper-open-is",
        choices=("min", "max"),
        default="max",
        help="Which raw g2t value means open; subagent/video check indicates max=open for this batch.",
    )
    parser.add_argument("--max-sync-offset-ms", type=float, default=cora_base.DEFAULT_SYNC_TOLERANCE_MS)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--skip-count", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Deterministically shuffle episodes before assigning train/eval ranges.",
    )
    parser.add_argument(
        "--eval-split-name",
        choices=("val", "eval"),
        default="eval",
        help="Name of the held-out split. Default matches the corrected push-cart export.",
    )
    parser.add_argument(
        "--include-joint-absolute",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export raw absolute right-arm joints alongside the default EEF representation.",
    )
    parser.add_argument("--video-codec", type=str, default="h264", choices=("h264", "libx264", "mpeg4"))
    parser.add_argument("--video-crf", type=int, default=23)
    parser.add_argument("--video-gop", type=int, default=2)
    parser.add_argument(
        "--rotate-180",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Rotate decoded RGB frames by 180 degrees before encoding. Enabled by default for the original "
            "AIRBOT open-door batches; use --no-rotate-180 for already upright input."
        ),
    )
    parser.add_argument(
        "--video-shortfall-policy",
        choices=(cora_base.VIDEO_SHORTFALL_POLICY_RESAMPLE, "trim", "skip"),
        default=cora_base.VIDEO_SHORTFALL_POLICY_RESAMPLE,
    )
    parser.add_argument(
        "--max-video-fill-gap-ms",
        type=float,
        default=cora_base.DEFAULT_MAX_VIDEO_FILL_GAP_MS,
    )
    parser.add_argument(
        "--trim-action-idle",
        action="store_true",
        help=(
            "Trim leading and trailing idle spans around detected action after the uniform video timeline is "
            "selected. State, action, joint state/action, video indices, and timestamps are cropped together."
        ),
    )
    parser.add_argument(
        "--action-idle-keep-seconds",
        type=float,
        default=cora_base.DEFAULT_ACTION_IDLE_KEEP_SECONDS,
        help=(
            "Idle context retained before the first action and after the last action. "
            f"Default: {cora_base.DEFAULT_ACTION_IDLE_KEEP_SECONDS:.1f} second."
        ),
    )
    parser.add_argument(
        "--action-motion-threshold",
        type=float,
        default=cora_base.DEFAULT_ACTION_MOTION_THRESHOLD,
        help=(
            "Per-frame threshold for EEF delta or normalized gripper change to count as action. "
            "The absolute gripper action column itself is not treated as motion."
        ),
    )
    parser.add_argument(
        "--num-workers",
        "--workers",
        dest="num_workers",
        type=int,
        default=0,
        help="Episode conversion workers. 0 uses all CPUs; 1 keeps serial conversion.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--archive", choices=("none", "tar", "tar.gz"), default="none")
    parser.add_argument("--continue-on-error", action="store_true", default=True)

    args = parser.parse_args()
    args.arm_sides = ["right"]
    args.gripper_joint_index = 0
    args.skip_right_eye_sidecars = True
    args.use_rot6d = False
    args.source_id_from_parent = True
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sanitize_metadata_records(metadata_records: Any) -> dict[str, dict[str, str]]:
    """Keep useful episode metadata without exporting recording credentials.

    The AIRBOT recorder stores its complete ``config_toml`` in MCAP metadata.
    That configuration can contain service tokens, so reports retain only its
    SHA256 fingerprint. Explicitly sensitive metadata keys are redacted too.
    """
    if not isinstance(metadata_records, dict):
        return {}

    sanitized: dict[str, dict[str, str]] = {}
    for record_name, raw_values in metadata_records.items():
        if not isinstance(raw_values, dict):
            continue
        safe_values: dict[str, str] = {}
        for key, value in raw_values.items():
            key_text = str(key)
            value_text = str(value)
            key_lower = key_text.lower()
            if key_lower == "config_toml":
                safe_values["config_toml_sha256"] = hashlib.sha256(value_text.encode("utf-8")).hexdigest()
                safe_values["config_toml"] = "<omitted: recorder configuration may contain credentials>"
            elif any(token in key_lower for token in SENSITIVE_METADATA_KEY_TOKENS):
                safe_values[key_text] = "<redacted>"
            else:
                safe_values[key_text] = value_text
        sanitized[str(record_name)] = safe_values
    return sanitized


def prepare_input_rgb_processing(args: argparse.Namespace) -> None:
    calibration_archive = args.calibration_archive
    calibrated_modes = {
        INPUT_RGB_PROCESSING_RECTIFIED_CENTER_CROP,
        INPUT_RGB_PROCESSING_CONVERTER_RECTIFY_CENTER_CROP,
    }
    if args.input_rgb_processing in calibrated_modes and calibration_archive is None:
        raise ValueError(f"--calibration-archive is required for {args.input_rgb_processing} input")
    if calibration_archive is None:
        args._calibration_sha256 = None
        return

    calibration_archive = calibration_archive.resolve()
    if not calibration_archive.is_file():
        raise FileNotFoundError(f"--calibration-archive not found: {calibration_archive}")
    if args.input_rgb_processing == INPUT_RGB_PROCESSING_CONVERTER_RECTIFY_CENTER_CROP:
        with ZipFile(calibration_archive) as archive:
            missing = [member for member in CALIBRATION_MEMBERS.values() if member not in archive.namelist()]
        if missing:
            raise ValueError(f"calibration archive missing required members: {missing}")
    args.calibration_archive = calibration_archive
    args._calibration_sha256 = sha256_file(calibration_archive)


def calibration_source_report(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "archive": str(args.calibration_archive),
        "sha256": str(args._calibration_sha256),
    }


def center_crop_report() -> dict[str, int]:
    return {
        "left": 0,
        "top": CENTER_CROP_TOP,
        "right": RECORDED_IMAGE_SIZE[0],
        "bottom": CALIBRATION_IMAGE_SIZE[1] - CENTER_CROP_TOP,
    }


def image_rectification_report(args: argparse.Namespace) -> dict[str, Any]:
    if args.input_rgb_processing == INPUT_RGB_PROCESSING_RECTIFIED_CENTER_CROP:
        return {
            "undistorted": True,
            "rectified": True,
            "input_undistorted": True,
            "input_rectified": True,
            "input_rgb_processing": INPUT_RGB_PROCESSING_RECTIFIED_CENTER_CROP,
            "converter_undistortion_applied": False,
            "calibration_available": True,
            "calibration_source": calibration_source_report(args),
            "calibration_image_size": list(CALIBRATION_IMAGE_SIZE),
            "recorded_image_size": list(RECORDED_IMAGE_SIZE),
            "rectified_image_center_crop": center_crop_report(),
            "notes": (
                "Stereo rectification was applied upstream at 640x512, followed by a centered vertical crop "
                "of 16 pixels from the top and bottom. The converter does not apply calibration again."
            ),
        }
    if args.input_rgb_processing == INPUT_RGB_PROCESSING_CONVERTER_RECTIFY_CENTER_CROP:
        return {
            "undistorted": True,
            "rectified": True,
            "input_undistorted": False,
            "input_rectified": False,
            "input_rgb_processing": INPUT_RGB_PROCESSING_CONVERTER_RECTIFY_CENTER_CROP,
            "converter_undistortion_applied": True,
            "calibration_available": True,
            "calibration_source": calibration_source_report(args),
            "calibration_members_by_video_key": dict(CALIBRATION_MEMBERS),
            "calibration_image_size": list(CALIBRATION_IMAGE_SIZE),
            "input_recorded_image_size": list(RECORDED_IMAGE_SIZE),
            "output_recorded_image_size": list(RECORDED_IMAGE_SIZE),
            "input_image_center_crop": center_crop_report(),
            "rectified_image_center_crop": center_crop_report(),
            "remap": {
                "model": "OpenCV initUndistortRectifyMap using left-eye K/D/R1/P1 from main stereo YAML",
                "crop_adjustment": "subtract 16 from input K.cy and output P1.cy",
                "interpolation": "linear",
                "border_mode": "constant",
            },
            "notes": (
                "The recorded raw 640x480 frame and the target rectified 640x480 frame are modeled as centered "
                "vertical crops of the 640x512 calibration space. Rectification is applied before the optional "
                "180-degree rotation."
            ),
        }
    return {
        "undistorted": False,
        "rectified": False,
        "input_undistorted": False,
        "input_rectified": False,
        "input_rgb_processing": INPUT_RGB_PROCESSING_RAW,
        "converter_undistortion_applied": False,
        "calibration_available": False,
        "notes": "Input RGB is treated as raw; the converter applies only the configured optional 180-degree rotation.",
    }


def build_center_cropped_left_rectification_maps(calibration: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if tuple(int(value) for value in (calibration.get("width"), calibration.get("height"))) != CALIBRATION_IMAGE_SIZE:
        raise ValueError(
            f"calibration size must be {CALIBRATION_IMAGE_SIZE}, got "
            f"{(calibration.get('width'), calibration.get('height'))}"
        )
    left = calibration.get("left")
    if not isinstance(left, dict):
        raise ValueError("stereo calibration missing left camera section")

    camera_matrix = np.asarray(left["K"], dtype=np.float64).reshape(3, 3).copy()
    distortion = np.asarray(left["distortion_coefficients"], dtype=np.float64).reshape(-1)
    rectification = np.asarray(calibration["R1"], dtype=np.float64).reshape(3, 3)
    projection = np.asarray(calibration["P1"], dtype=np.float64).reshape(3, 4)[:, :3].copy()
    camera_matrix[1, 2] -= CENTER_CROP_TOP
    projection[1, 2] -= CENTER_CROP_TOP
    map_x, map_y = cv2.initUndistortRectifyMap(
        camera_matrix,
        distortion,
        rectification,
        projection,
        RECORDED_IMAGE_SIZE,
        cv2.CV_32FC1,
    )
    return np.asarray(map_x, dtype=np.float32), np.asarray(map_y, dtype=np.float32)


@lru_cache(maxsize=len(CALIBRATION_MEMBERS))
def load_center_cropped_left_rectification_maps(
    calibration_archive: str,
    calibration_member: str,
) -> tuple[np.ndarray, np.ndarray]:
    with ZipFile(calibration_archive) as archive:
        calibration = yaml.safe_load(archive.read(calibration_member))
    if not isinstance(calibration, dict):
        raise TypeError(f"calibration YAML root must be an object: {calibration_member}")
    return build_center_cropped_left_rectification_maps(calibration)


def rectification_maps_for_output(
    args: argparse.Namespace,
    output_path: Path,
) -> tuple[np.ndarray, np.ndarray] | None:
    if args.input_rgb_processing != INPUT_RGB_PROCESSING_CONVERTER_RECTIFY_CENTER_CROP:
        return None
    video_key = output_path.parent.name
    calibration_member = CALIBRATION_MEMBERS.get(video_key)
    if calibration_member is None:
        raise ValueError(f"no calibration mapping for output video key: {video_key}")
    return load_center_cropped_left_rectification_maps(str(args.calibration_archive), calibration_member)


def resolve_num_workers(requested: int, total_episodes: int) -> int:
    if requested < 0:
        raise ValueError("--num-workers must be >= 0")
    if total_episodes <= 1:
        return 1
    if requested == 0:
        return min(os.cpu_count() or 1, total_episodes)
    return min(int(requested), total_episodes)


def state_names(*, use_rot6d: bool, arm_sides: tuple[str, ...]) -> list[str]:
    if use_rot6d:
        raise ValueError("This batch adapter only supports xyz+rpy+gripper 7D state.")
    if arm_sides != ("right",):
        raise ValueError(f"This batch adapter only supports right arm output, got {arm_sides}.")
    return [
        "right_eef_x",
        "right_eef_y",
        "right_eef_z",
        "right_eef_roll",
        "right_eef_pitch",
        "right_eef_yaw",
        "right_gripper_open",
    ]


def action_names(*, use_rot6d: bool, arm_sides: tuple[str, ...]) -> list[str]:
    if use_rot6d:
        raise ValueError("This batch adapter only supports xyz+rpy+gripper 7D action.")
    if arm_sides != ("right",):
        raise ValueError(f"This batch adapter only supports right arm output, got {arm_sides}.")
    return [
        "right_delta_x",
        "right_delta_y",
        "right_delta_z",
        "right_delta_roll",
        "right_delta_pitch",
        "right_delta_yaw",
        "right_gripper_open",
    ]


def read_airbot_arm_joint_stream(mcap_path: Path, side: str) -> cora_base.JointStream:
    topic = ARM_JOINT_POSITION_TOPICS[side]
    records: list[tuple[int, tuple[str, ...], np.ndarray]] = []
    with mcap_path.open("rb") as fp:
        reader = cora_base.make_reader(fp)
        for _schema, _channel, message in reader.iter_messages(topics=[topic]):
            timestamp_ns, joint_names, values = cora_base.decode_jointstates_position_field(message.data)
            records.append((timestamp_ns, joint_names, values))
    if not records:
        raise ValueError(f"missing {side} arm joint stream: {topic}")
    return cora_base.make_joint_stream(records)


def combine_airbot_arm_and_gripper_joint_stream(
    arm: cora_base.JointStream,
    gripper: cora_base.GripperStream,
    *,
    side: str,
) -> cora_base.JointStream:
    expected_arm_names = tuple(f"j{index}" for index in range(6))
    if arm.joint_names != expected_arm_names:
        raise ValueError(
            f"unexpected {side} arm joint names: expected={expected_arm_names} actual={arm.joint_names}"
        )
    if gripper.joint_names != ("j0",):
        raise ValueError(f"unexpected {side} gripper joint names: expected=('j0',) actual={gripper.joint_names}")

    # Preserve every knot from both source streams. The base converter performs
    # the final interpolation to RGB timestamps; using only arm timestamps here
    # would smooth gripper transitions a second time.
    combined_timestamps_ns = np.union1d(arm.timestamps_ns, gripper.timestamps_ns).astype(
        np.int64,
        copy=False,
    )
    arm_at_combined_timestamps = cora_base.umi_base.linear_interpolate(
        arm.timestamps_ns,
        arm.position,
        combined_timestamps_ns,
    ).astype(np.float32, copy=False)
    gripper_at_combined_timestamps = cora_base.umi_base.linear_interpolate(
        gripper.timestamps_ns,
        gripper.position[:, None],
        combined_timestamps_ns,
    ).astype(np.float32, copy=False)
    position = np.concatenate([arm_at_combined_timestamps, gripper_at_combined_timestamps], axis=1).astype(
        np.float32,
        copy=False,
    )
    return cora_base.JointStream(
        timestamps_ns=combined_timestamps_ns,
        position=position,
        joint_names=JOINT_ABSOLUTE_NAMES[side],
    )


def read_airbot_raw_episode(
    mcap_path: Path,
    *,
    gripper_joint_index: int,
    arm_sides: tuple[str, ...],
    args: argparse.Namespace,
) -> cora_base.RawEpisode:
    if arm_sides != ("right",):
        raise ValueError(f"This batch adapter only supports right arm output, got {arm_sides}.")
    raw = _BASE_READ_RAW_EPISODE(
        mcap_path,
        gripper_joint_index=gripper_joint_index,
        arm_sides=arm_sides,
        args=args,
    )
    for side in arm_sides:
        arm = read_airbot_arm_joint_stream(mcap_path, side)
        raw.joints[side] = combine_airbot_arm_and_gripper_joint_stream(
            arm,
            raw.grippers[side],
            side=side,
        )
    return raw


def encode_selected_video_rotated_180(
    *,
    records: list[cora_base.VideoRecord],
    selected_indices: np.ndarray,
    output_path: Path,
    fps: int,
    args: argparse.Namespace,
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
    rectification_maps = rectification_maps_for_output(args, output_path)

    def write_rgb_frame(rgb: np.ndarray, repeat: int) -> None:
        nonlocal container, stream, written
        if rectification_maps is not None:
            if rgb.shape != (RECORDED_IMAGE_SIZE[1], RECORDED_IMAGE_SIZE[0], 3):
                raise ValueError(f"unexpected RGB shape for rectification: {rgb.shape}")
            map_x, map_y = rectification_maps
            rgb = cv2.remap(
                rgb,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
        rotated = np.ascontiguousarray(rgb[::-1, ::-1, :]) if bool(args.rotate_180) else np.ascontiguousarray(rgb)
        frame = av.VideoFrame.from_ndarray(rotated, format="rgb24")
        if container is None:
            container = av.open(str(tmp_path), "w", format="mp4")
            stream = container.add_stream(
                cora_base.umi_base.output_codec(args.video_codec),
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
        for source_index, frame in cora_base.umi_base.iter_decoded_video_frames(records):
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


def install_batch_overrides() -> None:
    cora_base.DEFAULT_ROBOT_TYPE = DEFAULT_ROBOT_TYPE
    cora_base.DEFAULT_FPS = DEFAULT_FPS
    cora_base.VIDEO_TOPICS = dict(VIDEO_TOPICS)
    cora_base.SIDECAR_VIDEO_TOPICS = {}
    cora_base.POSE_TOPICS = dict(POSE_TOPICS)
    cora_base.LEADER_POSE_TOPICS = {"right": "/__unused__/airbot_play/arm/leader_pose"}
    cora_base.GRIPPER_POSITION_TOPICS = dict(GRIPPER_POSITION_TOPICS)
    cora_base.ANCHOR_VIDEO_KEY = "observation.images.head_left"
    cora_base.natural_sort_key = natural_sort_key
    cora_base.parse_args = parse_args
    cora_base.state_names = state_names
    cora_base.action_names = action_names
    cora_base.read_raw_episode = read_airbot_raw_episode
    cora_base.umi_base.encode_selected_video = encode_selected_video_rotated_180


def patch_episode_report(report: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    report["platform"] = "Cora new workstation / AIRBOT Play single-right-arm open-door batch"
    report["rgb_transform"] = {
        "rotated_180": bool(args.rotate_180),
        "reason": (
            "Recorded H264 streams are upside down in this batch."
            if bool(args.rotate_180)
            else "Rotation disabled by --no-rotate-180; input frames are preserved upright."
        ),
    }
    report["head_orientation_correction"] = {
        "applied": bool(args.rotate_180),
        "operation": "rotate decoded RGB by 180 degrees before MP4 encoding"
        if bool(args.rotate_180)
        else "identity",
        "applied_video_keys": list(VIDEO_TOPICS.keys()) if bool(args.rotate_180) else [],
    }
    report["image_rectification"] = image_rectification_report(args)
    report["eef_pose_source"] = dict(POSE_TOPICS)
    report["leader_pose_source"] = {}
    report["active_arm_sides"] = ["right"]
    report["state_action_policy"] = "umi_eef_absolute_state_and_eef_delta_action"
    report["metadata_records"] = sanitize_metadata_records(report.get("metadata_records"))
    joint_absolute = report.get("joint_absolute")
    if isinstance(joint_absolute, dict) and joint_absolute.get("enabled"):
        joint_absolute.update(
            {
                "source_topics": {
                    "right": {
                        "arm": ARM_JOINT_POSITION_TOPICS["right"],
                        "gripper": GRIPPER_POSITION_TOPICS["right"],
                    }
                },
                "joint_names": {"right": list(JOINT_ABSOLUTE_NAMES["right"])},
                "composition": "six raw AIRBOT arm joints followed by raw G2T parallel gripper position",
                "gripper_joint_name": "j6",
            }
        )
    return report


def patch_conversion_report(root: Path, args: argparse.Namespace) -> None:
    report_path = root / "meta/cora_cart_conversion_report.json"
    if not report_path.exists():
        return
    with report_path.open("r", encoding="utf-8") as fp:
        report = json.load(fp)

    report["schema"] = "cora_airbot_open_door_mcap_to_lerobot_v21_report_v5"
    report["created_utc"] = datetime.now(timezone.utc).isoformat()
    report["platform"] = "Cora new workstation / AIRBOT Play single-right-arm open-door batch"
    report["rgb_transform"] = {
        "rotated_180": bool(args.rotate_180),
        "applied_to_video_keys": list(VIDEO_TOPICS.keys()),
    }
    report["head_orientation_correction"] = {
        "enabled": bool(args.rotate_180),
        "rotated_episode_count": len(report.get("episodes", [])) if bool(args.rotate_180) else 0,
        "identity_episode_count": 0 if bool(args.rotate_180) else len(report.get("episodes", [])),
        "video_keys": list(VIDEO_TOPICS.keys()),
        "operation": "180-degree pixel rotation before MP4 encoding"
        if bool(args.rotate_180)
        else "identity",
    }
    report["image_rectification"] = image_rectification_report(args)
    report["eef_pose_source"] = dict(POSE_TOPICS)
    report["leader_pose_source"] = {}
    report["gripper"]["source_topic"] = GRIPPER_POSITION_TOPICS["right"]
    report["gripper"]["open_is_raw_source"] = "subagent visual check against head/wrist video; raw max is open"
    report["gripper"]["action_semantics"] = (
        "current normalized absolute opening; not a delta; aligned with legacy FastWAM ROS2 open-door data"
    )
    report["state_action"].update(
        {
            "style": "absolute EEF state, EEF forward-delta action, and absolute gripper action, single right arm",
            "field_compatibility": "corrected Cora dual-representation right-arm schema",
            "active_arm_sides": ["right"],
            "state_feature_names": state_names(use_rot6d=False, arm_sides=("right",)),
            "action_feature_names": action_names(use_rot6d=False, arm_sides=("right",)),
        }
    )
    joint_absolute = report["state_action"].get("joint_absolute")
    if isinstance(joint_absolute, dict) and joint_absolute.get("enabled", True):
        joint_absolute.update(
            {
                "source_topics": {
                    "right": {
                        "arm": ARM_JOINT_POSITION_TOPICS["right"],
                        "gripper": GRIPPER_POSITION_TOPICS["right"],
                    }
                },
                "composition": "six raw AIRBOT arm joints followed by raw G2T parallel gripper position",
                "gripper_joint_name": "j6",
            }
        )
    report["rgb_anchor"]["primary_video_topics"] = dict(VIDEO_TOPICS)
    report["rgb_anchor"]["sidecar_video_keys"] = []
    report["rgb_anchor"]["sidecar_video_topics"] = {}
    report["rgb_anchor"]["right_eye_sidecars_enabled"] = False
    report["notes"] = [
        "MCAP metadata may report 25fps, but this batch's RGB stream is treated as 30Hz and exported at --fps.",
        {
            INPUT_RGB_PROCESSING_RECTIFIED_CENTER_CROP: (
                "Stereo rectification and the 640x512 to 640x480 center crop were completed upstream; "
                "this converter does not apply calibration again."
            ),
            INPUT_RGB_PROCESSING_CONVERTER_RECTIFY_CENTER_CROP: (
                "Input RGB is raw; this converter applies the main head/right-wrist stereo calibrations with "
                "the 640x512 to 640x480 center-crop convention before the optional 180-degree rotation."
            ),
            INPUT_RGB_PROCESSING_RAW: "Input RGB is treated as raw and this converter does not apply calibration.",
        }[args.input_rgb_processing],
        (
            "RGB frames are rotated 180 degrees before MP4 encoding."
            if bool(args.rotate_180)
            else "RGB frames are kept in their decoded orientation; no 180-degree rotation is applied."
        ),
        "The default action gripper column stores the current normalized absolute opening, not a delta.",
        "The joint_absolute representation contains six raw right-arm joints followed by the raw G2T gripper; "
        "its action is the next absolute state and repeats the terminal state on the final row.",
        "Only the right arm is exported by this adapter.",
        "Hand-eye calibration is not required for this FastWAM export because EEF pose is read directly from the MCAP.",
    ]
    report["parallel_conversion"] = {
        "num_workers_requested": int(args.num_workers),
        "num_workers_effective": int(getattr(args, "_resolved_num_workers", 1)),
    }
    report["episodes"] = [patch_episode_report(item, args) for item in report.get("episodes", [])]

    cora_base.umi_base.write_json(report_path, report)
    cora_base.umi_base.write_json(root / "meta/cora_airbot_open_door_conversion_report.json", report)

    info_path = root / "meta/info.json"
    if info_path.exists():
        with info_path.open("r", encoding="utf-8") as fp:
            info = json.load(fp)
        info["robot_type"] = args.robot_type
        info["repo_id"] = args.repo_id
        cora_base.umi_base.write_json(info_path, info)


def convert_one_episode_worker(
    *,
    source_position: int,
    mcap_path: Path,
    root: Path,
    gripper_ranges: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[int, cora_base.EpisodeBuild]:
    install_batch_overrides()
    warnings.filterwarnings("ignore", message="Polyfit may be poorly conditioned")
    raw = cora_base.read_raw_episode(
        mcap_path,
        gripper_joint_index=int(args.gripper_joint_index),
        arm_sides=cora_base.selected_arm_sides(args),
        args=args,
    )
    build = cora_base.convert_episode(
        raw=raw,
        episode_index=source_position,
        global_start_index=0,
        root=root,
        gripper_ranges=gripper_ranges,
        args=args,
    )
    build.report["source_position"] = source_position
    build.report = patch_episode_report(build.report, args)
    return source_position, build


def move_episode_video_artifacts(root: Path, source_episode_index: int, target_episode_index: int) -> None:
    if source_episode_index == target_episode_index:
        return
    for video_key in VIDEO_TOPICS:
        source = cora_base.umi_base.video_path_for(root, source_episode_index, video_key, sidecar=False)
        target = cora_base.umi_base.video_path_for(root, target_episode_index, video_key, sidecar=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        if source.exists():
            source.replace(target)


def finalize_episode_build(
    *,
    root: Path,
    build: cora_base.EpisodeBuild,
    final_episode_index: int,
    global_start_index: int,
    args: argparse.Namespace,
) -> cora_base.EpisodeSummary:
    provisional_episode_index = build.episode_index
    move_episode_video_artifacts(root, provisional_episode_index, final_episode_index)
    build.episode_index = final_episode_index
    build.stats = cora_base.umi_base.build_stats(
        timestamps=build.timestamps,
        episode_index=final_episode_index,
        global_start_index=global_start_index,
        state=build.state,
        action=build.action,
        video_keys=build.video_keys,
    )
    if build.joint_state is not None and build.joint_action is not None:
        build.stats["observation.state.joint_absolute"] = cora_base.umi_base.feature_stats(
            build.joint_state,
            keepdims=False,
        )
        build.stats["action.joint_absolute"] = cora_base.umi_base.feature_stats(
            build.joint_action,
            keepdims=False,
        )
    build.report["episode_index"] = final_episode_index
    if provisional_episode_index != final_episode_index:
        build.report["provisional_episode_index"] = provisional_episode_index
    build.report = patch_episode_report(build.report, args)
    return cora_base.write_episode_artifacts(root, build, global_start_index)


def convert_all_parallel(
    *,
    mcaps: list[Path],
    output_root: Path,
    gripper_ranges: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[cora_base.EpisodeSummary], list[dict[str, Any]], int]:
    worker_count = resolve_num_workers(int(args.num_workers), len(mcaps))
    args._resolved_num_workers = worker_count
    if worker_count <= 1:
        summaries, skipped, global_start_index = cora_base.convert_all_serial(
            mcaps=mcaps,
            output_root=output_root,
            gripper_ranges=gripper_ranges,
            args=args,
        )
        for summary in summaries:
            summary.report = patch_episode_report(summary.report, args)
        return summaries, skipped, global_start_index

    print(f"[INFO] converting episodes in parallel num_workers={worker_count}", flush=True)
    results: dict[int, cora_base.EpisodeBuild] = {}
    skipped: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        future_to_source = {
            executor.submit(
                convert_one_episode_worker,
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
                result_source_position, build = future.result()
                results[result_source_position] = build
                completed += 1
                print(
                    f"[OK] worker {completed}/{len(mcaps)} "
                    f"source_position={result_source_position} source={build.source_episode_id} frames={build.length}",
                    flush=True,
                )
            except Exception as exc:
                cora_base.cleanup_episode_artifacts(output_root, source_position)
                record = {
                    "source_position": source_position,
                    "mcap_path": str(mcap_path),
                    "episode_id": cora_base.source_episode_id_for_path(mcap_path, args),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                skipped.append(record)
                print(f"[SKIP] {record['episode_id']}: {type(exc).__name__}: {exc}", flush=True)
                if not args.continue_on_error:
                    for pending in future_to_source:
                        pending.cancel()
                    raise

    summaries: list[cora_base.EpisodeSummary] = []
    global_start_index = 0
    for source_position in sorted(results):
        build = results[source_position]
        final_episode_index = len(summaries)
        summary = finalize_episode_build(
            root=output_root,
            build=build,
            final_episode_index=final_episode_index,
            global_start_index=global_start_index,
            args=args,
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
    install_batch_overrides()
    warnings.filterwarnings("ignore", message="Polyfit may be poorly conditioned")
    args = parse_args()
    prepare_input_rgb_processing(args)
    cora_base.validate_args(args)
    output_root = args.output_root.resolve()

    with tempfile.TemporaryDirectory(prefix="cora_airbot_open_door_lerobot_") as tmp:
        mcaps = cora_base.resolve_mcap_files(args, Path(tmp))
        if not mcaps:
            raise SystemExit("No .mcap files found")
        print(f"[INFO] recursively found_episodes={len(mcaps)}")
        for mcap_path in mcaps:
            source_id = cora_base.source_episode_id_for_path(mcap_path, args)
            print(f"  source={source_id} mcap={mcap_path}")

        if output_root.exists():
            shutil.rmtree(output_root)
        output_root.mkdir(parents=True, exist_ok=True)

        print("[INFO] scanning gripper global min/max")
        gripper_ranges = cora_base.scan_gripper_ranges(
            mcaps,
            gripper_joint_index=int(args.gripper_joint_index),
            arm_sides=cora_base.selected_arm_sides(args),
        )
        print(f"[INFO] gripper_ranges={gripper_ranges}")

        summaries, skipped, global_start_index = convert_all_parallel(
            mcaps=mcaps,
            output_root=output_root,
            gripper_ranges=gripper_ranges,
            args=args,
        )

    for summary in summaries:
        summary.report = patch_episode_report(summary.report, args)
    cora_base.write_metadata(
        root=output_root,
        summaries=summaries,
        skipped=skipped,
        gripper_ranges=gripper_ranges,
        args=args,
    )
    patch_conversion_report(output_root, args)
    archive_path = cora_base.umi_base.make_archive(output_root, args.archive)
    print("[DONE] Cora/AIRBOT open-door LeRobot v2.1 conversion")
    print(f"  output_root={output_root}")
    print(f"  converted_episodes={len(summaries)}")
    print(f"  skipped_episodes={len(skipped)}")
    print(f"  total_frames={global_start_index}")
    print(f"  num_workers={getattr(args, '_resolved_num_workers', 1)}")
    if archive_path is not None:
        print(f"  archive={archive_path}")


if __name__ == "__main__":
    main()
