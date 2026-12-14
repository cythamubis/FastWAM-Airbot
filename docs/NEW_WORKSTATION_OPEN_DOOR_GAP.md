# 新工站 AIRBOT 开门数据状态与 Gap

最后更新：2026-07-29

## 1. 当前结论

新工站 AIRBOT Play 开门数据已经完成协议适配、图像校正、LeRobot v2.1 转换和结构验收。正式根目录当前只有 8 个无额外参数后缀的数据包；训练直接使用这些无后缀目录。

> 最初三批曾有 `trim` 时间轴版本，之后曾临时以 `_ts30hz` 后缀重导出固定 30Hz
> `resample` 版本。现在 `_ts30hz` 目录已经删除，当前无后缀目录就是正式 `resample`
> 输出；其数据和视频已逐文件 SHA256 确认与当时的 `_ts30hz` 版本一致。旧 `trim`
> 数据只保留在正式根目录外的隐藏备份中，不得用于训练，详见第 8 节。

- 0707 批次有 381 个 episode，MCAP RGB 未校正；转换器使用同设备 main stereo 标定完成离线 rectification。
- 0715 批次有 796 个 episode，MCAP RGB 已由采集端完成 stereo rectification；转换器不重复应用标定。
- 0720 增量批次覆盖 07-18（376）、07-19（784）和 07-20（146）；07-14/15 已包含在 0715 的 796 条中，不重复打包。
- 8 包输出都固定旋转 180 度，输出两路 `640x480 H.264 @ 30fps`。
- 0720 最初有 1,306 个源 episode：1 个不完整 MCAP 未进入后续 staging，另 1 个在 `resample` 后只有 7 帧、低于 `--min-frames 8`；正式输出为 1,304 条。
- 新增 0721、0724、0725、0727、0728 五个 KS3 日期包，分别为 77、231、1,439、1,304、819 条，转换 skipped 均为 0。
- 默认仅导出右臂，同时提供两套 7 维训练表示：EEF `observation.state/action` 和绝对关节 `observation.state.joint_absolute/action.joint_absolute`。
- EEF pose 使用分段线性插值，避免重复或近重复时间戳导致高阶拟合伪跳变；关节表示保留 6 个 AIRBOT 原始关节角和 G2T 原始夹爪位置。
- 8 包统一使用 30Hz `resample`、150ms 视频质量门槛，并启用动作前后空白各保留 1 秒的裁切；6,351 条均检测到动作，实际累计裁切 0 帧。
- 转换报告仅保留 `config_toml` 的 SHA256 和 omitted 占位符，明确的 token/secret/password/credential/API key/access key 字段写为 `<redacted>`。
- episode 使用 seed 42 确定性打乱后按 `90/10` 划分，验证集命名为 `eval`。
- 8 包合计 6,351 个 episode、1,333,335 帧和 12,702 个 MP4；新五批合计 3,870 条、772,175 帧。新五批均带逐 episode 的 KS3 溯源 manifest。
- 对最初三批的跨批视觉审计确认属于同一工站、同一门和锁具，可以混合训练，但 wrist 图像域和任务阶段分布不是完全一致；新五批已完成全量结构与时间轴机器验收。

正式数据位于：

```text
/DATA/disk1/shared/opendoor_coraairbot/opendoor_coraairbot_20260707_381
/DATA/disk1/shared/opendoor_coraairbot/opendoor_coraairbot_20260715_796
/DATA/disk1/shared/opendoor_coraairbot/opendoor_coraairbot_20260720_1304
/DATA/disk1/shared/opendoor_coraairbot/opendoor_coraairbot_20260721_77
/DATA/disk1/shared/opendoor_coraairbot/opendoor_coraairbot_20260724_231
/DATA/disk1/shared/opendoor_coraairbot/opendoor_coraairbot_20260725_1439
/DATA/disk1/shared/opendoor_coraairbot/opendoor_coraairbot_20260727_1304
/DATA/disk1/shared/opendoor_coraairbot/opendoor_coraairbot_20260728_819
```

## 2. 输入数据

| 批次 | 源目录 | MCAP 修改日期 | episode | RGB 状态 |
|---|---|---|---:|---|
| 0707 | `/DATA/disk1/home/zoyo/data/7_extracted` | 2026-07-07 | 381 | 原始畸变 RGB，已中心裁成 640x480 |
| 0715 | `/DATA/disk1/home/zoyo/without_distortion` | 2026-07-15 | 796 | 上游 stereo rectification 后中心裁成 640x480 |
| 0720 | `/DATA/ks3/discover/open-door-station/2026-07-{18,19,20}` | 2026-07-18/19/20 | 1306 初始源 / 1305 staging / 1304 输出 | 上游 stereo rectification；1 个不完整 MCAP 未进入 staging，另 1 个短 episode skipped |
| 0721 | `/DATA/ks3/discover/open-door-station/2026-07-21` | 2026-07-21 | 77 | 上游 stereo rectification，全部转换成功 |
| 0724 | `/DATA/ks3/discover/open-door-station/2026-07-24` | 2026-07-24 | 231 | 上游 stereo rectification，全部转换成功 |
| 0725 | `/DATA/ks3/discover/open-door-station/2026-07-25` | 2026-07-25 | 1439 | 上游 stereo rectification，全部转换成功 |
| 0727 | `/DATA/ks3/discover/open-door-station/2026-07-27` | 2026-07-27 | 1304 | 上游 stereo rectification，全部转换成功 |
| 0728 | `/DATA/ks3/discover/open-door-station/2026-07-28` | 2026-07-28 | 819 | 上游 stereo rectification，全部转换成功 |

这些 MCAP 都使用 Foxglove flatbuffer，topic/schema 集合一致。主要输入 topic：

```text
/camera/coracam_head/left_h264/video
/camera/coracam_left_wrist/left_h264/video
/observation/airbot_play/arm/end_effector_pose
/observation/airbot_play/arm/joint_position
/observation/airbot_play/arm/joint_velocity
/observation/airbot_play/arm/joint_effort
/observation/airbot_play/g2t/parallel_position
/observation/policy_cmd/joint/joint_position
/observation/policy_cmd/g2t/parallel_position
/action/airbot_play/arm/joint_position
/action/airbot_play/g2t/parallel_position
```

Schema 只有：

```text
foxglove.CompressedVideo
foxglove.PoseInFrame
foxglove.JointStates
```

MCAP metadata 的 camera profile 仍可能写 25fps，但 RGB message timestamp 实测约 30Hz；转换统一按消息时间戳并输出 30fps。

## 3. 图像校正

标定包：

```text
/DATA/disk1/home/zoyo/calibration.zip
SHA256 = 3dbfa436005952605f7c16c4667338ba264db6e56b7a6f89cca5c04a065da49b
```

正式使用的标定成员：

| 输出视频 key | 标定成员 |
|---|---|
| `observation.images.head_left` | `calibration/head/stereo.yaml` |
| `observation.images.right_wrist_left` | `calibration/right_wrist/stereo.yaml` |

每套 YAML 都包含左右目 K、8 维 `rational_polynomial` D、R/R1/R2、P/P1/P2、Q 和约 55mm 双目 baseline。标定分辨率是 `640x512`。

工站确认正式视频使用中心裁切：

```text
640x512 -> crop [0,16,640,496] -> 640x480
```

0707 输入已经是裁切后的 raw `640x480`。转换器使用左目 `K/D/R1/P1`，并对输入 K 和输出 P1 的 `cy` 都减 16，再调用 OpenCV `initUndistortRectifyMap` 和 `remap`。随后旋转 180 度并编码 MP4。

0715 输入已经在上游完成相同口径的 rectification 和中心裁切。转换器只旋转 180 度，不做二次校正。

0707 的 `head_left` 校正结果顶部约 8 行存在一条全批一致的窄弧形暗边，来源是旋转后的 rectification remap 越出原图边界并由 `BORDER_CONSTANT` 填黑，不代表校正未执行。当前正式输出保持 `640x480`，没有只对 0707 追加裁切，以免不同批次输入视场采用不同几何口径。

`calibration/head/runtime/stereo.yaml` 与当前 main head 标定不一致，且 runtime GDC 状态对应旧签名；正式离线转换没有使用 runtime YAML/GDC。

脚本通过 `--input-rgb-processing` 显式区分三种情况：

| 参数值 | 行为 |
|---|---|
| `raw` | 不应用标定，只旋转 180 度 |
| `stereo-rectified-center-crop` | 输入已在上游校正，记录标定来源但不重复校正 |
| `raw-stereo-rectify-center-crop` | 转换器读取外部标定并校正，再旋转 180 度 |

## 4. State/Action 口径

默认固定只导出右臂，并同时写 EEF 和绝对关节两套表示。

EEF 表示：

```text
observation.state = EEF absolute xyz + roll/pitch/yaw + gripper_open
action_pose[t] = observation.state_pose[t + 1] - observation.state_pose[t]
action_gripper[t] = observation.state_gripper[t]
action_pose[-1] = 0
```

EEF 字段名：

```text
state  = right_eef_x, right_eef_y, right_eef_z, right_eef_roll, right_eef_pitch, right_eef_yaw, right_gripper_open
action = right_delta_x, right_delta_y, right_delta_z, right_delta_roll, right_delta_pitch, right_delta_yaw, right_gripper_open
```

- EEF pose 来自 `/observation/airbot_play/arm/end_effector_pose`。
- `xyz` 和 unwrap 后 Euler 使用分段线性插值到 head RGB anchor。
- 重复时间戳先合并；不用局部三次拟合，避免重复/近重复时间戳产生秩亏或过冲。
- gripper 来自 `/observation/airbot_play/g2t/parallel_position` 的 `j0`。
- gripper 按全批次 min/max 归一化为 `0=closed, 1=open`，当前确认 `--gripper-open-is max`。
- action 第 7 维保存当前帧归一化后的绝对夹爪开度，不做差分；该语义与旧 ROS2 开门数据一致。末帧 EEF delta 为 0，但夹爪 action 仍保留绝对值。
- `/action/airbot_play/*` 和 `/observation/policy_cmd/*` 仅作为 side information，不作为训练 action 来源。

绝对关节表示默认由 `--include-joint-absolute` 启用：

```text
observation.state.joint_absolute = [j0, j1, j2, j3, j4, j5, j6]
action.joint_absolute[t] = observation.state.joint_absolute[t + 1]
action.joint_absolute[-1] = observation.state.joint_absolute[-1]
```

- `j0..j5` 来自 `/observation/airbot_play/arm/joint_position`，保存 AIRBOT 右臂 6 个原始关节角。
- `j6` 来自 `/observation/airbot_play/g2t/parallel_position` 的 `j0`，保存原始 G2T 夹爪位置，不使用 EEF 表示中的 min/max 归一化值。
- 两路原始流先保留各自全部时间结点并合并，再统一线性插值到 RGB anchor，避免对夹爪变化做二次平滑。
- joint action 是下一帧的绝对 joint state，不是 delta；最后一帧重复终态。
- 只有明确不需要关节表示时才传 `--no-include-joint-absolute`。

episode 顺序和 split 默认规则：

- 源 episode ID 取 `episode.mcap` 的父目录名，并要求全批唯一。
- `--split-seed 42` 先确定性打乱源 episode。
- `--train-ratio 0.9` 后按连续输出索引写 `train/eval`；验证 split 默认名为 `eval`。

## 5. 转换命令

0707 原始畸变批次：

```bash
uv run python scripts/convert_cora_airbot_open_door_mcap_to_lerobot_v21.py \
  --mcaps-root /DATA/disk1/home/zoyo/data/7_extracted \
  --output-root /DATA/disk1/shared/opendoor_coraairbot/opendoor_coraairbot_20260707_381 \
  --repo-id zoyo/opendoor_coraairbot_20260707_381 \
  --input-rgb-processing raw-stereo-rectify-center-crop \
  --calibration-archive /DATA/disk1/home/zoyo/calibration.zip \
  --fps 30 \
  --video-shortfall-policy resample \
  --max-video-fill-gap-ms 150 \
  --trim-action-idle \
  --action-idle-keep-seconds 1 \
  --action-motion-threshold 1e-4 \
  --num-workers 0 \
  --overwrite
```

0715 上游已校正批次：

```bash
uv run python scripts/convert_cora_airbot_open_door_mcap_to_lerobot_v21.py \
  --mcaps-root /DATA/disk1/home/zoyo/without_distortion \
  --output-root /DATA/disk1/shared/opendoor_coraairbot/opendoor_coraairbot_20260715_796 \
  --repo-id zoyo/opendoor_coraairbot_20260715_796 \
  --input-rgb-processing stereo-rectified-center-crop \
  --calibration-archive /DATA/disk1/home/zoyo/calibration.zip \
  --fps 30 \
  --video-shortfall-policy resample \
  --max-video-fill-gap-ms 150 \
  --trim-action-idle \
  --action-idle-keep-seconds 1 \
  --action-motion-threshold 1e-4 \
  --num-workers 0 \
  --overwrite
```

0720 增量批次（07-14/15 不重复纳入）：

```bash
mkdir -p /DATA/disk1/home/zoyo/opendoor_coraairbot_staging_20260720
rsync -a --exclude '2edb684846ea4f69682b38ca0e860559/' \
  /DATA/ks3/discover/open-door-station/2026-07-18 \
  /DATA/ks3/discover/open-door-station/2026-07-19 \
  /DATA/ks3/discover/open-door-station/2026-07-20 \
  /DATA/disk1/home/zoyo/opendoor_coraairbot_staging_20260720/

uv run python scripts/convert_cora_airbot_open_door_mcap_to_lerobot_v21.py \
  --mcaps-root /DATA/disk1/home/zoyo/opendoor_coraairbot_staging_20260720 \
  --output-root /DATA/disk1/shared/opendoor_coraairbot/opendoor_coraairbot_20260720_1304 \
  --repo-id zoyo/opendoor_coraairbot_20260720_1304 \
  --input-rgb-processing stereo-rectified-center-crop \
  --calibration-archive /DATA/disk1/home/zoyo/calibration.zip \
  --gripper-open-is max \
  --fps 30 \
  --video-shortfall-policy resample \
  --max-video-fill-gap-ms 150 \
  --trim-action-idle \
  --action-idle-keep-seconds 1 \
  --action-motion-threshold 1e-4 \
  --num-workers 0 \
  --archive none \
  --overwrite
```

转换完成后清理本机 staging。0720 最初共 1,306 个源 MCAP；07-19 的 `2edb684846ea4f69682b38ca0e860559` 约 572KB、缺少两路视频，未进入后续 1,305 条 staging。`1e2906e93dae725fe11ccdadde98538a` 在 `resample` 后只有 7 帧、低于 `--min-frames 8`，因此正式输出 1,304 条，报告 skipped 1 条。

新五批按日期分别从以下 KS3 根目录选择性复制到本地临时 staging，再用与 0715 相同的命令参数转换：

```text
/DATA/ks3/discover/open-door-station/2026-07-21
/DATA/ks3/discover/open-door-station/2026-07-24
/DATA/ks3/discover/open-door-station/2026-07-25
/DATA/ks3/discover/open-door-station/2026-07-27
/DATA/ks3/discover/open-door-station/2026-07-28
```

每个日期独立写入一个输出目录，并在转换后将 KS3 选择清单写为 `meta/ks3_source_manifest.json`。正式参数固定为 `--fps 30 --video-shortfall-policy resample --max-video-fill-gap-ms 150 --trim-action-idle --action-idle-keep-seconds 1 --action-motion-threshold 1e-4 --split-seed 42 --eval-split-name eval`。

**不要显式传 `--video-shortfall-policy trim`**：那会让 Parquet 写抖动的采集时刻，与固定 `1/fps` 的 MP4 时间基不自洽。第 8 节记录了历史问题和修复结果。

## 6. 正式输出与验收

正式根目录当前只保留以下 8 个无后缀 `resample` 输出：

| 输出 | episode | 总帧数 | MP4 | split | 大小 | skipped |
|---|---:|---:|---:|---|---:|---:|
| `opendoor_coraairbot_20260707_381` | 381 | 94506 | 762 | `train 0:343`, `eval 343:381` | 约 1.6GB | 0 |
| `opendoor_coraairbot_20260715_796` | 796 | 188573 | 1592 | `train 0:716`, `eval 716:796` | 约 3.6GB | 0 |
| `opendoor_coraairbot_20260720_1304` | 1304 | 278081 | 2608 | `train 0:1174`, `eval 1174:1304` | 约 5.3GB | 1 |
| `opendoor_coraairbot_20260721_77` | 77 | 15330 | 154 | `train 0:69`, `eval 69:77` | 约 299MB | 0 |
| `opendoor_coraairbot_20260724_231` | 231 | 46067 | 462 | `train 0:208`, `eval 208:231` | 约 893MB | 0 |
| `opendoor_coraairbot_20260725_1439` | 1439 | 287151 | 2878 | `train 0:1295`, `eval 1295:1439` | 约 5.5GB | 0 |
| `opendoor_coraairbot_20260727_1304` | 1304 | 260261 | 2608 | `train 0:1174`, `eval 1174:1304` | 约 5.3GB | 0 |
| `opendoor_coraairbot_20260728_819` | 819 | 163366 | 1638 | `train 0:737`, `eval 737:819` | 约 3.4GB | 0 |

合计 6,351 个 episode、1,333,335 帧、12,702 个 MP4。输出目录的 episode 数后缀均按最终成功数命名，不按源 MCAP 数命名。

验收项：

- 每个 episode 有一个 Parquet 和两路 MP4。
- 所有 MP4 可打开，规格为 `640x480 H.264 @ 30fps`，两路帧数均与 Parquet 总行数一致。
- EEF 和 joint 两套 state/action 全为有限值，frame index 连续；每个 episode 最后一行 EEF delta 为 0，EEF 夹爪 action 等于同帧 state 的归一化绝对夹爪开度，joint action 最后一行重复 joint state 终态。
- 8 包的 Parquet 时间戳均为 `frame_index / 30`；浮点存储误差不超过约 0.45µs，新五批全量实测最大约 0.223µs。
- 新五批共 3,870 个 Parquet、7,740 个 MP4，已全量验收帧数、视频规格、30Hz 时间轴和 state/action，转换 skipped 0。
- 三个临时 `_ts30hz` 目录删除前，对 7,443 个 Parquet/MP4 逐一计算 SHA256，与当前三个无后缀正式包完全一致。
- 8 包都启用了动作空白裁切；报告显示全部 6,351 条均检测到动作，`trimmed_episode_count = 0`、累计前缀/后缀裁切均为 0 帧。
- joint `j6` 与 EEF 归一化夹爪语义对齐校验的最大误差为 `1.19e-7`。
- 0707 转换后最大相邻 EEF 平移约 0.0423m，没有 episode 超过 0.1m。
- 0715 只有 2 个 episode 的相邻 EEF 平移超过 0.1m；已确认与原始高速运动一致，不是插值伪影。
- 报告 schema 为 `cora_airbot_open_door_mcap_to_lerobot_v21_report_v5`，逐集记录双表示语义、右臂来源 topic、校正模式、标定哈希、RGB 对齐、源 MCAP 路径和动作裁切边界。
- 新五批的 `meta/ks3_source_manifest.json` 将每个输出 episode 映射到 KS3 原始 MCAP 路径、源大小和 ETag，均可逐条溯源。
- 报告里的 recorder `config_toml` 只保留 SHA256 和 omitted 占位符；敏感 key 的值统一为 `<redacted>`，不会随数据包导出凭据。

## 7. 跨批场景一致性

对最初三批的独立均匀抽样检查确认：它们是同一个开门工站、同一套门和锁具；0707 抽查 96 帧，0715 抽查 72 帧，0720 按日期分层抽检，方向均正常且没有明显残余畸变。

- head 固定地标一致：木纹门、绿色侧板、金属门框、二维码和工作台位置一致。
- wrist 固定结构一致：黑色锁板孔位、螺钉、银色把手、绿色软帘和门框一致。
- 最初三批的两路抽检帧均可解码，没有黑帧、错误方向或异工站样本；0720 的 head/wrist RGB 均已按脚本旋转为正向。

最初三批不是完全同分布：

- 0715 head 更锐，符合上游校正和离线校正链路存在轻微差异。
- 0715 wrist 饱和度、清晰度和绿色区域比例更高。
- 0707 中间帧更常处于夹爪贴近把手或大面积遮挡阶段；0715 更多显示完整门板和绿色背景。
- 0720 与 0715 同属上游已校正输入；正式训练仍应保留日期/批次标签，避免把采集批次差异隐藏在同一 split 中。
- 0707 episode 时长长尾更明显。

新五批当前完成的是全量机器验收：Parquet、双路视频、帧数、固定时间轴和 state/action 均通过；本节不把该机器验收表述为额外的人工场景视觉结论。

所有日期可以按同一 schema 混合训练，但应保留日期/批次标签，验证集按批次分层，并重点观察 wrist 的跨批泛化。

## 8. Parquet/MP4 时间轴对齐修复

2026-07-27 排查同事反馈的"训练时间轴没完全对齐"，定位为最初三批的导出参数问题。随后完成固定 30Hz `resample` 重导出；2026-07-29 又以相同数据内容写回当前无后缀正式目录，并删除临时 `_ts30hz` 目录。

### 8.1 症状与根因

三份最初交付的输出都显式传了 `--video-shortfall-policy trim`。该策略下：

- Parquet 的 `timestamp` 列写的是真机采集时刻，三批全量实测相邻 `dt` 在 `0.03018`–`0.03646s` 之间抖动
  （`convert_cora_mcap_to_lerobot_v21.py` 中 `trim`/`skip` 分支写
  `(target_timestamps_ns - target_timestamps_ns[0]) / 1e9`）。
- MP4 一侧无条件按 `stream.time_base = Fraction(1, fps)` 编码，即第 `k` 帧恒为 `k/30`。

两条时间轴因此不自洽。LeRobot dataloader 用 Parquet 时间戳去 MP4 取帧，偏差超过
`video_tolerance_s` 即抛 `AssertionError`；当前 `opendoor_coraairbot` 训练 YAML 显式设为 `1e-3`，
而 `BaseLerobotDataset` 构造函数的代码默认值是 `1e-4`。`BaseLerobotDataset.__getitem__`
捕获该异常后随机换 index 重试。后果不是训练中断，而是**受影响 episode 的样本被反复跳过、
训练分布产生偏差**，同时日志膨胀、重复 decode 白烧 CPU。同事的一次 60k 步训练里
该 `AssertionError` 出现 546491 次、日志涨到 931MB。

小推车的 `quality150ms` 07-19--23 重打包批次以及 07-24--27 `reviewed_706` 包都使用
`resample`，Parquet 写 `frame_index / fps`，报告中体现为
`parquet_timestamp_policy: uniform_frame_index_over_fps`，因此不受此问题影响。不要把这个结论外推到所有旧小推车目录：历史
`pushcart_opendoor_154_2026-07-19` 的报告是 `trim`，需在训练前按同一标准重导出或单独审计。

### 8.2 实测偏差分布

对每行 Parquet 时间戳计算它与标称 30Hz 网格最近刻度的距离（分位数按全部行统计，
最后一列按 episode 统计其行内峰值）：

| 输出 | 行数 | max | p99 | p50 | episode 峰值 >100µs | >1ms | >5ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0707 旧包（trim，已移出正式目录） | 95252 | 424µs | 87µs | 23µs | 24 / 381 | 0 / 381 | 0 |
| 0715 旧包（trim，已移出正式目录） | 189948 | 486µs | 78µs | 23µs | 106 / 796 | 0 / 796 | 0 |
| 0720 旧包（trim，已移出正式目录） | 280491 | **3161µs** | 1254µs | 22µs | 333 / 1305 | **231 / 1305** | 0 |
| 当前三个无后缀包（resample） | 561160 | **0.45µs** | 0.22µs | 0.06µs | 0 | **0** | 0 |

按当前开门训练配置的 1ms 门限，受影响的是 0720 批次的 231 个 episode；0707/0715 峰值落在 1ms 内。
若某次训练没有覆盖类构造函数的 100µs 默认值，则三批分别会有 24、106、333 个 episode 的峰值超过该值，不能把 1ms 写成通用默认。
当前 `resample` 包残留的 0.45µs 是 `float32` 存储精度，不是时间误差。

同事最初的方案是把 `video_tolerance_s` 放宽到 `5e-3`。该方案能消除报错，但掩盖了
Parquet 与 MP4 两条时间轴不自洽这一根因，因此当次修复选择修数据：时间轴变化只来自
`--video-shortfall-policy`，不放宽 tolerance。当前正式重打包另外启用了动作空白裁切和
metadata 脱敏；由于这 2,481 条均无需裁切，Parquet/MP4 数据内容仍与当时的 `resample` 重导出一致。

### 8.3 重导出结果

时间轴重导出命令使用 `--video-shortfall-policy resample --max-video-fill-gap-ms 150`，并保留
`--split-seed 42 --eval-split-name eval` 口径。当前正式重打包又显式增加
`--trim-action-idle --action-idle-keep-seconds 1 --action-motion-threshold 1e-4`；0720 源 MCAP 先从 KS3 复制到本机再转换。

| 输出 | episode | 总帧数 | 帧数变化 | split |
|---|---:|---:|---:|---|
| `opendoor_coraairbot_20260707_381` | 381 | 94506 | -746（-0.78%） | `train 0:343`, `eval 343:381` |
| `opendoor_coraairbot_20260715_796` | 796 | 188573 | -1375（-0.72%） | `train 0:716`, `eval 716:796` |
| `opendoor_coraairbot_20260720_1304` | 1304 | 278081 | -2410（-0.86%） | `train 0:1174`, `eval 1174:1304` |

0720 批次比原输出少 1 个 episode：`1e2906e93dae725fe11ccdadde98538a` 在原输出中也只有
9 帧（0.27 秒），属误录制；`resample` 下剩 7 帧，低于 `--min-frames 8` 被正常拒绝。

验收：当前三份无后缀输出的 MP4 帧数逐 episode 逐相机与 Parquet 行数一致；抽帧像素级比对
新旧同索引图像完全一致（均值差 `0.000`，错一帧则明显不同），未引入错帧或整体偏移；
覆盖的物理时间窗与旧 `trim` 输出相同。临时 `_ts30hz` 目录删除前，7,443 个 Parquet/MP4
与当前无后缀输出逐文件 SHA256 一致。

### 8.4 帧数为什么减少

`trim` 与 `resample` 的输出行数依据不同：

- `trim`（`select_aligned_targets` + `trim_targets_to_decodable_videos`）：**行数 = 通过筛选的
  head 相机帧数**，head 相机即时钟。它只要求每路视频的最近帧落在
  `--max-sync-offset-ms 100` 容差内。
- `resample`（`select_uniform_decodable_targets`）：**行数 = 落在"两路相机都有可解码帧"
  公共窗口内的 `1/30s` 网格刻度数**。`uniform_ticks_between` 要求刻度严格落在窗口内。

在 3 批各 40 条抽样（共 120 条）上逐 episode 断言以下恒等式，`identity_violations = 0`：

```text
n_resample - n_trim == 量化残差 - 开头窗口外的 trim 行数 - 结尾窗口外的 trim 行数
```

| 抽样统计（每批 n=40） | 0707 | 0715 | 0720 |
|---|---:|---:|---:|
| 每条平均 delta | -2.05 | -1.82 | -1.98 |
| 开头窗口外行数：合计 / 每条均值 / max | 49 / 1.23 / 3 | 39 / 0.97 / 1 | 54 / 1.35 / 4 |
| **结尾窗口外行数** | **0** | **0** | **0** |
| 量化残差 `-1` 占比 | 33/40 | 34/40 | 25/40 |
| 时间轴起点收缩 p50 / max | 242 / 332ms | 136 / 317ms | 221 / 323ms |
| 窗口内 head-wrist 配对偏差 max | 0.1ms | 0.1ms | 33.3ms |
| 窗口外 head-wrist 配对偏差 max | **66.7ms** | 0.0ms | **98.9ms** |

丢的行全部在 episode 开头，由两个成分构成：

1. **视频流比 pose/gripper 流晚开始**（p50 落后 136–242ms）。窗口起点主要由 wrist 视频卡住
   （抽样 37/40、39/40、29/40），其余由 head 视频卡住（3/40、0/40、11/40）或 `sensor`（0、1、0）。
   `trim` 靠 100ms 容差在 wrist 尚未开始录的位置照样输出行，并配一个最多差 2–3 个帧周期的
   wrist 图像（实测窗口外配对偏差 0707 达 66.7ms、0720 达 98.9ms，而窗口内仅 0.1ms）；
   `resample` 拒绝这种配对。0715 的两路相机起始几乎同步（head-wrist 起点偏差 absmax 0.0ms），
   因此它窗口外的行配对偏差也是 0.0ms，丢的纯粹是网格量化和起点收缩。
2. **网格量化**：均匀刻度须严格落在窗口内，窗口两端各最多损失 1 个刻度。

head 相机实测就是 30.000fps（min 29.999 / max 30.002），与 30Hz 网格几乎重合，因此
episode 中段不丢帧，**结尾恒为 0**。少掉的约 0.8% 全部来自 episode 开头：0707/0720 是
head/wrist 严重错配的行（配对偏差 66.7ms / 98.9ms），0715 两路相机同步良好、丢的是
网格量化和起点收缩本身。三者都不影响 episode 中段的数据。

### 8.5 wrist 路重复帧

`resample` 在源缺帧处会重复最近的可解码帧。当前最初三批无后缀正式包的实际情况：

- 0707 / 0715：`repeated_output_frames = 0`。
- 0720：wrist 路共 415 个重复帧（占 278081 行的 0.15%），涉及 102 / 1304 个 episode，
  单条最多 31 个；head 路为 0。成因是 wrist 相机中途丢包，落在
  `--max-video-fill-gap-ms 150` 允许范围内。同一批 wrist 缺帧在 `trim` 下的表现是
  直接丢弃对应行，两者是"重复最近帧"与"丢行"的取舍。

### 8.6 结论

- 训练使用正式根目录中的 8 个无后缀输出；不要引用已删除的 `_ts30hz` 路径。当前开门训练配置继续显式使用 `video_tolerance_s: 1e-3`，无需放宽。其他训练入口应显式设置自己的容差，而不要依赖类构造函数默认值。
- 不要显式传 `--video-shortfall-policy trim`；转换器默认值 `resample` 才是与 MP4
  固定时间基自洽的口径。`trim`/`skip` 仅适用于不经 LeRobot dataloader 取帧的场景。
- 历史 `trim` 包位于 `/DATA/disk1/shared/.opendoor_coraairbot_before_idletrim_20260729`，只作恢复备份；正式根目录没有旧包，也没有 tar.gz。

## 9. 剩余 Gap

当前不阻塞 LeRobot/FastWAM 训练的剩余问题：

1. 源 topic 名是 `coracam_left_wrist`，为兼容旧开门训练口径仍输出 `observation.images.right_wrist_left`；长期应统一物理相机与训练 key 命名。
2. 标定包是外部文件，MCAP 内没有 K/D 或标定版本；必须保留转换报告里的 archive 路径和 SHA256。
3. 去畸变后的有效 K/P、裁切 ROI 没有写入 MCAP；当前 RGB+EEF 训练不依赖这些参数，三维投影任务仍需单独维护。
4. 没有右目视频、深度或 hand-eye 外参；不能从这批 MCAP 恢复双目深度或相机世界位姿。
5. camera profile 的 25fps 与 RGB 实测 30Hz 不一致，采集端 metadata 仍应修正。
6. EEF pose 的 frame、单位、四元数约定和 gripper 原始单位仍应由工站配置长期固化。
7. MCAP metadata 内的 `episode_index` 跨采集会重复；输出已改用 MCAP 父目录名作为 `source_episode_id` 并校验批内唯一。新五批应优先使用 `meta/ks3_source_manifest.json` 回溯 KS3 原始 MCAP；其他批次结合报告中的完整 `source_mcap_path`。
