# Cora/AIRBOT 开门数据：MCAP 转 LeRobot

本仓库包含 Cora/AIRBOT 开门数据的转换流程。转换代码来自
`/home/zoyo/projects/mcap_preprocess_pipeline` 的提交 `8a30647`。首次导入时，
为了兼容 FastWAM 使用的 Python 3.10，将 Python 3.11 的 `datetime.UTC`
替换为 `datetime.timezone.utc`；本地入口还增加了明确的 RGB 旋转开关。

标准入口为：

```text
scripts/convert_cora_airbot_open_door_mcap_to_lerobot_v21.py
```

如果 MCAP 解码后的 RGB 图像方向已经正常，使用不旋转入口：

```text
scripts/convert_cora_airbot_open_door_mcap_to_lerobot_v21_no_rotate.py
```

该入口复用同一个转换器，并默认强制使用 `--no-rotate-180`。标准入口仍保留
历史行为，默认将图像旋转 180 度；两个入口都可以通过
`--rotate-180/--no-rotate-180` 显式覆盖该行为。

## 递归读取 MCAP

`--mcaps-root` 会递归扫描其下任意层级的目录，并同时识别 `.mcap` 和
`.MCAP` 扩展名。例如指定 `--mcaps-root /data/open_door` 后，下面三个文件
都会被发现：

```text
/data/open_door/episode_001.mcap
/data/open_door/episode_002/episode.mcap
/data/open_door/day_01/episode_003/recording.MCAP
```

扫描结果按相对于 `--mcaps-root` 的路径进行自然排序。转换开始时会打印
找到的 MCAP 数量、每个 MCAP 的完整路径以及对应的 source episode ID。

通常使用 MCAP 的直接父目录名作为 source episode ID。例如：

```text
/data/open_door/episode_002/episode.mcap -> episode_002
```

如果不同目录分支中存在同名父目录，转换器会自动使用相对目录路径消歧：

```text
/data/open_door/day_01/episode_001/data.mcap -> day_01/episode_001
/data/open_door/day_02/episode_001/data.mcap -> day_02/episode_001
```

如果同一目录内存在多个 MCAP，则还会加入文件名以保证 ID 唯一。这样可以
避免在写入 LeRobot 元数据时因 source episode ID 重复而失败。

不旋转版本的使用示例：

```bash
python scripts/convert_cora_airbot_open_door_mcap_to_lerobot_v21_no_rotate.py \
  --mcaps-root /path/to/upright_episodes \
  --output-root /path/to/output_lerobot \
  --repo-id local/opendoor_coraairbot_upright \
  --input-rgb-processing stereo-rectified-center-crop \
  --calibration-archive /path/to/calibration.zip \
  --fps 30 \
  --video-shortfall-policy resample \
  --overwrite
```

该入口依赖同目录下的共享转换模块：

```text
scripts/convert_cora_mcap_to_lerobot_v21.py
scripts/convert_umi_mcap_to_lerobot_v21.py
```

生产数据批次历史、数据质量审计和已知缺口参见
[NEW_WORKSTATION_OPEN_DOOR_GAP.md](NEW_WORKSTATION_OPEN_DOOR_GAP.md)。

## 环境与依赖

安装 FastWAM 以及数据转换所需的可选依赖：

```bash
pip install -e '.[data-conversion]'
```

转换器输出 LeRobot v2.1 数据集。常见目录结构是每个 episode 子目录包含一个
`episode.mcap`，但递归扫描也支持文件名不同或目录层级更深的布局。

## MCAP 输入约定

开门数据适配器读取以下 Foxglove FlatBuffer topic：

```text
/camera/coracam_head/left_h264/video
/camera/coracam_left_wrist/left_h264/video
/observation/airbot_play/arm/end_effector_pose
/observation/airbot_play/arm/joint_position
/observation/airbot_play/g2t/parallel_position
```

该适配器专用于 Cora/AIRBOT 开门工作站的单右臂数据。

## LeRobot 输出约定

输出是包含 `data/`、`videos/` 和 `meta/` 的 LeRobot v2.1 目录。每个 episode
包含：

- `observation.images.head_left` 和
  `observation.images.right_wrist_left` 两路图像；
- 7 维末端状态：xyz、XYZ 欧拉角和归一化后的夹爪开度；
- 7 维末端动作：下一时刻的末端位姿增量和绝对夹爪开度；
- `observation.state.joint_absolute`：六个原始机械臂关节加一个原始夹爪值；
- `action.joint_absolute`：下一时刻的绝对关节状态，最后一帧重复终止状态。

输出时间轴固定为 30 Hz。标准入口会将两路 H264 图像旋转 180 度；不旋转
入口保持解码后的原始方向。两个入口都会生成经过敏感信息清理的详细报告：

```text
meta/cora_airbot_open_door_conversion_report.json
```

## 与 FastWAM 模型输入的关系

当前 FastWAM 训练和推理链路实际接收以下条件：

- 视觉观测：多视角 RGB 图像经过拼接、缩放和归一化后形成视频输入；
- 机器人本体状态：配置中 `shape_meta.state` 指定的状态经过变换、归一化和
  合并后作为 `proprio`；本开门配置建议使用六个关节角加夹爪值。训练代码
  当前只取 `proprio` 序列的第一个时间步作为条件，部署时则传入当前时刻状态；
- 任务文本：LeRobot 的 `task` 被包装成指令，并使用预计算文本 embedding 作为
  `context/context_mask`；
- 训练目标：动作序列和未来视频。动作是监督信号，推理时由模型生成。

当前代码**没有把结构化环境状态作为独立输入接入模型**。仓库虽然保留了
`observation.environment_state` 常量，但数据加载器没有读取该字段，模型的
`build_inputs()`、`infer_action()` 和 `infer_joint()` 也都没有对应参数。因此，
物体位姿、门角度、目标位置等环境真值不会以额外向量形式输入模型；模型只能
从 RGB 图像中隐式感知这些信息。

如果以后需要显式环境状态，可以选择把相关数值合并进
`observation.state`/`proprio`，并同步调整数据转换、`shape_meta`、归一化统计、
`proprio_dim` 和部署端状态构造；或者新增独立的环境状态编码器和模型输入通道。
仅在 LeRobot 文件中增加 `observation.environment_state` 字段并不会让当前模型
自动使用它。

## OpenPI 风格的相对关节动作

转换器在 `action.joint_absolute` 中存储绝对关节目标。若要训练 OpenPI 风格的
关节策略，需要配置 FastWAM processor，使每个未来动作的六个机械臂关节减去
当前状态，同时保持夹爪为绝对值：

```yaml
shape_meta:
  action:
    - key: joint_absolute
      raw_shape: 7
      shape: 7
  state:
    - key: joint_absolute
      raw_shape: 7
      shape: 7

processor:
  action_output_dim: 7
  proprio_output_dim: 7
  action_state_transforms:
    - _target_: fastwam.datasets.lerobot.transforms.relative_action.RelativeJointTransform
      keys: [joint_absolute]
      mask: [true, true, true, true, true, true, false]
```

该变换对每个动作步计算
`q_future[:6] - q_current[:6]`，不是相邻动作之间的差分，因此部署时不需要
`cumsum`。第七维始终保持绝对夹爪值。启用该变换后必须重新计算归一化统计。
FastWAM 的部署和评估路径会在动作反归一化后逆转配置中的 transform，将相对
关节动作恢复成控制器需要的绝对关节目标。

## 输入图像已完成畸变校正

如果录制阶段已经完成双目校正和中心裁剪，使用
`stereo-rectified-center-crop`：

```bash
python scripts/convert_cora_airbot_open_door_mcap_to_lerobot_v21.py \
  --mcaps-root /path/to/episodes \
  --output-root /path/to/output_lerobot \
  --repo-id local/opendoor_coraairbot \
  --input-rgb-processing stereo-rectified-center-crop \
  --calibration-archive /path/to/calibration.zip \
  --fps 30 \
  --video-shortfall-policy resample \
  --max-video-fill-gap-ms 150 \
  --trim-action-idle \
  --action-idle-keep-seconds 1 \
  --action-motion-threshold 1e-4 \
  --overwrite
```

该模式只声明上游已经完成校正，转换器不会再次执行畸变校正。

## 输入图像仍有畸变

如果输入还是带畸变的原始 RGB，使用
`raw-stereo-rectify-center-crop`。标定压缩包必须包含：

```text
calibration/head/stereo.yaml
calibration/right_wrist/stereo.yaml
```

使用示例：

```bash
python scripts/convert_cora_airbot_open_door_mcap_to_lerobot_v21.py \
  --mcaps-root /path/to/raw_episodes \
  --output-root /path/to/output_lerobot \
  --repo-id local/opendoor_coraairbot_raw \
  --input-rgb-processing raw-stereo-rectify-center-crop \
  --calibration-archive /path/to/calibration.zip \
  --fps 30 \
  --video-shortfall-policy resample \
  --max-video-fill-gap-ms 150 \
  --trim-action-idle \
  --action-idle-keep-seconds 1 \
  --action-motion-threshold 1e-4 \
  --overwrite
```

该模式会在转换器中执行双目畸变校正和中心裁剪，然后再按配置决定是否旋转
180 度。

## 安全与数据质量规则

- `--overwrite` 会替换整个输出目录。务必使用单独且已确认的输出路径。
- 训练数据建议保持 `--video-shortfall-policy resample`。`trim` 和 `skip`
  会保留不规则源时间戳，而 MP4 仍然是固定帧率，可能导致 Parquet 与视频
  时间轴不一致。
- RGB 处理模式必须与源数据的实际处理状态一致。重复执行畸变校正会改变训练
  图像分布。
- 2026-07-18/19/20 批次有效 episode 数为 1,304，而不是 1,305；加上另一批
  796 个 episode，当前有效总数是 2,100。
- 将数据集目录加入 FastWAM 训练配置前，检查转换报告和 `meta/info.json`。

## 上游源码快照

执行 Python 3.10 兼容性调整之前，上游脚本的 SHA256 如下：

```text
dc4bb74e1f54046c2fec445c58d548ede32b27f9396754f8bf7574fdab92e294  convert_cora_airbot_open_door_mcap_to_lerobot_v21.py
28da9989cc4a6c435d5ef6207d5c641a7f2f272c862aa193d8b5a9714be6899d  convert_cora_mcap_to_lerobot_v21.py
30418cc0c6dbe5e4ac1e9234eaec59cb1d5325277e320c92584efccbe34a2f9b  convert_umi_mcap_to_lerobot_v21.py
```
