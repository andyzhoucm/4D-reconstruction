# Agent4D 多物体 4D 重建

给定一段完整的 RGB 序列、一句场景描述和一份有序的建模清单，Agent4D 生成按时间变化的物体网格、材质、位姿、物体间碰撞报告和多视角视频。当前入口是 [run.py](experiments/agent4d/universal/pipeline/run.py)。模型权重、原始序列、密钥和输出视频存放在仓库外。

## 先看结果

服务器上经人工挑选的 24 条展示视频位于 `/root/agent4d_results/03_scene_composition/take04/success_plj8y_ox/`。其中 23 条取自 `all_local_w2WjXI`，0087 取自 `feedback_ipmyUa`。前一批复用了部分历史网格、位姿和材质。这组视频记录了人工选择的版本，不能据此计算全数据集成功率或认定物理验收全部通过。

[清单](docs/accepted.json) 记录文件名、来源、帧数和 SHA-256。已持有视频时，在仓库根目录执行以下命令即可离线核验。只需 Python 3 和 ffprobe。

```bash
APP=experiments/agent4d/universal/pipeline/run.py
TAKE=/root/agent4d_results/03_scene_composition/take04
python "$APP" verify "$TAKE/success_plj8y_ox"
```

## 设计思路

单目视频直接提供的是可见区域的像素、轮廓和运动。绝对尺度、背面纹理、遮挡后的运动和接触关系仍有歧义。系统把语义决策和数值估计分开，让每一步都能用原始观测检查。

| 阶段 | 输入和操作 | 关键产物 |
| --- | --- | --- |
| 完整性检查 | 对照外部给定的总帧数，检查从 0 开始的连续编号，保存原始帧哈希与缩放、补边信息 | `raw/<id>/full.ready`、`trial/input_hashes.json` |
| 发现候选 | RAFT 估计双向光流，MoGe 估计相对深度，SAM2 在多个关键帧提出掩码并向前、向后传播，按时序重叠合并 | `tracks.json`、`flow/`、`depth/` |
| 语义绑定 | Qwen4-Max 阅读场景、对象清单、原片和候选轨迹图，只选择预定义的工具 ID。检查数量、重复和相互覆盖，必要时扩大候选集合。未找到主体时记录失败 | `bank_routes.json`、`subject.json`、`motion.json` |
| 重建几何 | 按可见面积、内部支持和时间差选择锚帧，SAM 3D Objects 生成网格和高斯表示，利用相机对应关系对齐。Qwen 比较多个视角选择模板，降面时检查表面距离 | `assets/`、`inference.json` |
| 时序拟合 | CV 提供轮廓、光流、深度和法线约束。每个物体估计旋转、平移与尺度，尽量维持刚体尺度。小型 MLP 学习时序残差，并在留出观测上逐维比较预测误差，证据不足时退回插值和平滑 | `observed.npz`、`object*.npz`、`scene.json` |
| 组合与外观 | 利用相对深度、接触和遮挡关系组合物体。用可见性和视角给纹理供体打分，保留低置信度区域的网格先验，降低遮挡物和反光污染 | `atlas.npz`、`atlas.json` |
| 验证与复核 | Blender 对真实三角网格做逐帧及自适应子步 BVH 检查，另测投影误差、静止漂移和支撑间隙。渲染后校验视频帧数，Qwen 再对原片与重建图选择复核标签 | `blender.json`、`checks.json`、`verification.json`、`review_*.json` |

[时序拟合](experiments/agent4d/universal/volume/sequence_fit.py) 与 [MLP](experiments/agent4d/universal/volume/repair_plan.py) 共享可观测帧。MLP 隐层宽度为 32 和 24，按有效观测次序每五个留出一个。视频编号只用于定位文件。Qwen 的返回值经过校验，不执行模型生成的代码。提示词和图片共同决定缓存键，已有有效决策可复用。

## 服务器环境

在 Linux、NVIDIA CUDA 环境运行。需要 Bash、g++、flock、timeout、FFmpeg、ffprobe、Blender 和三个 Python 环境。基础部署参考 [服务器说明](docs/server.md)。以下命令假定模型和环境已经安装，安装 Python 依赖本身不会下载模型。

| 环境 | 用途 |
| --- | --- |
| `agent4d` | Python 3.10 以上、NumPy、SciPy、OpenCV、Pillow，负责主流程 |
| `sam2` | CUDA 版 PyTorch、torchvision、SAM2，负责掩码和 RAFT |
| `sam3d-objects` | SAM 3D Objects、MoGe、Open3D 和相应 CUDA 依赖，负责深度、网格生成和简化 |

```bash
export ENVS=/usr/local/miniconda3/envs
export AGENT4D_DATA=/root/agent4d_data
export AGENT4D_CONFIG=/root/projects/4D-reconstruction/runs/server.json
export BLENDER_BIN="$AGENT4D_DATA/blender/blender-4.5.18-linux-x64/blender"
export AGENT_MODEL=qwen4-max
P="$ENVS/agent4d/bin/python"
APP=experiments/agent4d/universal/pipeline/run.py
TAKE=/root/agent4d_results/03_scene_composition/take04
# 已部署服务器通过私有环境文件提供 AGENT_ENDPOINT 和 AGENT_API_KEY
source "$AGENT4D_DATA/scripts/env.sh"
```

在其他机器上自行注入兼容 Chat Completions 的 HTTPS 端点 `AGENT_ENDPOINT` 和 `AGENT_API_KEY`。不要将凭据写入清单或提交到 Git。在线决策会向配置的服务发送抽样画面。设置 `AGENT4D_OFFLINE=1` 可禁止新的 Qwen 请求，缺少缓存时相应步骤可能失败。模型权重也需提前缓存。

`AGENT4D_CONFIG` 是本地 JSON，至少包含 `sam_repo`（SAM 3D Objects 仓库绝对路径）和 `pipeline`（其模型 pipeline 配置绝对路径）。SAM2 默认读取 `$AGENT4D_DATA/checkpoints/sam2/sam2.1_hiera_large.pt`。MoGe 从 `$AGENT4D_DATA/cache/huggingface/hub/models--Ruicheng--moge-vitl/snapshots/*/model.pt` 读取，RAFT 和 DINOv2 使用 Torch 缓存。可用 `SAM3D_PYTHON` 指定独立解释器。

## 从完整序列运行

1. 准备逐帧 PNG 或 JPEG。编号从 0 连续递增，目录只放一个序列。原片为 12 fps 时可用下面的命令无抽帧解码。输出固定 12 fps，其他帧率会改变播放时长。

```bash
mkdir -p runs/input/rgb
ffmpeg -n -i input.mp4 -map 0:v:0 -fps_mode passthrough -start_number 0 runs/input/rgb/%06d.png
ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames input.mp4
```

2. 新建 `runs/input/manifest.json`。将示例中的 120 改成原片实际总帧数。相对路径以清单所在目录为基准。每个四位 ID 唯一。完整列出需要建模的主体及独立部件，省略手、操作人员、背景和普通夹具。切割任务把刀也列入清单。检查程序能检测缺帧，不能判断用户填写的总帧数是否对应未经裁剪的原片。

```json
[
  {
    "id": "0001",
    "frames": "rgb",
    "count": 120,
    "scene": "夹具抬起覆盖物，露出下方的小物体。",
    "targets": ["白色覆盖物", "被遮挡的绿色物体"]
  }
]
```

3. 校验后启动。每次自动创建新的 `run_*` 子目录，首行输出路径。脚本编译三个 C++ 渲染库，按序列隔离日志和工作文件。CPU 工作可并行，共用锁的 GPU 阶段串行。跨批次可指定同一个 `AGENT4D_GPU_LOCK` 文件。

```bash
"$P" "$APP" check runs/input/manifest.json
nohup "$P" -u "$APP" run runs/input/manifest.json --parent "$TAKE" --workers 2 >runs/batch.log 2>&1 </dev/null &
head -1 runs/batch.log
```

初次重建视频放在 `run_*/videos/`。每条视频包含原片及固定相机下的正、后、左、上、右、前斜、下、后斜视角，3×3 排列，1920×1440，无文字和指标。第一轮保留诊断视频。一个序列失败不会阻止其他序列继续，查看 `diagnostics/*_error.json` 和 `cases/<name>/logs/`。

## 对已有结果复核

已有兼容批次须保留完整的 `raw/`、`cases/`、`inputs.json`、原始 trial 路径和模型缓存。单独的 MP4 不含三维轨迹。选择需要复核的 ID，以下为命令示例。

```bash
BASE="$TAKE/all_local_w2WjXI"
nohup "$P" -u "$APP" refit "$BASE" 0087 0091 --parent "$TAKE" --workers 2 >runs/refit.log 2>&1 </dev/null &
```

[复核路由](experiments/agent4d/universal/volume/audit_route.py) 展示跨时间的原片、正视和斜视证据。Qwen 在对象重绑定、成组转移、揭盖、轴向伸缩、容器相对运动、铰接、接触和自由运动工具中选择。数值处理集中在 [reconcile.py](experiments/agent4d/universal/volume/reconcile.py) 和 [门控脚本](experiments/agent4d/universal/pipeline/gate.py)。

- 遮挡会让背景进入掩码。先核对对象身份和连通区域，再估计运动。多个相似主体可用独立的颜色选择和一对一匹配恢复身份。
- 固定相机避免跟拍抵消真实行程。判断静止与支撑时考虑抬起区间，避免在所有帧强制共面或锁定姿态。
- 若新轨迹穿入外壳，降低相对位姿修正量后复验。多主体穿插可进入双向光流恢复分支。全流程保留首轮证据和候选版本。

优先看 `refit_*/review/`，配套报告位于 `diagnostics/`。该目录只收录有对应视觉复核且未检出物体间碰撞的候选。仍须检查拓扑告警、纹理、遮挡顺序、静止漂移和接触。BVH 是离散几何检查，无法证明连续时间内完全无穿透，也不能验证摩擦、重力或支撑是否正确。透明物体、薄层翻转、形变与不可见表面仍是主要限制。

## 开发与历史

```bash
"$P" -m unittest discover -s tests
```

当前多物体代码位于 [universal](experiments/agent4d/universal/)。旧的逐场景试验、短片脚本和被替代的批处理入口已从主分支移除，历史可在 Git 提交 `65dcd34` 查阅。独立的单帧配准工具、基础 Agent 与部署脚本保留在原目录，不参与上述批处理。
