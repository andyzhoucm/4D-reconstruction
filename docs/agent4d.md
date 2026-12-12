# Agent4D 实验与服务器运行手册

先做 **select 选帧 → rank 排序 → run 重建**。前两项可以独立汇报，均无需 V6 通过。默认 rule 模式无需 API，只有显式指定 `--policy vlm` 才调用多模态模型。每次 --out 必须是新目录，失败的记录也会保留。

## 1. 最小检查

Linux 服务器在仓库根目录执行。控制器建议用独立 Python 3.11 环境，不要覆盖已有 SAM3D、L4GM 或 V6 环境。

```bash
cd /root/projects/4D-reconstruction
git status --short
git pull --ff-only origin main
conda create -n agent4d python=3.11 -y
conda activate agent4d
python -m pip install -r requirements-agent.txt
python -m unittest discover -s tests -p 'test_agent.py' -v
python -m agent demo --out runs/demo01
python -m agent.report runs/demo01
```

demo 内置 9 帧合成图片，模拟第一次配准失败和第 4 帧漂移。规则策略应覆盖 0–8 帧，包含 REPLACE、ROLLBACK、RECONSTRUCT 和 CONTINUE。demo 的 PNG、碰撞、IoU 都是测试数据，不能当成重建实验结果。可以加 --policy vlm 测实际 API 的图像和 JSON 往返，此时仍然使用模拟重建工具。

## 2. 配置模型和外部工程

```bash
mkdir -p runs
cp agent/config.json runs/server.json
C=runs/server.json
```

按服务器实际位置编辑 $C。所有相对路径都从仓库根目录解析。模型各自使用独立进程，commands 是参数数组。若使用 conda，请保持示例的 conda run 形式，SAM3D notebook 依赖 CONDA_PREFIX。blender 可以填绝对路径。超时按单次进程计算，默认 1800 秒。检查对应目录下 sam.log、sim3.log、blender.log、l4gm.log。

| 用途 | 需要准备 | 配置 |
|---|---|---|
| select | 已跟踪的实例 mask 和 RGB 帧 | objects、radius、top_k |
| rank | [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) 源码、按上游 INSTALL.md 安装的 GPU 环境及授权权重 | sam_repo、pipeline 指向实际 pipeline.yaml、commands.sam |
| 关键帧重组 | [V6 安装说明](../README.md)、Blender、相机内参、固定对象和接触配置 | commands.sim3、commands.blender、template |
| 传播 | [L4GM-official](https://github.com/nv-tlabs/L4GM-official) 的 core 模块、上游环境与 recon.safetensors | l4_repo、weights、commands.l4gm |

仓库不附带模型权重、完整视频或跟踪器。SAM3D 适配对应 notebook/inference.py 的 Inference、make_scene、render_video，要求同时返回 mesh 和 gs。L4GM 适配对应 core.options.config_defaults['big']、LGM.forward_gaussians 和模型自带的 gs.render。使用原始生成帧，不调用插帧模型。若服务器使用 HAT 私有分支，请先检查返回字段及坐标系。两个适配文件分别在 agent/sam_worker.py 和 agent/l4_worker.py。GPU 联调和实际质量仍需在服务器验证。

### 多模态接口

使用支持多图的 Chat Completions 兼容接口。环境变量仅在控制器进程中使用。不要把密钥写入 Git、运行配置或日志。vlm 会向所配置的服务发送图片、局部裁剪、候选视图和指标，确认数据可发送后再开启。也可用本地服务。

```bash
export AGENT_MODEL='填实际可用的视觉模型名'
export AGENT_ENDPOINT='https://api.openai.com/v1/chat/completions'
read -rs -p 'API key: ' AGENT_API_KEY
export AGENT_API_KEY
# 仅在兼容服务不支持 response_format 时使用
# export AGENT_JSON_MODE=0
python -m agent demo --policy vlm --out runs/demo_vlm01
```

模型输出限定为 ranking 或 action 和简短证据。控制器校验当前合法 ID，再调用本地工具。禁止模型直接执行命令。额度限制包括重试，非法回复会停止并保留日志。仅剩一个动作时自动执行，不消耗 API。这里使用 JSON 动作协议，没有依赖某个厂商的原生 function calling。

## 3. 先用仓库第 13 帧测试真实候选

这一步不要求完整视频。单帧无法验证跨帧检索。保持 seeds 至少两个，例如 [0,1]。先生成一次，再用同一批候选做两种排序。

```bash
C=runs/server.json
F=agent/shuffle13.json
python -m agent rank --config "$C" --frames "$F" --start 13 --policy rule --out runs/fit13
python -m agent rank --config "$C" --frames "$F" --start 13 --policy vlm --reuse runs/fit13 --out runs/vlm13
python -m agent.report runs/fit13 runs/vlm13 > runs/ranking.csv
```

检查 selection.json，每个对象按综合分降序排列。sam_*/raw*.ply 为原始局部 Gaussian，raw*.jpg 为四视图，candidate*.npz 包含配准后的 v、f、g。--reuse 读取已有结果及绝对路径，不要移动文件或修改输入。仅 rank 支持复用，run 会重新生成。若不同 seed 结果完全相同，记录实际多样性，不要把重复结果当独立候选。

## 4. 准备视频并测试选帧

每个物体一个子目录，如 tracks/gripper/000000.png、tracks/held_cards/000000.png、tracks/base_cards/000000.png。帧编号从 **0** 开始，与视频解码顺序一致。PNG 和 RGB 同尺寸，黑底白色可见前景，跨帧保持同一物体 ID。不要把单帧 mask 复制到整段视频。缺失可见区域的帧不能作为该物体的重建锚点。当前处理固定物体集合，完全不可见或新增物体时应拆段并调整配置。

```bash
python -m agent prepare --video /data/shuffle.mp4 --masks /data/tracks --out runs/input01
F=runs/input01/frames.json
C=runs/server.json
python -m agent select --config "$C" --frames "$F" --start 13 --policy rule --out runs/area01
python -m agent select --config "$C" --frames "$F" --start 13 --policy vlm --out runs/ref01
python -m agent rank --config "$C" --frames "$F" --start 13 --policy vlm --out runs/rank01
```

也可直接准备 [frames.json 格式](../agent/shuffle13.json)。编号可从任意整数开始，运行区间要连续。--start 是目标帧，--end 限制传播终点，参考帧检索可访问输入列表中目标前后 radius 帧，属于离线算法。若视频实际从 1 开始编号，先核对第 13 帧与原始图片，避免偏一帧。

select 的 selection.json 形如 {"gripper":[13,10,16]}，第一项永远是目标基准，之后才是检索结果。允许拒绝所有参考帧。规则版按可见面积选，VLM 先稀疏检索最多八张，再在排名靠前的时间邻域复查。输入为全图和局部 masked crop。模型需判断身份、关节状态、遮挡和清晰度。全图和局部图只提供观察证据，不能保证跨帧几何完全一致。

## 5. 关键帧重组和 L4GM

template 可复制 experiments/shuffle_keyframe13/sim3_gpu.json 后修改。objects、fixed_objects、contacts 应当与视频对应。替换 image.size、水平 fov_deg 或 focal。用新生成的 v/f 覆盖模板网格引用和目标 mask，不读取模板的旧 NPZ。禁止沿用旧拓扑的 faces_a。初始接触对和锚定物体由配置提供，不自动推断。首次建议只跑一帧再跑短片段。

```bash
C=runs/server.json
F=runs/input01/frames.json
python -m agent check --config "$C" --frames "$F" --anchor-only
python -m agent run --config "$C" --frames "$F" --start 13 --anchor-only --policy vlm --out runs/anchor01
python -m agent check --config "$C" --frames "$F"
python -m agent run --config "$C" --frames "$F" --start 13 --end 28 --policy vlm --out runs/seq01
python -m agent.report runs/anchor01 runs/seq01 > runs/summary.csv
```

check 只检查路径和图像尺寸。正式运行默认有硬预算。max_candidates 计单个 SAM 输出，budget.sam 计模型批次，每物体每次一个批次。radius=24、top_k=2、两个 seed 时每个物体最多生成六个候选。max_align_attempts、budget.align、budget.l4gm、max_api_calls 分别限制单锚点尝试、总配准、总传播和 API 请求。调试可先设 top_k=1、seeds=[0]。默认按次启动 GPU 进程，未做常驻模型或 GPU 性能优化。

### 执行和失败处理

1. 用目标帧首个 SAM 结果作对象配准参考。将 SAM 相机点按左上前到右下前转换，基于对应点拟合 Sim(3)，统一变换 Gaussian 和 Mesh。其他候选用初始相机姿态加截尾 ICP 粗配准。侧视角差异大、遮挡、对称性和形变可能导致局部最优。
2. 几何预评分为投影顶点膨胀后的可见 mask 近似 IoU（80%）和到目标参考网格的双向距离分（20%）。候选综合分为几何分与 VLM 归一化名次的加权平均，semantic_weight 默认 0.5。预评分可能偏向目标基准，不是真实三维精度。
3. 调用 V6，再用 Blender 独立验收。拒绝时允许更换某一对象候选、降低学习率并增加碰撞权重重试、扩大检索范围换种子。无合格候选则退出失败，绝不降低阈值。开放网格仍可能全部被拒绝。检查 align_*/optimization_report.json 和初始投影。若 V6 无法通过，select 和 rank 仍可单独进行。
4. 将接受的 Sim(3) 同步到 Gaussian 的均值、尺度和四元数。相机坐标结果在 camera_gaussians.npy。标准化为 L4GM 的正面轨道相机坐标，中心深度取中值，焦距按正方形填充近似匹配。不同重建锚点之间没有全局度量配准保证，应检查 anchor_views.jpg、边界帧和尺度跳变。保留 DC 颜色，未传播高阶 SH。
5. 每段以最近可信场景渲染 0/90/180/270 度视图，正面以逐帧视频前景替换，余下三视图作为条件。16 帧窗口包含上一锚点，最多前进 15 帧，短片段重复末帧填充后裁回。输出是场景级 Gaussian 序列，没有逐物体追踪保证。该实现不等同于 HAT-4D 的完整记忆训练和人类反馈系统。
6. 用场景 alpha 与跟踪 mask 并集逐帧比较，低于 min_iou 时禁止 CONTINUE。VLM 观察首个新帧、最差帧和末帧对比图。ROLLBACK 丢弃未提交段并缩短重试，RECONSTRUCT 从最后确认位置的下一帧重新调用 SAM3D。若通过才写入 timeline.json。传播阶段没有逐帧 BVH 验收，不能由轮廓分推断无穿模。片段失败时仅保留已提交前缀。

### 输出和对照实验

- run.json、history.jsonl、summary.json 记录配置、候选 ID、模型决策证据、工具反馈、耗时及预算。timeline.json 仅指向已提交资产，不能把磁盘上所有尝试都计入最终序列。真实资产为 N×14 的 .npy，列依次是 xyz、opacity、scale xyz、四元数 wxyz、RGB。demo 为测试 PNG。
- --ablate target 禁止跨帧参考，area 只按面积选帧，fit 只按几何预评分排序，rule 仅将传播决策替换为规则。每次只选一种。--policy rule 对三个环节都使用确定性规则。
- 在同一份带人工标签的任务上运行 `python -m agent.report runs/fit13 runs/vlm13 --labels labels.json`。标签示例 `{"select":{"gripper":[10,16]},"rank":{"gripper":["sam_001_1"]}}` 仅表示格式，请人工盲评后填写。不同实验共用标签前必须确认对象、目标帧及候选 ID 对应同一批资产。选帧 Top-1 使用首个非基准参考，无参考时用目标帧。无人工标注时分数留空。committed_l4_iou 只统计已接受的 L4GM 帧，同时报告覆盖帧数和失败率，避免选择偏差。

## 给服务器 Codex 的任务

> 先读 docs/agent4d.md。检查当前 Git 状态和现有 SAM3D、L4GM、Blender、V6、视频与跟踪 mask 的真实路径，保留现有环境和实验。复制配置到 runs/server.json。先跑 Agent 单测和离线 demo，再用 agent/shuffle13.json 跑 rank 规则基线。如果已有可用且获准使用的多模态端点，复用候选跑 VLM 排序。不要打印密钥。用真实跟踪 mask 跑 select 对照，检查实例 ID 和帧号。先单帧配准验收，再尝试短段传播。按真实上游版本修复接口差异并记录修改，禁止放松验收、伪造指标或将 demo 当正式结果。报告各阶段成功与失败、耗时、调用次数、实际候选图路径、配准前后 IoU、BVH 计数及首个失败堆栈。若某一步受阻，继续能独立完成的其他实验。不要提交权重、视频、API 密钥和大文件。
