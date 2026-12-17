# 4D reconstruction

**[Current universal pipeline and handoff](experiments/agent4d/universal/HANDOFF.md)**

**[Agent4D take04 - 13 scenes and full-sequence diagnostics](experiments/agent4d/take04/)**

**[Agent4D Common01 三段完整序列与离线回放](experiments/agent4d/common01/)**

**[GPU 服务器部署与排错](docs/server.md)** · [CV 与多模态语言 Agent 交接](docs/handoff.md)

**[Agent4D 中文运行手册与服务器 Codex 任务](docs/agent4d.md)** · [配置](agent/config.json) · [控制器](agent/controller.py)

在仓库根目录执行 `python -m pip install -r requirements-agent.txt`，再运行 `python -m agent demo --out runs/demo01`。该命令只跑合成工具回放。真实数据从 `select`、`rank`、`run` 分阶段接入。模型权重和跟踪 mask 需另外准备。

## V6 单帧 7DoF 重组

V6 接收已在同一相机坐标系中的 HAT4D / SAM3D 网格和每个对象的可见 mask。
固定参考物体，对其余物体联合优化平移、轴角旋转和对数尺度。仓库不包含上游分割、单物体重建、HAT 原始训练目标或视频跟踪。
[旧版 V5 与实验记录](docs/hat4d_blender7dof.md) 保留供对照。两个入口使用不同的配置和输出目录。

## 环境

建议 Linux、Python 3.11、NVIDIA GPU。以下是 CUDA 12.4 的安装示例，要求驱动兼容、系统已有 git、C++ 编译器、匹配的 CUDA Toolkit（含 nvcc）。已有可用的 CUDA PyTorch 环境可跳过安装 torch。Blender 4.x 使用自带 Python，无需向其中安装 torch。

```bash
cd /root/projects/4D-reconstruction
git pull --ff-only origin main
conda create -n sim3 python=3.11 -y
conda activate sim3
python -m pip install -U pip setuptools wheel
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-sim3.txt
nvcc --version
python -m pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
python -c 'import torch, open3d, nvdiffrast.torch; print(torch.version.cuda); assert torch.cuda.is_available()'
python -m unittest discover -s tests -v
```

## 运行 frame 13

所有命令在仓库根目录执行。把 BLENDER 设为服务器上 Blender 可执行文件的实际路径。优化和验收要用同一份配置、同一批输入。每次重跑会覆盖对应输出目录的结果，请先保留需要的旧结果。

```bash
export BLENDER=blender
M=experiments/shuffle_keyframe13/sim3_gpu.json
OUT=experiments/shuffle_keyframe13/combination/gpu_v6

# 先跑 3 步，首次编译 CUDA 扩展和建距离场需要额外时间
python scripts/optimize_sim3.py --manifest "$M" --smoke &&
"$BLENDER" -b --factory-startup --python-exit-code 1 --python scripts/validate_sim3.py -- --manifest "$M" --smoke

# 完整优化 + 独立验收
python scripts/optimize_sim3.py --manifest "$M" &&
"$BLENDER" -b --factory-startup --python-exit-code 1 --python scripts/validate_sim3.py -- --manifest "$M"
```

短跑写入 gpu_v6_smoke，永远不会被记为通过。正式验收失败会保留报告和场景并返回非零退出码。单独运行以下命令可查看候选场景（沿用仓库示例的 640×480 相机，Workbench 需要可用的图形环境）。

```bash
"$BLENDER" -b "$OUT/optimized_scene.blend" --python-exit-code 1 --python scripts/render_hat4d_blender7dof.py -- --manifest "$M" --output "$OUT/preview.png"
```

## 如何判断效果

- 先看 initial_*.png 和 final_*.png，与源 mask 逐物体比较。candidate.json 包含初始/最终可见 mask IoU、每阶段损失、初始轮廓梯度范数、准备时间和优化时间。若初始投影上下颠倒、位置偏离或梯度持续为零，先核对坐标系、内参、遮挡和裁剪范围。
- optimized_meshes.npz 为相机系下的完整变换后网格。Blender 从这些顶点重建 optimized_scene.blend，并校验它们与报告中的变换一致。只有 optimization_report.json 的 accepted 为 true 才代表通过。查看 triangle_overlap_pairs、contacts、sampled_depth_over_D 和 unchecked_interiors 定位失败原因。
- 默认所有物体对必须零三角形相交。每个物体的可见 mask IoU 至少 0.60，下降不超过 0.03。指定接触的局部平均距离须落入容差，采样穿透深度不超过 0.001D。D 为首个可移动物体初始包围盒对角线。阈值与损失权重均为起始配置，尚未根据本案例实测调优。
- 最终检查用原始分辨率网格 BVH 和独立采样的多方向射线奇偶测试。采样不能保证发现所有内部穿透。开放网格用无符号距离减一个网格间距作薄壳近似，允许优化和预览，但内部无法可靠验收，故拒绝通过。请修补输入网格后重跑。闭合也不保证无自交，薄片结构需检查距离场分辨率。

## 修改配置

复制 [sim3_gpu.json](experiments/shuffle_keyframe13/sim3_gpu.json)，修改 output_dir 避免覆盖。root 相对当前工作目录。每个 NPZ 需要 N×3 顶点和 M×3 零起始三角形索引。坐标为右、下、前，针孔相机主点居中，focal 为像素焦距，也可用水平 fov_deg。mask 为同尺寸黑底白前景，包含遮挡后的可见部分。所有物体共用深度缓冲。

- gpu.stages 每行为分辨率比例、Adam 步数、每物体采样数、学习率。每阶段保留同分辨率下损失最小的候选。显存不足先降图像分辨率。gpu.resolution 为距离场每轴采样数，内存随其立方增长。网格内容和分辨率相同时复用同级 sdf_cache。
- 联合损失包括可微抗锯齿轮廓的 soft IoU、双向距离场穿透罚项、局部接触误差、相对初值的正则项。固定采样点随物体变换，查询时逆变换到目标局部坐标并按尺度还原距离。超出距离场范围时用边界值加到边界的距离近似。权重在 gpu.weights 中。HAT 提供初始姿态，未调用原始 HAT 损失。尺度与深度仍可能存在歧义。
- contacts 每项指定 a、b、target、tolerance（场景单位）、samples 和 fraction（取距离最近的比例）。示例无指尖标注，默认只取夹爪最近的 0.5% 采样点，可能选错部位。若需约束两个指尖，分别写两条接触项，各自用 faces_a 指定原始 a 网格的局部三角形编号数组。每条接触均独立验收。
- 可选 warm_start_json 指向上一帧已通过的 optimization_report.json。params 是相对各自 HAT 初值的增量，顺序为平移 xyz、轴角 xyz（弧度）、log scale，旋转中心为初始顶点均值。仅适合物体 ID 与基准姿态连续的帧。旧 V5 报告回退到 trace 最后一项。
