# Agent4D 统一 RGB 序列实验

这是可复现的实验入口。当前输出是可见表面和估计厚度构成的逐帧网格。没有恢复完全不可见的物体形状，也没有完成跨帧物理仿真。请勿直接用于物理验收。

## 在服务器运行

使用项目根目录下的新输出路径。输入只放按编号排序的 RGB 图片，至少三帧。输出目录必须尚不存在。原始输入由实验目录的 rgb 文件夹保管。保留输入与结果的相对位置，tracks.json 内部会记录绝对路径。

```bash
export ENVS=/usr/local/miniconda3/envs
export AGENT4D_DATA=/root/agent4d_data
# TORCH_HOME 指向已有的 RAFT Small 权重缓存，或允许 torchvision 获取默认权重
u=experiments/agent4d/universal
bash "$u/run.sh" "$case_dir/rgb" "$case_dir/trial"
export PYTHONPATH="$case_dir/trial/runtime:$PWD"
py=$ENVS/agent4d/bin/python
"$py" "$u/test_invariants.py"
"$py" "$u/collision_screen.py" "$case_dir/trial"
# 可选。只在验证视频帧数后使用官方 memory mask
"$py" "$u/evaluate.py" "$case_dir/trial" "$case_dir/reference"
```

需要 Linux、CUDA、g++、带 drawtext 和 x264 的 FFmpeg。沿用 agent4d、sam2、sam3d-objects 三个环境。SAM 2.1 Hiera Large 权重在 AGENT4D_DATA/checkpoints/sam2 下，MoGe ViT-L 在 AGENT4D_DATA/cache/huggingface 下。随附源码不包含模型、运行环境或输入数据。common01 是原有的对照渲染依赖，入口无需调用外部问答服务。

## 实验约束

1. 先固定序列清单及推理代码版本，再接入新样本。每个版本独立记录，失败样本也必须保留。看过再修改的序列只用于开发。跨数据集验证仍需独立采集来源。
2. 输入统一缩放并补边至 640×480。计算双向 RAFT 光流、MoGe 深度，按时间分段选帧，由 SAM2 自动提案和传播。无人工种子、指定动作帧或类别路由。decisions.jsonl 保存本地选择和 Qwen 未调用记录。
3. 对照使用相同帧、SAM2 轨迹和深度，重跑 take03 common01 的 tracked 分支。因此两边可能同时漏掉目标。比较用于隔离表面处理差异。视频统一按 12 fps 输出，verification.json 记录同帧检查和全片解码计数。
4. 官方 can*/NNNNNN.png 的非零 alpha 取并集，仅在非空帧上按像素汇总正视投影覆盖率。它是局部召回率，不衡量误检、身份、遮挡后形状或斜视质量。穴洞计数只针对保留掩码内部。screen.json 检查重叠三角形深度区间，无法排除边界和帧间碰撞。
5. 自动产出状态为 diagnostic。明显漏物体、穿插或斜视失真应标 rejected。程序没有自动转为 accepted 的路径。

## Multi-anchor experiment

The feature stage now keeps two complementary groups when available and uses
temporal mask IoU for matching. The activity gate operates only in the candidate
renderer. The comparison uses all the same pre-gate observations. Motion and
depth estimates can be unreliable under full occlusion. Inspect activity.json,
mesh/*.npz and maps/*.npz together. The front and rear corner depths in mesh
are ordered by the sorted unique XY vertex indices derived in mesh_audit.py.

Run these checks after run.sh from the project root with the environment above.

    (cd "$u" && "$py" -m unittest test_constraints test_invariants)
    blender -b -t 1 --python-exit-code 1 -P "$u/mesh_audit.py" -- "$case_dir/trial" 0 1

The volume screen and BVH run on individual samples. They cannot verify
continuous-time contact, correct topology under occlusion, plausible shape
completion or object identity. The first three sequences used 42ebbe0 and a
second rendering with 281717c using the same track data. The last sequence used
only 281717c. No official masks enter prediction. The included metrics list
both versions. Do not count repeated renders as independent samples.
