# Agent4D · take04 最新结果

[接手提示词](HANDOFF.md) · [13 组结果和文件哈希](manifest.json) · [只读校验](verify.py) · [完整序列回放](replay.py)

服务器主工程为 `/root/projects/4D-reconstruction`。整理时 HEAD 为 `bc4976d6a764d13785477f81b8b2b00a9ac98e70`，工作树有本地修改。实验脚本也存在于结果目录。以服务器实际文件为准，勿重置工作树。此处收录关键源码快照及校验工具，运行依赖服务器的输入、模型、环境和编译好的渲染库。

## 结果索引

相对路径从 `/root/agent4d_results/03_scene_composition/take04` 开始。每行对应一个场景的最新版本，共 2,203 个源帧。全部为 **diagnostic**，尚无全套碰撞验收结论。各目录查看 `movie.mp4` 和 `compare.mp4`。短窗口保留原始帧号，extra 的 metrics 按窗口内序号记录。

|场景|目录|源帧范围|帧数|
|---|---|---|---:|
|切香蕉|novel01/long02/0080|0–312|313|
|文具盒|novel01/long02/0078|0–463|464|
|气泵|novel01/long02/0103|0–422|423|
|积木|blocks|0–278|279|
|杯子|cups06|0–190|191|
|洗牌|shuffle03|0–216|217|
|书本|extra/0053|157–204|48|
|毛巾与饮料|extra/cloth|0–27|28|
|切橡皮泥|extra/0086|52–99|48|
|苹果|extra/0090|79–126|48|
|铁盒|extra/holdout|213–260|48|
|风扇|novel01/fan0074|138–185|48|
|玩具入盒|novel01/alt0083|27–74|48|

积木、杯子、洗牌与只读的 `../take03/common01` 同帧比较。积木检查 1,674 对，最小间隔约 0.025，BVH 命中和扫掠冲突均为 0。杯子斜视高度差、洗牌斜视背景残留、毛巾场景饮料倾斜仍待复核。新场景无历史成片时使用同帧重跑的基线。long02 的 baseline 按 24 fps 双帧编码，对照每两帧取一帧，按 12 fps 输出。香蕉基线按旧流程去掉了新增的刀具遮罩通道，详见 compare.py。

## 三组完整序列

|场景|秒数|平均遮罩 IoU|斜视质心二阶差分 P95|峰值帧|
|---|---:|---:|---:|---:|
|香蕉|26.08|0.885|1.96|54|
|文具盒|38.67|0.753|0.75|9|
|气泵|35.25|0.814|5.19|399|

checklong.py 从两个斜视画面提取前景质心，统计二阶差分模长，单位为像素/帧²。真实加速、形状变化及遮挡也会提高该值，不能单独判断抖动或碰撞。香蕉在 F54 和 F208 直接切换模型，文具盒使用固定铰链和手工估计的角度关键帧，气泵使用参数化压缩和喷嘴旋转。三组均有场景特定假设。

## 在原服务器校验和回放

```bash
source /root/agent4d_data/scripts/env.sh
cd /root/agent4d_results/03_scene_composition/take04
PY=/usr/local/miniconda3/envs/agent4d/bin/python
"$PY" LATEST/verify.py .
# 任选 0080、0078、0103。每次写入独立 replay_long_* 子目录
"$PY" LATEST/replay.py 0080
```

verify.py 检查哈希、输入路径、帧号与指标数量。replay.py 复用已有跟踪、Qwen 记录、stable01/v2 模型和同帧基线，调用 novel01/long02 下的 long.py 和 checklong.py。三组均已在独立目录回放，主片、对照、metrics 和 report 与记录逐字节一致。此流程不重新请求 Qwen。在线决策配置由服务器环境和 policy.py 管理，避免输出密钥。

其他脚本为实验来源记录，部分导入时直接执行并写入相对路径。请勿直接在原结果目录运行。build_index.py 用于整理时生成索引，旧清单仍记录已归档版本。保留 shuffle02 的牌面遮罩、novel01 的输入、基线及 stable01/v2 几何依赖。服务器 LATEST/ARCHIVE.txt 指向归档位置，moved.json 记录原相对路径。恢复时先检查目标路径冲突。
