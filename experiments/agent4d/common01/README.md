# Agent4D 三段完整序列的可核验基准

桌面交付包 `Agent4D_Common` 对应服务器 `/root/agent4d_results/03_scene_composition/take03/common01/`。三段完整视频和源码包的 SHA-256 与桌面根目录文件一致。后续目录的修改时间不能证明结果通过验收。保留这一版用于逐帧对照，三个场景仍有待修问题。

| 场景 | 源帧范围 | MP4 编码帧 | 已有处理 | 后续验收重点 |
| --- | --- | ---: | --- | --- |
| blocks | F0–278 | 558 | 复用刚体轨迹，校正单色积木材质 | 橙块支撑红、粉块，蓝块在上。用遮挡边缘检查前后关系，全程检查 BVH 与帧间碰撞 |
| cups | F0–190 | 382 | 由可见端点拟合方块，在同一深度缓冲中渲染杯子和方块 | F0–31 平移、旋转和尺度固定。仅在真实遮挡期推断，显露后对照原画面 |
| shuffle | F0–216 | 434 | 双向 SAM2、光流对齐、可见牌面和独立夹爪网格 | 保留右侧反光纸牌，检查夹爪形状、夹持边缘空白和穿插 |

`memorymovie.py` 以 12 fps 输入并转为 24 fps。源帧 i 对应 MP4 的第 2i 和 2i+1 帧，均从零开始。[视频清单](../../../docs/latest_results_manifest.json) 的 frames 表示源帧数。比较时按源帧编号对齐。不可用短片替代全序列。

## 源码来源

服务器项目为 `/root/projects/4D-reconstruction`。结果记录的提交为 `2062ddbfc3f78a0da166f0fad98494e490ea8f5e`。核对时 HEAD 为 `bc4976d6a764d13785477f81b8b2b00a9ac98e70`，新增两份交接文档。工作树中的相机拟合精度修正、L4GM 推理配置及回归测试与 GitHub 的 `4c59965` 一致。

服务器和桌面的 `source.zip` 散列均为 `e56a94b455817cc310504e84d87e0a97d8a0ceef87c1059a63fc4c709a89fa7e`。其中 23 个源码文件与服务器散文件逐字节一致。另从同一服务器目录补录缓存导入脚本 `import_cache.py` 和打包脚本 `delivery.py`。这 25 个文件由 [SHA256SUMS](SHA256SUMS) 标识。`replay.py` 是本次新增的离线复核入口。原始数据、模型、网格、运行配置、视频和密钥留在服务器。

## 在原服务器离线复核

在包含本目录的项目副本中执行。下例假设当前目录为项目根目录，原机的数据路径和 Python 环境保持可用。每次使用全新的输出路径。

```bash
set -eu
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/usr/local/miniconda3/envs/agent4d/bin/python
D=experiments/agent4d/common01
R=/root/agent4d_results/03_scene_composition
(cd "$D" && sha256sum -c SHA256SUMS)
g++ -O3 -std=c++17 -shared -fPIC "$D/r.cpp" -o "$D/r.so"
OUT=$(mktemp -d "$R/take04/replay.XXXXXXXX")
for s in blocks cups shuffle; do
  "$PY" "$D/replay.py" "$s" "$OUT/$s"
  cmp "$R/take03/common01/$s/metrics.json" "$OUT/$s/metrics.json"
  sha256sum "$R/take03/common01/$s/movie.mp4" "$OUT/$s/movie.mp4"
done
```

离线入口复制原始输入清单、Qwen 决策日志、工具选择和洗牌双向掩码，按清单绝对路径读取 RGB、深度和网格。它调用 `workflow.py` 重渲染，无需重新请求模型。输出标记为 diagnostic。编码环境变化时需解码后逐帧检查。相同的视频只能证明回放一致，不能证明物体深度、接触或碰撞合格。

## 重新推理的边界

原始入口 `run.py --cache 输入清单 --output 新目录` 会通过 `route.py` 重新选择工具。`--rgb` 接受按编号补零的 PNG 文件夹，调用候选选择和重建流程。两种路径都可能触发收费请求。原脚本在导入时读取脚本目录上一级的 `case2.json`，新建资产还依赖项目根目录下的 `runs/server.json`、SAM2、SAM3D 和 MoGe 原机环境。请在独立副本配置这些依赖。Qwen4-Max 从服务器环境获取 `AGENT_MODEL`、`AGENT_ENDPOINT` 和 `AGENT_API_KEY`。不得将凭据写入仓库。

`import_cache.py` 依赖原机 long01、pose01 和 memory01 的中间结果。`delivery.py` 在脚本所在目录打包并写文件。请勿在 take03 中执行这些写入操作。新实验统一写入 take04，保留原始输入、决策、指标和完整视频。失败结果标记为 rejected，未验收结果标记为 diagnostic。维持原碰撞验收标准，暂跳过饮料倾倒。
