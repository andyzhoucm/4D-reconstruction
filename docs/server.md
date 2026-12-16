# Agent4D 服务器部署与排错

适用范围为 Linux x86_64、单张 RTX 4090、Ubuntu 22.04、GCC 11、Conda/libmamba。脚本来自一次实际部署，使用固定的上游提交和关键依赖版本。完整的新机安装尚未在第二台空机器复现。保留已有可用环境，先做检查。

## 已有服务器

在项目根目录使用 Bash。先将 conda 加入 PATH。已有机可直接加载本机私有环境脚本，禁止打开 shell 跟踪或打印密钥。通用路径如下。

```bash
export AGENT4D_PROJECTS="$HOME/projects"
export AGENT4D_DATA="$HOME/agent4d_data"
export HF_HOME="$AGENT4D_DATA/cache/huggingface"
export TORCH_HOME="$AGENT4D_DATA/cache/torch"
export PIP_CACHE_DIR="$AGENT4D_DATA/cache/pip"
bash deploy/server.sh config
bash deploy/server.sh check
```

config 从 agent/config.json 创建 runs/server.json，已有配置存在差异时停止，不覆盖。check 读取文件、导入真实 Worker 入口、检查 CUDA 和 Blender，不执行模型推理或调用 API。它会读取约 20 GB 本地文件。安装命令会改变对应环境，已有机无需重跑。避免向 Git 提交 runs、密钥、下载缓存、日志、私人地址及结果目录。

## 新机

1. 检查 nvidia-smi、df -hT、free -h、gcc 和 g++。实测驱动支持 CUDA 13.3、系统 Toolkit 13.2，Worker 使用各环境的 12.1 或 12.4。不要重装驱动。选择有足够可写空间的挂载，准备约 120 GB 并给后续候选保留空间。只读模型盘不能作为缓存。
2. 在上面 Bash 中配置路径。需要 git、curl、ca-certificates、build-essential、python3-dev、cmake、ninja-build、pkg-config、util-linux、ffmpeg、xz-utils、libgl1、libegl1、libglib2.0-0、libxrender1、libxext6、libsm6、tmux 和带 Python 3.11+ 的 Miniforge 或 Miniconda。只安装缺项。下载脚本用 Python 3.9+，下载模式需 requests。
3. 先取得 [SAM3D 访问权限](https://huggingface.co/facebook/sam-3d-objects)。只通过受保护的本机环境设置 HF_TOKEN。建议在 tmux 中工作。Conda 环境和编译按顺序执行，模型下载可同时进行。

```bash
mkdir -p "$AGENT4D_DATA/logs"
bash deploy/server.sh repos
# 在已安装 requests 的 Python 环境中执行
for group in sam3d sam2 l4gm moge dino blender; do
  nohup python -u deploy/assets.py --fetch --group "$group" \
    >"$AGENT4D_DATA/logs/assets-$group.log" 2>&1 </dev/null &
done
# 留在当前 tmux 窗口中查看任务，另开窗口安装环境
wait
python deploy/assets.py
```

只给 sam3d 的官方请求使用 HF_TOKEN，运行后可 unset。不要把带签名的重定向链接放进日志。下载按组重试，已有文件先校验，部分文件用 Range 续传。若远端不支持 Range 会重新传输该文件。一个分组同时只启动一个进程。单独重跑失败的组。遇到 401/403 先检查账号授权。镜像也可能跳转至境外 CDN，按实际字节增长而非 PID 判断速度。

手动搬运大文件时给 sam3d 组增加 --manual-generators。将 ss_generator.ckpt、slat_generator.ckpt 先放到临时目录，按 deploy/checkpoints.json 核对 SHA256，确认无同名写入进程后放入 $AGENT4D_DATA/checkpoints/sam3d/checkpoints/，再执行 python deploy/assets.py --group sam3d。文件未到齐时检查会返回非零。大文件用 SHA256，小文件用 Git blob SHA1。该版本的 ss_encoder.safetensors 在上游就是空文件，pipeline 引用的是具体配置中的解码器与生成器，不能按文件大小一概判断。

```bash
# 保留上面的路径变量，确保 conda 可用
for name in agent4d sim3 sam2 l4gm sam3d-objects; do
  bash deploy/server.sh "$name" >"$AGENT4D_DATA/logs/install-$name.log" 2>&1 || echo "检查 $name 日志"
done
# 等待 Blender 下载校验通过
bash deploy/server.sh blender
bash deploy/server.sh config
bash deploy/server.sh check
```

### 复现时重点检查

| 组件 | 已验证的处理方法 |
|---|---|
| Sim3 / SAM2 | Python 3.11、torch 2.5.1+cu124、torchvision 0.20.1+cu124。缺 cusparse.h 时把环境中 nvidia 各包的 include 加入 CPATH。SAM2 必须检查 from sam2 import _C，缺失就用对应环境在 sam2 仓库运行 SAM2_BUILD_ALLOW_ERRORS=0 python setup.py build_ext --inplace。只导入 sam2 会漏掉填孔后处理。 |
| L4GM | Python 3.10、cu121、gsplat v1.4.0。官方大环境求解长时间占锁，脚本拆为 Conda 工具链和 pip 依赖。kiui 0.3.5 的 typing.py 缺少 Union，固定 0.2.14。官方权重不保存训练用 LPIPS，推理配置关闭该损失，仍检查网络参数是否缺失。 |
| SAM3D | 官方 environments/default.yml，cu121。先装 torch，使用 deploy/sam3d.constraints.txt，Optimum 1.18.1 要求 Transformers 小于 4.40。安装 editables 后再单独构建 PyTorch3D、Flash Attention、Kaolin、gsplat。Hydra 1.3.2 按官方脚本打补丁并校验。使用 notebook/inference.py 入口，它设置 LIDRA_SKIP_INIT。 |
| 网络和编译 | 避免让所有 pip 解析查询经常断流的 NVIDIA 附加源。可显式指定可靠的 PIP_INDEX_URL。Flash Attention 可取 [v2.8.3 官方发布](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3) 的 cu12、torch2.5、cp311、Linux x86_64 wheel，按 torch._C._GLIBCXX_USE_CXX11_ABI 选 ABI，实测 FALSE。Kaolin 用 torch-2.5.1_cu121 专用索引。编译内存紧张时减小 MAX_JOBS。 |
| pip check | Kaolin 0.17.0 要求 jupyter-client<8，配 ipykernel 6.29.5。实测 bpy 4.3.0、decord 0.6.0、bitsandbytes 0.43.0 仍报告平台标签不兼容。三包在实测机器可以加载，真实 SAM3D 验证通过。脚本保留 pip check 非零状态，不能忽略其他异常。 |
| VLM 接口 | 在私有环境设置 AGENT_API_KEY、AGENT_MODEL、AGENT_ENDPOINT、AGENT_JSON_MODE。若使用 DASHSCOPE_API_KEY，请显式映射到 AGENT_API_KEY。AGENT_ENDPOINT 要包含 /chat/completions。只用本地 mock 校验协议，不会验证百炼权限。 |

### 验收顺序

先在项目根目录执行 `conda run -n sam3d-objects python -m unittest discover -s tests -v`。纯 agent4d 环境会跳过两项 Torch 测试，可以在 sim3 中另跑 test_sim3.py。离线 demo、真实候选和正式实验分别使用新输出目录。仅在获准运行时按 [实验手册](agent4d.md) 操作，使用 runs/server.json。首次验证每物体一个 seed 即可。多候选比较必须固定候选池，记录 --reuse 后 SAM 调用次数。不要覆盖 experiments/shuffle_keyframe13。

[官方 MVOIK-4D](https://huggingface.co/datasets/Lijiaxin0111/MVOIK-4D) 的实测版本是 4cae844c58c61d8ace9a761c4bb4e60f0415b583，CC BY-NC 4.0。最小复现只取 with_gt/input/0020_shuffle_1/000013.png 到 000015.png，核对三个 Mask 内的像素后再传播 ID。下载脚本不拉整套数据。
