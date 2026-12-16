#!/usr/bin/env bash
# Run from a Linux checkout. No automatic apt, driver, inference or API calls.
set -eo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
D=${AGENT4D_DATA:-$HOME/agent4d_data}
P=${AGENT4D_PROJECTS:-$(dirname "$root")}
[[ "$D" = /* && "$P" = /* ]] || { echo "Use absolute paths" >&2; exit 2; }
export AGENT4D_DATA="$D" AGENT4D_PROJECTS="$P"
export HF_HOME="$D/cache/huggingface" TORCH_HOME="$D/cache/torch" PIP_CACHE_DIR="$D/cache/pip"
export MAX_JOBS=${MAX_JOBS:-4} TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9}
export PIP_TIMEOUT=90 PIP_RETRIES=5 PIP_DISABLE_PIP_VERSION_CHECK=1
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.version GIT_CONFIG_VALUE_0=HTTP/1.1 GIT_TERMINAL_PROMPT=0
unset AGENT_API_KEY DASHSCOPE_API_KEY HF_TOKEN
blender="$D/blender/blender-4.5.18-linux-x64/blender"
sam="$P/sam-3d-objects"
l4="$P/L4GM-official"

checkout() {
    local path=$1 repo=$2 sha=$3
    if [[ ! -e "$path" ]]; then
        git clone --no-checkout --depth 1 "https://github.com/$repo.git" "$path"
        git -C "$path" fetch --depth 1 origin "$sha"
        git -C "$path" checkout --detach "$sha"
    fi
    [[ $(git -C "$path" rev-parse HEAD) == "$sha" ]] || {
        echo "Review existing revision in $path, expected $sha" >&2
        return 1
    }
}

case ${1:-help} in
    repos)
        mkdir -p "$P" "$TORCH_HOME/hub"
        checkout "$sam" facebookresearch/sam-3d-objects f91db411c50efee93d8db7aeb323885650f6f722
        checkout "$P/sam2" facebookresearch/sam2 2b90b9f5ceec907a1c18123530e92e794ad901a4
        checkout "$l4" nv-tlabs/L4GM-official b857d670bda83a569e2bad774afe56483d7a8674
        checkout "$TORCH_HOME/hub/facebookresearch_dinov2_main" facebookresearch/dinov2 7764ea0f912e53c92e82eb78a2a1631e92725fc8
        exit 0;;
    blender)
        python3 deploy/assets.py --group blender
        if [[ ! -x "$blender" ]]; then
            tar -C "$D/blender" -xf "$D/blender/blender-4.5.18-linux-x64.tar.xz"
        fi
        "$blender" -b --factory-startup --python-exit-code 1 --python-expr 'import bpy,mathutils; from mathutils.bvhtree import BVHTree; print(bpy.app.version)'
        exit 0;;
    config|check|agent4d|sim3|l4gm|sam2|sam3d-objects) ;;
    *) echo "Usage: bash deploy/server.sh repos|agent4d|sim3|sam2|l4gm|sam3d-objects|blender|config|check"; exit 2;;
esac

base=$(conda info --base)
source "$base/etc/profile.d/conda.sh"
if [[ $1 == config ]]; then
    "$base/bin/python" - "$P" "$D" "$base/bin/conda" "$blender" <<'PY'
import json, sys
from pathlib import Path
p, d, conda, blender = map(Path, sys.argv[1:])
cfg = json.loads(Path("agent/config.json").read_text())
cfg.update(sam_repo=str(p/"sam-3d-objects"), l4_repo=str(p/"L4GM-official"),
           weights=str(d/"checkpoints/l4gm/recon.safetensors"),
           pipeline=str(d/"checkpoints/sam3d/checkpoints/pipeline.yaml"))
for k, cmd in cfg["commands"].items():
    cmd[0] = str(blender if k == "blender" else conda)
out = Path("runs/server.json")
out.parent.mkdir(exist_ok=True)
if out.exists():
    if json.loads(out.read_text()) != cfg:
        sys.exit("Existing runs/server.json differs. Review it before replacing.")
else:
    with out.open("x") as f:
        json.dump(cfg, f, indent=2)
print(out)
PY
    exit 0
fi

if [[ $1 == check ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    "$base/bin/python" deploy/assets.py
    conda run -n agent4d python -m agent check --config runs/server.json --frames agent/shuffle13.json --start 13
    conda run -n sim3 python -c 'import torch, open3d, nvdiffrast.torch; assert torch.cuda.is_available()'
    conda run -n sam2 python -c 'import torch; from sam2 import _C; assert torch.cuda.is_available()'
    (cd "$l4" && conda run -n l4gm python -c 'import torch, gsplat; from kiui.cam import orbit_camera; from core.models import LGM; assert torch.cuda.is_available()')
    (cd "$sam" && PYTHONPATH=notebook conda run -n sam3d-objects python -c 'import torch, pytorch3d._C, flash_attn_2_cuda, kaolin._C, gsplat.csrc, spconv, moge; from inference import Inference, make_scene, ready_gaussian_for_video_rendering, render_video; assert torch.cuda.is_available()')
    "$blender" -b --factory-startup --python-exit-code 1 --python-expr 'import bpy; from mathutils.bvhtree import BVHTree'
    exit 0
fi

name=$1
mkdir -p "$D/logs" "$PIP_CACHE_DIR"
exec 9>"$D/logs/agent4d-install.lock"
flock 9
if ! conda run -n "$name" python -V >/dev/null 2>&1; then
    case $name in
        agent4d) conda create -y -n "$name" --override-channels -c conda-forge python=3.11 pip;;
        sam3d-objects) conda env create -f "$sam/environments/default.yml";;
        *)
            py=3.11; cuda=12.4
            if [[ $name == l4gm ]]; then py=3.10; cuda=12.1; fi
            conda create -y -n "$name" --override-channels -c conda-forge "python=$py" pip "cuda-nvcc=$cuda" "cuda-cudart-dev=$cuda" "cuda-version=$cuda" ninja;;
    esac
fi
conda activate "$name"
if [[ $name == agent4d ]]; then
    python -m pip install -r requirements-agent.txt openai huggingface_hub requests pandas matplotlib tqdm imageio imageio-ffmpeg safetensors plyfile
    python -m pip check
    exit 0
fi
export CUDA_HOME="$CONDA_PREFIX"
cu=124
if [[ $name == sam3d-objects || $name == l4gm ]]; then cu=121; fi
nvcc -V | grep -F "release 12.${cu:2:1},"
python -m pip install 'setuptools<81' wheel ninja
extra=()
if [[ $name == sam3d-objects ]]; then extra=(torchaudio==2.5.1+cu121); fi
python -m pip install --index-url "https://download.pytorch.org/whl/cu$cu" "torch==2.5.1+cu$cu" "torchvision==0.20.1+cu$cu" "${extra[@]}"
for dir in "$CONDA_PREFIX"/lib/python3.*/site-packages/nvidia/*/include; do
    if [[ -d $dir ]]; then export CPATH="$dir${CPATH:+:$CPATH}"; fi
done
case $name in
    sim3)
        python -m pip install -r requirements-sim3.txt
        python -m pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae;;
    sam2)
        cd "$P/sam2"
        export SAM2_BUILD_ALLOW_ERRORS=0
        python -m pip install --no-build-isolation -e .
        python -c 'import torch; from sam2 import _C';;
    l4gm)
        cd "$l4"
        python -m pip install -r requirements.txt 'numpy<2' 'opencv-python<4.12' kiui==0.2.14 transformers==4.41.2 rich einops flatten-dict 'ray[default]' xformers==0.0.28.post3 torch==2.5.1+cu121 torchvision==0.20.1+cu121
        python -m pip install --no-build-isolation git+https://github.com/nerfstudio-project/gsplat.git@4d3a3b69db4de0326f983ccf7b7b255271a17b01;;
    sam3d-objects)
        cd "$sam"
        export PIP_CONFIG_FILE=/dev/null PIP_CONSTRAINT="$root/deploy/sam3d.constraints.txt"
        unset PIP_EXTRA_INDEX_URL
        python -m pip install editables hatchling hatch-requirements-txt 'numpy<2' ipykernel==6.29.5
        python -m pip install -e '.[dev]'
        export FORCE_CUDA=1
        python -m pip install --no-build-isolation -r requirements.p3d.txt
        python -m pip install --no-build-isolation -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html -r requirements.inference.txt
        ./patching/hydra
        echo 'b5799ea99626593e7650cd6ab7e15639e32d495d1a16f71d627811f86a2a6fba  hydra/core/utils.py' | (cd "$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')" && sha256sum -c -);;
esac
python -m pip check
