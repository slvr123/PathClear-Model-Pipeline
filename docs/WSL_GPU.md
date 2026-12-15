# WSL GPU setup

# WSL GPU setup

## Current environment

The current WSL Python environment is `/home/nacsi/venvs/pathclear`, launched
through `run_wsl.sh`. The GPU used in the latest verified run is an NVIDIA
GeForce GTX 1050 Ti (compute capability 6.1, 4 GB VRAM). TensorFlow 2.21.0
detected it, and cuDNN 9.3 loaded during training. A head-only local-training
smoke test and a five-epoch run completed on this GPU.

## Why TensorFlow may report no GPU

The launcher sets `CUDA_VISIBLE_DEVICES` to `-1` by default to avoid silently
using an older GPU on workloads that may fail. This means TensorFlow can show
an empty GPU list even when WSL itself sees the card. A PowerShell environment
variable may not reach the WSL command as expected; set it inline in the WSL
command instead.

From the repository root in WSL:

```bash
nvidia-smi -L
CUDA_VISIBLE_DEVICES=0 ./run_wsl.sh -c \
  "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

For a training command, keep the same inline prefix:

```bash
CUDA_VISIBLE_DEVICES=0 ./run_wsl.sh scripts/train_pathclear_local.py \
  --mode smoke --local-only \
  --start-checkpoint checkpoints/pathclear_11class/cityscapes_background_gpu_20ep_20261204/best.keras \
  --output-dir /tmp/pathclear_local_gpu_smoke
```

The smoke test verifies more than device enumeration: TensorFlow must create
the GPU, load cuDNN, complete updates, and pass the script's frozen-layer and
checkpoint-integrity checks. The GTX 1050 Ti is a 4 GB card; a successful
head-only run does not guarantee every larger batch or unfrozen-backbone
workload will fit or be stable. Keep completed experiment output directories
unique; the trainers refuse to overwrite nonempty run directories.

Do not install a Linux NVIDIA display driver inside WSL. WSL GPU access uses
the Windows NVIDIA driver and the WSL GPU device interface. If `nvidia-smi`
works in WSL but TensorFlow still reports no GPU after setting the variable
inside WSL, inspect the runner environment and TensorFlow build before
reinstalling packages.
