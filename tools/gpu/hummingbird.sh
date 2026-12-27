#!/bin/bash
# One P100 of Hummingbird: the comparison for the FPGA card (tools/gpu/README.md).
#   sbatch tools/gpu/hummingbird.sh CHECKPOINT OUT.json
#SBATCH --job-name=decode-speed
#SBATCH --partition=96x24gpu4
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
set -e
module load miniconda3
source activate "${ENVIRONMENT:-decode-speed}"
nvidia-smi --query-gpu=index,name,memory.total,clocks.max.memory,power.limit,driver_version --format=csv
python - <<'P'
import torch
print(torch.__version__, torch.cuda.get_arch_list())
assert 'sm_60' in torch.cuda.get_arch_list(), 'this PyTorch has no kernels for a P100: take a build for CUDA 12.6 or 11.8'
P
case $(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits) in 1[2]*) PEAK=549;; *) PEAK=732;; esac
python tools/gpu/decode_speed.py "$1" --out "$2" --peak $PEAK
