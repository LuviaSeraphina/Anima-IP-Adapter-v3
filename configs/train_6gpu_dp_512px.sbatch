#!/bin/bash
#SBATCH --job-name=ipa_dp6
#SBATCH --partition=8A100M80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=6
#SBATCH --qos=improper-gpu
#SBATCH --time=02:30:00
#SBATCH --output=logs/train6_%j.out
#SBATCH --error=logs/train6_%j.err

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
export HOME=${HOME} TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export IPA_SINGLE_GPU=1
source venv/bin/activate
echo "JOB=$SLURM_JOB_ID NODE=$(hostname) START=$(date -Is) GPUS=$CUDA_VISIBLE_DEVICES"
torchrun --standalone --nproc_per_node=6 scripts/train_ipa.py \
  --pairs-path "${PAIRS:-data/pairs_captions.jsonl}" \
  --image-dir data/images \
  --output-dir "${OUTDIR:-out/dp2}" \
  --init-ipa "${INIT:-}" \
  --resolution 512 \
  --num-steps 7500 \
  --save-every 500 \
  --log-every 20 \
  --batch-size 8 \
  --lr 2e-4 \
  --num-workers 4
echo "EXIT=$? END=$(date -Is)"
