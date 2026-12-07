#!/bin/bash
#SBATCH --job-name=ipa_train
#SBATCH --partition=8A100M80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --qos=rush-1o2gpu
#SBATCH --time=02:50:00
#SBATCH --output=logs/train_2gpu_pipeline_%j.out
#SBATCH --error=logs/train_2gpu_pipeline_%j.err

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
export HOME=${HOME}
export HF_HOME=$HOME/anima-ipa/.hf
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
echo "JOB=$SLURM_JOB_ID NODE=$(hostname) START=$(date -Is)"
source venv/bin/activate
python scripts/train_ipa.py \
  --pairs-path "${PAIRS:-data/pairs.jsonl}" \
  --image-dir data/images \
  --output-dir "${OUTDIR:-out/run1}" \
  --init-ipa "${INIT:-}" \
  --num-steps 100000 \
  --save-every 500 \
  --log-every 10 \
  --batch-size ${BS:-2} \
  --lr 1e-4 \
  --num-workers 8
echo "EXIT=$? END=$(date -Is)"
