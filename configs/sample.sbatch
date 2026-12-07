#!/bin/bash
#SBATCH --job-name=ipa_sample
#SBATCH --partition=8A100M80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=rush-1o2gpu
#SBATCH --time=00:25:00
#SBATCH --output=logs/sample_%j.out
#SBATCH --error=logs/sample_%j.err

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
export HOME=${HOME} TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
source venv/bin/activate
python scripts/sample_check.py \
  --ipa "${IPA:-out/smoke/ipa_step20.safetensors}" \
  --ref "${REF:-data/images/4279862.jpg}" \
  --prompt "${PROMPT:-}" \
  --out "${OUT:-out/sample_step20.png}"
echo "EXIT=$? END=$(date -Is)"
