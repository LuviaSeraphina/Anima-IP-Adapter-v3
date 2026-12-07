#!/bin/bash
#SBATCH --job-name=ipa_eval
#SBATCH --partition=8A100M80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --qos=rush-1o2gpu
#SBATCH --time=00:30:00
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
source venv/bin/activate
CKPT="${CKPT:-$(ls -v out/dp3/ipa_step*.safetensors 2>/dev/null | tail -1)}"
echo "CKPT=$CKPT"
bash run_eval.sh "$CKPT" "4281543,4286287" "1girl, solo, long_hair, outdoors|1girl, city, night, upper_body" 512
echo "EXIT=$? END=$(date -Is)"
