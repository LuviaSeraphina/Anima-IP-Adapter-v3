#!/bin/bash
# One-shot evaluation: generate with/without IPA, then compute SigLIP identity similarity.
set -eu
cd "${SLURM_SUBMIT_DIR:-$PWD}"
CKPT="${1:?usage: run_eval.sh <ckpt> <refs> <prompts> <size>}"
REFS="${2:-4281543,4286287,4281592}"
PROMPTS="${3:-1girl, solo, long_hair, outdoors|1girl, city, night, upper_body}"
SIZE="${4:-512}"
export IPA_SDSCRIPTS="${IPA_SDSCRIPTS:-$PWD/sd-scripts}"
export IPA_ROOT="${IPA_ROOT:-$PWD}"
source venv/bin/activate
python sample_check.py --ipa "$CKPT"   --refs "$REFS" --prompts "$PROMPTS" --size "$SIZE" --outdir out/eval/ipa
python sample_check.py                --refs "$REFS" --prompts "$PROMPTS" --size "$SIZE" --outdir out/eval/noipa
python eval_sim.py --refs "$REFS" --ipa-dir out/eval/ipa --noipa-dir out/eval/noipa --out out/eval/eval.json
