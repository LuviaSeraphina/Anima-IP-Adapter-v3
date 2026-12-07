#!/bin/bash
# Create the training environment. Tested on Python 3.12 + CUDA 12.4 wheels.
set -eu
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# 1) Python env (virtualenv works where `python -m venv` lacks ensurepip)
[ -d venv ] || python3 -m virtualenv --python=python3 venv || python3 -m venv venv
source venv/bin/activate
python -m pip install -q --upgrade pip setuptools wheel

# 2) torch from the CUDA 12.4 index
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 3) everything else
pip install -r requirements.txt

# 4) kohya sd-scripts (provides library/anima_utils.py & friends)
#    clone it next to this repo:
#      git clone https://github.com/kohya-ss/sd-scripts ../sd-scripts
#    then either add it to PYTHONPATH or `pip install -e ../sd-scripts`
echo "done. now: export IPA_SDSCRIPTS=\$PWD/../sd-scripts"
