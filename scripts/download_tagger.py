"""Download a WD (danbooru) tagger for tag-style captions.

Tag-style prompts match the distribution the Anima base model was trained on;
a general VLM produces prose, which is off-distribution for the frozen DiT.
usage: python scripts/download_tagger.py --repo SmilingWolf/wd-eva02-large-tagger-v3 --dest tagger
"""
import argparse, os, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="SmilingWolf/wd-swinv2-tagger-v3")
ap.add_argument("--dest", default="tagger")
a = ap.parse_args()
os.makedirs(a.dest, exist_ok=True)
for f in ["model.onnx", "selected_tags.csv", "config.json"]:
    out = os.path.join(a.dest, f)
    if os.path.exists(out) and os.path.getsize(out) > 0:
        print("skip", f); continue
    print("get", f, flush=True)
    subprocess.check_call(["curl", "-sSL", "--retry", "3", "-o", out,
                           f"https://aifasthub.com/{a.repo}/resolve/main/{f}"])
print("done ->", a.dest)
