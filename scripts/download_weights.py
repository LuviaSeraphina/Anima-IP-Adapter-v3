"""Download Anima / Qwen3-0.6B / Qwen-Image VAE / SigLIP2 from ModelScope.

ModelScope mirrors huggingface.co and is typically 10x faster from mainland China.
usage:
  python download_weights.py --dest models --siglip siglip2
  python download_weights.py --dest models --siglip siglip2 --with-captioner vlm
"""
import argparse, json, os, subprocess

MS = "https://www.modelscope.cn"

def list_files(repo):
    api = f"{MS}/api/v1/models/{repo}/repo/files?Revision=master&Root="
    out = subprocess.check_output(["curl", "-sS", "-m", "30", api])
    return [f["Path"] for f in json.loads(out)["Data"]["Files"] if f["Type"] == "blob"]

def fetch(repo, path, dest):
    url = f"{MS}/models/{repo}/resolve/master/{path}"
    subprocess.check_call(["curl", "-sSL", "--retry", "3", "-o", dest, url])

def grab(repo, dest, only=None):
    os.makedirs(dest, exist_ok=True)
    for p in list_files(repo):
        if only and not any(p.endswith(s) for s in only):
            continue
        out = os.path.join(dest, os.path.basename(p))
        if os.path.exists(out) and os.path.getsize(out) > 0:
            print("skip", out); continue
        print("get", p, flush=True)
        fetch(repo, p, out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="models")
    ap.add_argument("--siglip", default="siglip2")
    ap.add_argument("--with-captioner", default=None, help="dir for Qwen3-VL-2B-Instruct")
    a = ap.parse_args()
    grab("circlestone-labs/Anima", a.dest,
         only=["anima-base-v1.0.safetensors", "qwen_3_06b_base.safetensors", "qwen_image_vae.safetensors"])
    grab("google/siglip2-base-patch16-512", a.siglip)
    if a.with_captioner:
        grab("Qwen/Qwen3-VL-2B-Instruct", a.with_captioner)
    print("done ->", a.dest, a.siglip)

if __name__ == "__main__":
    main()
