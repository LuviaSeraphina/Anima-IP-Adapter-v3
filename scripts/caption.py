"""Caption the IP-Adapter image pool with Qwen3-VL-2B-Instruct.

The released dataset has images only (verified: 0 .txt/.jsonl in 7 extracted
shards), so prompts for Stage-2 style training have to be produced here.
This is *our* captioning, not the author's original captions.

usage:
  python caption.py --rank 0 --world-size 2 --out data/captions.rank0.jsonl
"""
import argparse, json, os, sys, time
from pathlib import Path
import torch
from PIL import Image

ROOT = Path(os.environ.get("IPA_ROOT", str(Path(__file__).resolve().parent.parent)))
VLM = str(ROOT / "vlm")
IMG = ROOT / "data/images"

PROMPT = ("Describe this image in one detailed sentence for text-to-image training. "
          "Mention the subject, hair and eye color, clothing, pose, and background or art style.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--out", default="data/captions.rank0.jsonl")
    a = ap.parse_args()

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    dev = f"cuda:{a.rank}"
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(VLM, dtype=torch.bfloat16).to(dev).eval()
    proc = AutoProcessor.from_pretrained(VLM)
    print(f"[load] {time.time()-t0:.1f}s on {dev}", flush=True)

    files = sorted(IMG.glob("*.jpg"))
    files = files[a.rank::a.world_size]
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
    todo = [p for p in files if p.stem not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"[rank {a.rank}] total={len(files)} done={len(done)} todo={len(todo)}", flush=True)

    fout = open(a.out, "a")
    n = 0
    t1 = time.time()
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        imgs, texts = [], []
        for p in chunk:
            try:
                im = Image.open(p).convert("RGB").resize((a.size, a.size))
            except Exception:
                continue
            imgs.append(im)
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
            texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        if not imgs:
            continue
        inputs = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=a.max_new, do_sample=False)
        cut = inputs["input_ids"].shape[1]
        caps = proc.batch_decode(out[:, cut:], skip_special_tokens=True)
        for p, c in zip(chunk, caps):
            fout.write(json.dumps({"id": p.stem, "caption": " ".join(c.split())}) + "\n")
        n += len(chunk)
        fout.flush()
        if n % 80 < a.batch:
            r = n / (time.time() - t1)
            print(f"[rank {a.rank}] {n}/{len(todo)} {r:.1f} img/s eta={(len(todo)-n)/max(r,1e-9)/60:.1f}min", flush=True)
    print(f"[rank {a.rank}] DONE {n} in {(time.time()-t1)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
