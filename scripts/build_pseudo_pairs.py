"""Build *pseudo-pairs* from an unpaired image pool using SigLIP2 kNN.

The public dataset has no ref/tgt pairing metadata. This script approximates it:
two images are paired if their SigLIP2 embeddings are similar (same character)
but not near-identical (not the same drawing), and their perceptual hashes differ.

    python scripts/build_pseudo_pairs.py --image-dir data/images --tags data/tags.jsonl \
        --out data/pairs.jsonl --stats data/pair_stats.json

NOT EXECUTED in the 2026-12-08 run (time ran out). Smoke-test with --limit 1000 first.
"""
import argparse, json, os, random
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(os.environ.get("IPA_ROOT", Path(__file__).resolve().parent.parent))
SIGLIP = os.environ.get("IPA_SIGLIP", str(ROOT / "siglip2"))


def dhash(img, size=8):
    im = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return int("".join((a[:, i] < a[:, i + 1]).astype(np.uint8).astype(str).item() for i in range(size)), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


@torch.no_grad()
def embed(paths, dev, batch=64):
    from transformers import SiglipVisionModel, AutoImageProcessor
    model = SiglipVisionModel.from_pretrained(SIGLIP, local_files_only=True,
                                              torch_dtype=torch.float16).to(dev).eval()
    proc = AutoImageProcessor.from_pretrained(SIGLIP, local_files_only=True)
    out = []
    for i in range(0, len(paths), batch):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        ins = proc(images=ims, return_tensors="pt", do_resize=True)
        ins = {k: v.to(dev) for k, v in ins.items()}
        e = model(**ins).pooler_output.float()
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
        if i % (batch * 20) == 0:
            print(f"  embed {i}/{len(paths)}", flush=True)
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dir", default="data/images")
    ap.add_argument("--tags", default="data/tags.jsonl")
    ap.add_argument("--out", default="data/pairs.jsonl")
    ap.add_argument("--stats", default="data/pair_stats.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lo", type=float, default=0.75)
    ap.add_argument("--hi", type=float, default=0.95)
    ap.add_argument("--min-hash-dist", type=int, default=6)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)

    tags = {}
    with open(a.tags) as f:
        for line in f:
            d = json.loads(line); tags[d["id"]] = d.get("tags") or d.get("caption") or ""
    imgs = sorted(Path(a.image_dir).glob("*.jpg"))
    imgs = [p for p in imgs if p.stem in tags]          # only captioned images
    if a.limit:
        imgs = imgs[: a.limit]
    print(f"images with tags: {len(imgs)}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb = embed(imgs, dev)
    hashes = [dhash(Image.open(p)) for p in imgs]

    # chunked kNN
    n = len(imgs); pairs = []; cos_list = []; hd_list = []
    chunk = 2048
    for s in range(0, n, chunk):
        sim = emb[s:s + chunk] @ emb.T
        for r, i in enumerate(range(s, min(s + chunk, n))):
            row = sim[r].clone(); row[i] = -2
            k = min(a.topk, n - 1)
            vals, idx = row.topk(k)
            cands = [(j.item(), v.item()) for v, j in zip(vals, idx) if a.lo <= v.item() <= a.hi]
            if not cands:
                continue
            for j, v in cands:
                if hamming(hashes[i], hashes[j]) >= a.min_hash_dist:
                    pairs.append({"ref_id": imgs[i].stem, "tgt_id": imgs[j].stem, "prompt": tags[imgs[j].stem]})
                    cos_list.append(v); hd_list.append(hamming(hashes[i], hashes[j]))
                    break
        print(f"  knn {min(s+chunk, n)}/{n} pairs={len(pairs)}", flush=True)

    random.shuffle(pairs)
    with open(a.out, "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    cos = np.array(cos_list) if cos_list else np.array([0.0])
    stats = {
        "images": n, "pairs": len(pairs),
        "cos_mean": float(cos.mean()), "cos_p05": float(np.percentile(cos, 5)),
        "cos_p50": float(np.percentile(cos, 50)), "cos_p95": float(np.percentile(cos, 95)),
        "hash_dist_min": int(min(hd_list)) if hd_list else 0,
        "coverage": len(pairs) / max(n, 1),
    }
    Path(a.stats).write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
