"""Build pairs jsonl for train_ipa_kohya.py from a flat image dir.

Dataset fact: the released Wenaka/anima-ip-adapter-dataset shards contain ONLY
flat .jpg files (no captions, no ref/tgt pairing metadata). We therefore build
self-pairs (ref == tgt) with an empty prompt, which is stage-1 style
self-reconstruction, and record that in the manifest.
"""
import argparse, json, pathlib, sys

p = argparse.ArgumentParser()
p.add_argument("--image-dir", default="data/images")
p.add_argument("--out", default="data/pairs.jsonl")
p.add_argument("--limit", type=int, default=0)
p.add_argument("--prompt", default="")
p.add_argument("--captions", default=None)
a = p.parse_args()

d = pathlib.Path(a.image_dir)
imgs = sorted(d.glob("*.jpg"))
txts = list(d.glob("*.txt")) + list(d.glob("*.jsonl"))
if a.limit:
    imgs = imgs[:a.limit]
caps = {}
if a.captions:
    with open(a.captions) as f:
        for line in f:
            try:
                d = json.loads(line); caps[d["id"]] = d.get("caption") or d.get("tags") or ""
            except Exception:
                pass
with open(a.out, "w") as f:
    n = 0
    for p_ in imgs:
        cap = caps.get(p_.stem, a.prompt)
        if a.captions and p_.stem not in caps:
            continue
        f.write(json.dumps({"tgt_id": p_.stem, "ref_id": p_.stem, "prompt": cap}) + "\n"); n += 1
print(f"written {n}")
print(f"images={len(imgs)} caption_files={len(txts)} -> {a.out}")
