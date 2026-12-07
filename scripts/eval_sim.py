"""Automated identity evaluation: SigLIP cosine(ref, generated) with vs without IPA.

    python eval_sim.py --refs 4281543,4286287 \
        --ipa-dir out/eval/ipa --noipa-dir out/eval/noipa --out out/eval/eval.json

Higher `delta` means the IP-Adapter actually pushed the generation toward the
reference identity. There is no threshold that proves quality -- it only tells you
whether the conditioning has an effect at all.
"""
import argparse, json, os
from pathlib import Path
import torch, torch.nn.functional as F
from PIL import Image

ROOT = Path(os.environ.get("IPA_ROOT", str(Path(__file__).resolve().parent.parent)))
SIGLIP = os.environ.get("IPA_SIGLIP", str(ROOT / "siglip2"))

ap = argparse.ArgumentParser()
ap.add_argument("--refs", required=True)
ap.add_argument("--ipa-dir", default="out/eval/ipa")
ap.add_argument("--noipa-dir", default="out/eval/noipa")
ap.add_argument("--out", default="out/eval/eval.json")
a = ap.parse_args()

from transformers import SiglipVisionModel, AutoImageProcessor
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = SiglipVisionModel.from_pretrained(SIGLIP, local_files_only=True, torch_dtype=torch.float16).to(dev).eval()
proc = AutoImageProcessor.from_pretrained(SIGLIP, local_files_only=True)

@torch.no_grad()
def emb(path):
    im = Image.open(path).convert("RGB")
    ins = proc(images=[im], return_tensors="pt")
    e = model(**{k: v.to(dev) for k, v in ins.items()}).pooler_output.float()
    return F.normalize(e, dim=-1)[0].cpu()

rows = []
refs = [r if r.endswith(".jpg") else str(ROOT / "data/images" / f"{r}.jpg") for r in a.refs.split(",")]
for r in refs:
    rid = Path(r).stem
    er = emb(r)
    for d, tag in ((a.ipa_dir, "ipa"), (a.noipa_dir, "noipa")):
        for g in sorted(Path(d).glob(f"{rid}__p*.png")):
            rows.append({"ref": rid, "prompt_idx": g.stem.split("__p")[1], "cond": tag,
                         "cos": float(er @ emb(g))})

def agg(cond):
    v = [x["cos"] for x in rows if x["cond"] == cond]
    return sum(v) / len(v) if v else float("nan")

summary = {"ipa": agg("ipa"), "noipa": agg("noipa"), "rows": rows}
summary["delta"] = summary["ipa"] - summary["noipa"]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(summary, indent=2))
print(f"{'ref':12s} {'p':3s} {'ipa':>8s} {'noipa':>8s}")
for x in rows:
    print(f"{x['ref']:12s} {x['prompt_idx']:3s} {x['cos']:8.4f}")
print(f"\nmean ipa={summary['ipa']:.4f}  mean noipa={summary['noipa']:.4f}  delta={summary['delta']:+.4f}")
print("wrote", a.out)
