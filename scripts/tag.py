"""Danbooru-tag captioning with a WD tagger (ONNX), for prompts that match the
danbooru-style text distribution the Anima base model was trained on.

usage: python tag.py --dir data/images --out data/tags.jsonl [--limit N]
"""
import argparse, csv, json, os, time
import numpy as np
from PIL import Image
from pathlib import Path
import onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(os.environ.get("IPA_ROOT", str(Path(__file__).resolve().parent.parent)))
MODEL = os.environ.get("IPA_TAGGER_MODEL", str(ROOT / "tagger/model.onnx"))
TAGS = os.environ.get("IPA_TAGGER_TAGS", str(ROOT / "tagger/selected_tags.csv"))
SIZE = 448


def preprocess(path):
    im = Image.open(path)
    im.draft("RGB", (SIZE * 2, SIZE * 2))   # JPEG DCT downscale: ~4x faster decode
    im = im.convert("RGBA")
    canvas = Image.new("RGBA", (max(im.size),) * 2, (255, 255, 255, 255))
    canvas.paste(im, ((canvas.width - im.width) // 2, (canvas.height - im.height) // 2))
    im = canvas.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    return np.asarray(im, dtype=np.float32)[:, :, ::-1]  # BGR, 0-255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/images")
    ap.add_argument("--out", default="data/tags.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--thresh", type=float, default=0.35)
    ap.add_argument("--max-tags", type=int, default=32)
    a = ap.parse_args()

    names, cats = [], []
    with open(TAGS) as f:
        for row in csv.DictReader(f):
            names.append(row["name"]); cats.append(int(row["category"]))
    print(f"[tags] {len(names)} labels", flush=True)

    sess = ort.InferenceSession(MODEL, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    print("[ort]", sess.get_providers(), flush=True)

    files = sorted(__import__("pathlib").Path(a.dir).glob("*.jpg"))
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                try: done.add(json.loads(line)["id"])
                except Exception: pass
    todo = [p for p in files if p.stem not in done]
    if a.limit: todo = todo[:a.limit]
    print(f"[tagger] total={len(files)} done={len(done)} todo={len(todo)}", flush=True)

    fo = open(a.out, "a"); n = 0; t0 = time.time()
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        try:
            with ThreadPoolExecutor(max_workers=16) as ex:
                xs = np.stack(list(ex.map(preprocess, chunk)))
        except Exception as e:
            print("skip chunk", e); continue
        probs = sess.run(None, {inp: xs})[0]
        for p, pr in zip(chunk, probs):
            idx = np.argsort(-pr)[: a.max_tags * 2]
            chosen = [names[j] for j in idx if pr[j] >= a.thresh and cats[j] in (0, 4)]
            # characters first, then general, dedup, cap
            chars = [t for t in chosen if cats[names.index(t)] == 4]
            gral = [t for t in chosen if cats[names.index(t)] == 0]
            tags = (chars + gral)[: a.max_tags]
            fo.write(json.dumps({"id": p.stem, "tags": ", ".join(tags)}) + "\n")
        n += len(chunk); fo.flush()
        if n % 640 < a.batch:
            r = n / (time.time() - t0)
            print(f"[tagger] {n}/{len(todo)} {r:.1f} img/s eta={(len(todo)-n)/max(r,1e-9)/60:.1f} min", flush=True)
    print(f"[tagger] DONE {n} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
