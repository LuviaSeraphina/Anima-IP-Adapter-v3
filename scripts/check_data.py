"""Automated data QA for the training pipeline. No human inspection needed.

    python scripts/check_data.py --images data/images --tags data/tags.jsonl \
        --pairs data/pairs.jsonl --stats data/pair_stats.json

Exit code 0 = all gates pass, 1 = at least one gate failed.
Every gate is a number you can re-derive; nothing here depends on taste.

NOT EXECUTED in the 2026-12-08 run. Use it on the next round before spending GPU hours.
"""
import argparse, json, sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--tags", default="data/tags.jsonl")
    ap.add_argument("--pairs", default="data/pairs.jsonl")
    ap.add_argument("--stats", default="data/pair_stats.json")
    ap.add_argument("--min-tag-coverage", type=float, default=0.95)
    ap.add_argument("--min-pair-coverage", type=float, default=0.50)
    ap.add_argument("--cos-median", type=float, default=0.86)
    ap.add_argument("--cos-median-tol", type=float, default=0.07)
    ap.add_argument("--cos-p05-min", type=float, default=0.72)
    ap.add_argument("--min-hash-dist", type=int, default=4)
    a = ap.parse_args()

    rows = []
    def gate(name, ok, detail):
        rows.append((name, bool(ok), detail))

    imgs = sorted(Path(a.images).glob("*.jpg"))
    gate("images present", len(imgs) > 0, f"{len(imgs)} jpg")

    tags = {}
    if Path(a.tags).exists():
        with open(a.tags) as f:
            for line in f:
                d = json.loads(line); tags[d["id"]] = d.get("tags") or d.get("caption") or ""
    cov = len(tags) / max(len(imgs), 1)
    gate("tag coverage", cov >= a.min_tag_coverage, f"{cov:.3f} (>= {a.min_tag_coverage})")
    lens = [len(t.split(",")) for t in tags.values() if t]
    med = sorted(lens)[len(lens) // 2] if lens else 0
    gate("tags per image", med >= 5, f"median {med} tags/image (>= 5)")

    pairs = []
    if Path(a.pairs).exists():
        with open(a.pairs) as f:
            for line in f:
                try: pairs.append(json.loads(line))
                except Exception: pass
    pcov = len(pairs) / max(len(imgs), 1)
    gate("pair coverage", pcov >= a.min_pair_coverage, f"{pcov:.3f} (>= {a.min_pair_coverage})")
    if pairs:
        same = sum(1 for p in pairs if p["ref_id"] == p["tgt_id"])
        gate("no self pairs", same / len(pairs) < 0.01, f"{same/len(pairs):.3f} self-pairs (< 0.01)")
        empty = sum(1 for p in pairs if not p.get("prompt"))
        gate("prompts non-empty", empty / len(pairs) < 0.01, f"{empty/len(pairs):.3f} empty (< 0.01)")

    if Path(a.stats).exists():
        s = json.loads(Path(a.stats).read_text())
        ok = abs(s.get("cos_p50", 0) - a.cos_median) <= a.cos_median_tol
        gate("pair cos median", ok, f"{s.get('cos_p50'):.3f} (~{a.cos_median}±{a.cos_median_tol})")
        gate("pair cos p05", s.get("cos_p05", 0) >= a.cos_p05_min, f"{s.get('cos_p05'):.3f} (>= {a.cos_p05_min})")
        gate("pair hash distance", s.get("hash_dist_min", 0) >= a.min_hash_dist, f"min {s.get('hash_dist_min')} (>= {a.min_hash_dist})")
    else:
        gate("pair stats", False, "missing pair_stats.json (run build_pseudo_pairs.py)")

    print(f"{'gate':22s} {'result':6s} detail")
    bad = 0
    for name, ok, detail in rows:
        print(f"{name:22s} {'PASS' if ok else 'FAIL':6s} {detail}")
        bad += (not ok)
    print("\nALL GATES PASS" if bad == 0 else f"\n{bad} GATE(S) FAILED")
    sys.exit(0 if bad == 0 else 1)

if __name__ == "__main__":
    main()
