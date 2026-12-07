"""Scan produced IP-Adapter checkpoints and write a manifest (json + markdown)."""
import hashlib, json, os, time
from pathlib import Path

ROOT = Path(os.environ.get("IPA_ROOT", str(Path(__file__).resolve().parent.parent)))
rows = []
for p in sorted(ROOT.glob("out/*/ipa_step*.safetensors"), key=lambda x: (x.parent.name, int(x.stem.split("step")[1]))):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    rows.append({
        "run": p.parent.name,
        "step": int(p.stem.split("step")[1]),
        "path": str(p.relative_to(ROOT)),
        "bytes": p.stat().st_size,
        "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime)),
        "sha256": h.hexdigest(),
    })
(ROOT / "out/manifest.json").write_text(json.dumps({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "checkpoints": rows}, indent=2))
with open(ROOT / "out/manifest.md", "w") as f:
    f.write("| run | step | size | mtime | sha256 (16) |\n| --- | --- | --- | --- | --- |\n")
    for r in rows:
        f.write(f"| {r['run']} | {r['step']} | {r['bytes']/1e9:.2f} GB | {r['mtime']} | `{r['sha256'][:16]}` |\n")
print(f"{len(rows)} checkpoints -> out/manifest.json")
