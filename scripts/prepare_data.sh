#!/bin/bash
# Download the public IP-Adapter image pool, extract a subset, caption it, build pairs.jsonl
#
#   bash scripts/prepare_data.sh --shards 0-6 --dir data --caption
#
# Notes
#  * aifasthub.com mirrors the HF dataset and is much faster than hf-mirror from CN.
#  * the shards contain ONLY flat .jpg: no captions, no pairing metadata.
#  * each shard is ~10k files, so watch your inode quota (home 102,400 inodes here).
set -eu
SHARDS="0-6"; DIR="data"; DO_CAP=0; RANKS=1
while [ $# -gt 0 ]; do
  case "$1" in
    --shards) SHARDS="$2"; shift 2;;
    --dir) DIR="$2"; shift 2;;
    --caption) DO_CAP=1; shift;;
    --ranks) RANKS="$2"; shift 2;;
    *) echo "unknown $1"; exit 1;;
  esac
done
BASE="https://aifasthub.com/datasets/Wenaka/anima-ip-adapter-dataset/resolve/main"
mkdir -p "$DIR/images" "$DIR/tars"

IFS='-' read -r A B <<<"$SHARDS"
for i in $(seq "$A" "$B"); do
  n=$(printf "%02d" "$i")
  [ -s "$DIR/tars/images_$n.tar" ] || {
    echo "[dl] images_$n.tar"
    curl -sSL --retry 5 -o "$DIR/tars/images_$n.tar" "$BASE/images_$n.tar"
  }
  echo "[extract] $n"
  tar -xf "$DIR/tars/images_$n.tar" -C "$DIR/images"
done
echo "[images] $(ls "$DIR/images" | wc -l)"

if [ "$DO_CAP" = "1" ]; then
  for r in $(seq 0 $((RANKS-1))); do
    python scripts/caption.py --rank "$r" --world-size "$RANKS" \
      --batch 16 --max-new 48 --size 336 --out "$DIR/captions.rank$r.jsonl" &
  done
  wait
  cat "$DIR"/captions.rank*.jsonl > "$DIR/captions.jsonl"
  echo "[captions] $(wc -l < "$DIR/captions.jsonl")"
fi

python scripts/build_pairs.py --image-dir "$DIR/images" \
  ${DO_CAP:+--captions "$DIR/captions.jsonl"} --out "$DIR/pairs.jsonl"
