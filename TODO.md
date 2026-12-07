# TODO —— 按顺序执行，每项都有命令和"完成标志"

> 拿到新账号后从第 0 项往下做。任何一项的"完成标志"没达到就停下修，不要往下走。
> 详细故障处理见 [`docs/RUNBOOK.md`](docs/RUNBOOK.md)。

---

## 0. 环境自检

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h . ; df -i .
```

- [ ] 完成标志：GPU 型号是 A100-80GB（或同等 bf16 卡）；`df -i` 剩余 inode > 40,000

---

## 1. 装环境

```bash
bash setup_env.sh
git clone https://github.com/kohya-ss/sd-scripts.git ../sd-scripts
export IPA_SDSCRIPTS=$(cd ../sd-scripts && pwd)
python -c "from library import anima_utils; print('ok')"
```

- [ ] 完成标志：最后一行打印 `ok`

---

## 2. 拉权重与 tagger

```bash
python scripts/download_weights.py --dest models --siglip siglip2
python scripts/download_tagger.py --repo SmilingWolf/wd-eva02-large-tagger-v3 --dest tagger
```

- [ ] 完成标志：`models/` 有 3 个 safetensors（4.18 / 1.19 / 0.25 GB），`siglip2/model.safetensors` 存在，`tagger/model.onnx` 存在

---

## 3. 数据

```bash
bash scripts/prepare_data.sh --shards 0-13 --dir data
python scripts/tag.py --dir data/images --out data/tags.jsonl --batch 32
```

- [ ] 完成标志：`ls data/images | wc -l` ≈ 140,000；`wc -l data/tags.jsonl` ≥ 图片数 × 0.95

> inode 不够就分批：先 7 个分片，训练时再换下一批。

---

## 4. 伪配对 + 自动质检（**最重要的一步**）

```bash
python scripts/build_pseudo_pairs.py --image-dir data/images --tags data/tags.jsonl \
  --out data/pairs.jsonl --stats data/pair_stats.json
python scripts/check_data.py --images data/images --tags data/tags.jsonl \
  --pairs data/pairs.jsonl --stats data/pair_stats.json
```

- [ ] 完成标志：`check_data.py` 打印 `ALL GATES PASS`（退出码 0）
- [ ] 没通过时：按表格调参重跑，**不要**带着不合格的配对去训练

---

## 5. 单卡冒烟（20 步）

```bash
python scripts/train_ipa.py --pairs-path data/pairs.jsonl --image-dir data/images \
  --output-dir out/smoke --resolution 512 --batch-size 2 \
  --num-steps 20 --save-every 10 --log-every 1
```

- [ ] 完成标志：日志有 `step 20/20`；`out/smoke/ipa_step20.safetensors` 存在（约 690 MB）

---

## 6. 8 卡冒烟（20 步）

```bash
export IPA_SINGLE_GPU=1
torchrun --standalone --nproc_per_node=8 scripts/train_ipa.py \
  --pairs-path data/pairs.jsonl --image-dir data/images \
  --output-dir out/smoke8 --resolution 512 --batch-size 2 \
  --num-steps 20 --save-every 10 --log-every 1
```

- [ ] 完成标志：8 行 `[rank i/8] ...`；只有 rank0 打印 step；`out/smoke8/ipa_step20.safetensors` 存在

---

## 7. 正式训练（二选一）

**A. 预算充足（8 卡 ~31 h，约 ¥2,455）**

```bash
export IPA_SINGLE_GPU=1
torchrun --standalone --nproc_per_node=8 scripts/train_ipa.py \
  --pairs-path data/pairs.jsonl --image-dir data/images \
  --output-dir out/stage2 --resolution 512 --batch-size 8 --lr 2e-4 \
  --num-steps 100000 --save-every 2000
```

**B. 预算有限（8 卡 ~9 h，约 ¥735）**：把 `--num-steps` 换成 `30000`。

- [ ] 完成标志：`out/stage2/` 出现 `ipa_step2000.safetensors` 起的一系列权重；
      5,000 步时采样能看出参考图影响（见第 9 项）

---

## 8. 监控（训练中每 30 分钟看一次）

| 现象 | 动作 |
| --- | --- |
| loss 连续 500 步 > 0.30 | 停，检查 lr / 数据 |
| loss 出现 NaN | 停，lr 降到 1e-4 |
| 步速掉到预期一半 | 减少 `--num-workers`，查 I/O |
| 500 步没有新 checkpoint | 查磁盘/inode，调大 `--save-every` |
| OOM | `--batch-size` 减半 |

---

## 9. 采样与收尾

```bash
python scripts/sample_check.py --ipa out/stage2/ipa_step100000.safetensors \
  --ref data/images/<id>.jpg --prompt "1girl, solo, ..." --size 512 --out out/samples/final.png
python scripts/make_manifest.py
```

- [ ] 完成标志：生成 `out/samples/final.png` 与 `final_refpair.png`（左参考、右生成）；
      `out/manifest.json` 含每个权重的 sha256

---

## 10. 发布

- [ ] 权重上传 HuggingFace（**不要**放 GitHub，单个 690 MB）
- [ ] GitHub 放代码 + `out/manifest.json` + 采样图
- [ ] README 写明：数据来源、tagger 版本、步数、GPU 型号、**未做的消融**

---

## 优先级（如果时间/预算只够做一半）

1. **第 4 项（伪配对 + 质检）** —— 没有它，后面所有训练都只是自重建
2. **第 5、6 项（冒烟）** —— 5 分钟，能挡掉 90% 的崩溃
3. 第 7B 项（3 万步）—— 先拿到趋势，再决定要不要加到 10 万步
4. 第 9 项（采样）—— 没有采样图，loss 数字说明不了任何事
