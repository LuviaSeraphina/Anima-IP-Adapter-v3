# 事实核查：这个项目里哪些说法是真的

记录时间：2026-12-08。所有结论都带有可复现的验证方式。

## 1. 仓库

| 说法 | 核实 |
| --- | --- |
| `github.com/circlestone-labs/comfyui-anima-ipadapter` | **不存在**。GitHub API 返回 404，`circlestone-labs` 这个组织也不存在 |
| `github.com/Wenaka2004/comfyui-anima-ipadapter` | **真实存在**，60 stars，最后提交 2026-05-15，默认分支 `main` |
| 从中国大陆访问 GitHub | 直连超时；`ghproxy.net` / `ghfast.top` / `gh-proxy.com` 可用（raw 与 archive 均可） |

复现：
```bash
curl -s https://ungh.cc/repos/circlestone-labs/comfyui-anima-ipadapter   # 404
curl -s https://ungh.cc/repos/Wenaka2004/comfyui-anima-ipadapter        # 200
```

## 2. 训练脚本的真实接口

`training/train_ipa_kohya.py` 的参数是：

```
--pairs-path  --image-dir  --output-dir  --lr  --batch-size  --num-steps
--max-pairs   --log-every  --save-every  --wandb
```

**没有** `--dataset_dir` / `--max_train_steps` / `--base_model` / `--save_every_n_steps`。
用错参数会直接 argparse 报错。

作者自己的启动脚本 `training/train_ipa_slurm.sh` 用的是：

```bash
--num-steps 100000 --batch-size 8 --lr 1e-4 --save-every 1000
#SBATCH --gres=gpu:2
#SBATCH --time=168:00:00     # 7 天
```

即：**官方目标是 10 万步、batch 8、双卡、7 天墙钟**。

## 3. 数据集

`huggingface.co/datasets/Wenaka/anima-ip-adapter-dataset` 真实存在，34.19 GB，14 个 tar：

```
images_00.tar … images_13.tar   (每个约 2.4-2.6 GB，00 号 2.46 GB，13 号 1.42 GB)
```

- 解压后是**扁平的 jpg**：`4279862.jpg`、`4279889.jpg` …
- **没有** txt / jsonl / caption / 配对信息。抽两个分片 46 个 tar 条目全是 `.jpg`；
  解压 70,000 张后 `.txt` 计数为 **0**。
- 每分片约 10,000 张、平均 233 KB/张；全量估算约 140,000 张。
- 所以「图片 + 同名 .txt 描述」的说法不成立，Stage-2 需要的配对关系也无法从这份数据恢复。

## 4. 环境与网络

| 资源 | 可达性 | 实测速度 |
| --- | --- | --- |
| github.com / huggingface.co | 直连不通 | — |
| ghproxy.net（GitHub raw/archive） | 通 | 足够（仓库仅 13 KB） |
| aifasthub.com（HF 数据集镜像） | 通 | 4.3 MB/s 单流，~50 MB/s 多流 |
| hf-mirror.com | 通 | 1.2-1.5 MB/s（慢） |
| modelscope.cn（模型权重） | 通 | 20 MB/s |
| PyPI | 通 | 20-35 MB/s |
| download.pytorch.org | 通 | 5-21 MB/s |

模型权重在 ModelScope 上有 `circlestone-labs/Anima` 镜像，比 HF 快一个数量级：
`anima-base-v1.0.safetensors` 4.18 GB、`qwen_3_06b_base.safetensors` 1.19 GB、
`qwen_image_vae.safetensors` 0.25 GB、`google/siglip2-base-patch16-512` 0.77 GB。

## 5. 存储限制（关键）

个人 Home：Lustre，**100 GiB / 102,400 inodes**。

- venv 装完 torch 占 ~38,000 个 inode（删掉 `*.pyc` 和头文件后约 17,000）
- 70,000 张图 = 70,000 inode
- 因此**全量 140,000 张无法解开**（会超 inode 配额），最多约 70k 张 + 代码环境
- 计算节点本地 `/` 有 79 GB 空闲（实测），所以「全量数据」可行的做法是：
  **tar 存 Home，作业启动时解压到节点本地盘再训练**

## 6. 参考实现

HF 上有第三方 `LuciferTC/Anima-IP-Adapter`（`ip_adapter-Character_Reference-10.safetensors`），
读它的 safetensors header 可见 728 个 tensor，结构是
`blocks.N.adaln_ip` / `ip_k_proj [2048,768]` / `ip_v_proj` + 560 个 lora 参数，
**与本仓库 v3 的 345M 结构（intermediate_encoder / resampler / ip_cross_attns / ip_scales）完全不同**，
不能用于校验本仓库的实现，只能说明 Anima 生态里存在多种 IP-Adapter 注入方案。
