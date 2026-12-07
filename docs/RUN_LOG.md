# 实跑记录（2026-12-08，SAI 主站）

时区 Asia/Shanghai。集群：`8A100M80` 分区，1 节点 × 8×A100-SXM4-80GB，¥9.9/GPU·时。

## 时间线

| 时间 | 事件 |
| --- | --- |
| 01:10 | 开始；登录节点无 GPU；`nvidia-smi` 不存在 |
| 01:12 | 核实：`circlestone-labs/comfyui-anima-ipadapter` 不存在；真实仓库 `Wenaka2004/...` |
| 01:14 | 网络探测：github.com / huggingface.co 直连不通；ghproxy.net / aifasthub / modelscope 可用 |
| 01:16 | 经 ghproxy 取回仓库（13 KB）；读 `train_ipa_kohya.py`（372 行） |
| 01:20 | 核实数据集：14 个 tar、34.19 GB、**只有 jpg** |
| 01:22 | 从 ModelScope 拉 Anima 权重（20 MB/s）：4.18 GB + 1.19 GB + 0.25 GB |
| 01:24 | 建 venv（系统无 ensurepip，改用 virtualenv）；装 torch 2.6.0+cu124 |
| 01:24–01:33 | 用 aifasthub 多流下载 7 个分片并解压 → 70,000 张 |
| 01:34 | 发现 Home inode 配额 102,400 被打满（venv 38k + 图片 70k），清理 pyc/头文件 |
| 01:42 | 冒烟作业 3369986（2 卡，20 步）→ 崩在 bug #1 |
| 01:48 | 修 bug #1/#2/#3（见 ARCHITECTURE_FIXES.md） |
| 01:52 | 冒烟 3370486 成功：loss 0.49→0.10，产出 `ipa_step10/20` |
| 01:53 | 正式 run1：3370651，2 卡流水线，1024px，bs=4，0.47 步/秒 |
| 02:09 | 启动 Qwen3-VL 打标（1 卡，8.3 张/秒） |
| 02:32 | 别人释放 3 卡 → 停 run1（step 1080），起 **5 进程数据并行** 3372932（bs=2,1024px），实测 0.92 步/秒 = 9.2 张/秒（原 1.9 的 4.8 倍） |
| 03:06 | VLM caption 完成 26,000 条 |
| 03:07 | WD-EVA02 tagger 进场（danbooru 标签，含角色名） |
| 03:22 | 计划：切 6 卡 / 512px / tag prompt，跑到 05:43 |

## 作业

| 作业号 | 用途 | 卡数 | 结果 |
| --- | --- | --- | --- |
| 3369986 | 冒烟 | 2 | 失败（bug #1） |
| 3370378 | 冒烟 | 2 | 失败（bug #2/#3） |
| 3370486 | 冒烟 | 2 | ✅ 产出 step10/20 |
| 3370651 | run1 2 卡 | 2 | 取消于 step 1080（有人释放卡，改并行） |
| 3371538 | VLM 打标 | 1 | ✅ 26,000 条 |
| 3372932 | dp5 并行 | 5 | 运行中 |
| 3375064/3375400 | WD tagger | 1 | 运行中（80 张/秒） |

## 费用

单卡 ¥9.9/时。截至 03:10 约 5 GPU·时 ≈ **¥50**。

## 踩过的坑

1. **系统 Python 无 ensurepip**，`python -m venv` 失败 → 用 `virtualenv`。
2. **pip 的 `-e .` 相对路径** 新版按 CWD 解析（不是 requirements 文件目录），
   导致 `pip install -r sd-scripts/requirements.txt` 报错 → 先剔除 `-e .` 再单独 `pip install -e`。
3. **SAI 的 sbatch 策略**：`--cpus-per-task` 不允许，CPU 数随 GPU 数自动分配。
4. **`squeue -u` 被平台包装**，要用 `sai jobs local`。
5. **Home inode 配额** 是硬限制，torch 一个环境就占 38k inode。
6. **onnxruntime-gpu 1.32 要求 CUDA 13**，与 torch cu124 不兼容 → 降到 1.22.0 并把
   `venv/.../nvidia/*/lib` 加进 `LD_LIBRARY_PATH`。
