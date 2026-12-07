# 上游原始代码（未修改）

这是 `Wenaka2004/comfyui-anima-ipadapter` 于 2026-05-15 的最后一次提交（`main`）的**原样拷贝**，
仅作对照用。它在本环境**无法直接运行**：见 [`../docs/ARCHITECTURE_FIXES.md`](../docs/ARCHITECTURE_FIXES.md)。

- `training/train_ipa_kohya.py` —— 原始训练脚本（硬编码 `/data/stardust/...`）
- `training/ip_adapter_siglip.py` —— 含 3 个 bug 的模型定义
- `ip_adapter_model.py` —— ComfyUI 推理侧，与上面内容相同，含同样的 3 个 bug
- `training/train_ipa_slurm.sh` —— 作者的启动脚本（100k 步 / bs8 / 双卡 / 7 天）

修正后的版本在 `../scripts/`，补丁在 `../patches/`。
