# 上游三个必然报错的 bug（以及修法）

`ip_adapter_siglip.py`（训练用）与 `ip_adapter_model.py`（ComfyUI 推理用）**内容完全相同**，
所以两处必须同步修，否则训练出来的权重在 ComfyUI 里加载会 shape 不匹配。

修复补丁见 `patches/`。

## Bug 1：把 decoder 当 encoder 用

`CrossLayerEncoder.forward` 里：

```python
for layer in self.cross_layers:
    s = layer(s, memory=d)      # 传了 memory
```

但 `self.cross_layers` 构造的是 `nn.TransformerEncoderLayer`，它的 `forward` 签名里没有 `memory`：

```
TypeError: TransformerEncoderLayer.forward() got an unexpected keyword argument 'memory'
```

源码注释写的是「shallow features attend to deep features」——这是 decoder 的 cross-attention 语义。
修法：`nn.TransformerEncoderLayer` → `nn.TransformerDecoderLayer`。

## Bug 2：投影维度算错

```python
resampler_input_dim = intermediate_dim * 2   # 以为沿特征维拼接
```

但 `CrossLayerEncoder.forward` 返回的是 `torch.cat([s, d], dim=1)` —— **沿 token 维**拼接，
通道数仍是 768。于是 `TimeResampler.proj_in`（1536→1024）收到的输入是 `[B*3075, 768]`：

```
RuntimeError: mat1 and mat2 shapes cannot be multiplied (6150x768 and 1536x1024)
```

修法：`resampler_input_dim = intermediate_dim`。

> 注意：这里存在一个**无法从公开信息消除的歧义**——作者也可能本意是沿特征维拼接
> （那样 `*2` 才对，但 `forward` 得改成 `dim=-1`）。我们按代码实际行为（token 拼接）
> 修，二者参数量不同，**不能继承作者任何未公开的权重**。

## Bug 3：timestep 嵌入 dtype 不匹配

```python
args = t[:, None].float() * freqs[None]   # 强制 float32
emb  = torch.cat([args.cos(), args.sin()], dim=-1)
return self.time_mlp(emb)                  # 权重是 bf16
```

```
RuntimeError: mat1 and mat2 must have the same dtype, but got Float and BFloat16
```

修法：`self.time_mlp(emb.to(self.time_proj.weight.dtype))`。

## 结论

这三处说明仓库里的 v3 训练脚本**在作者本机之外从未跑通过**（作者本地有未提交的改动）。
修补后模型 345.3 M 参数，`encode_ref` / `forward_block` / backward 全部正常，
且导出的 `state_dict` 能被 `ip_adapter_model.IPAdapterSigLIP` 以 `strict=False` 加载，
`missing=0 unexpected=0`。
