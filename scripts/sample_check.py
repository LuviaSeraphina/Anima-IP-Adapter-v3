"""Qualitative check: sample one image with the trained IP-Adapter.

Mirrors the sampling path of training/train_ipa_kohya.py::sample_image (which is
gated behind --wandb and therefore never ran), but on a single GPU.

usage:
  python sample_check.py --ipa out/run1/ipa_step4500.safetensors \
      --ref data/images/4279862.jpg --prompt "" --out out/sample.png
"""
import argparse, sys, os
from pathlib import Path
import torch, torch.nn.functional as F
from PIL import Image

ROOT = Path(os.environ.get("IPA_ROOT", str(Path(__file__).resolve().parent.parent)))
ANIMA_PATH = os.environ.get("IPA_ANIMA", str(ROOT / "models/anima-base-v1.0.safetensors"))
TE_PATH = os.environ.get("IPA_TE", str(ROOT / "models/qwen_3_06b_base.safetensors"))
VAE_PATH = os.environ.get("IPA_VAE", str(ROOT / "models/qwen_image_vae.safetensors"))
SIGLIP_PATH = os.environ.get("IPA_SIGLIP", str(ROOT / "siglip2"))
sys.path.insert(0, str(ROOT / "sd-scripts-src"))
sys.path.insert(0, str(ROOT / "repo"))

from library import anima_utils, strategy_anima, strategy_base, hunyuan_image_utils, qwen_image_autoencoder_kl
from ip_adapter_model import IPAdapterSigLIP
from safetensors.torch import load_file
from transformers import SiglipVisionModel, AutoImageProcessor


def pad_to_square(img, size=512):
    w, h = img.size
    if w > h:
        nw, nh = size, int(h * size / w)
    else:
        nw, nh = int(w * size / h), size
    im = img.resize((nw, nh))
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ipa", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--neg", default="")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/sample.png")
    a = ap.parse_args()

    dev = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.manual_seed(a.seed)

    print("[1/5] DiT", flush=True)
    anima = anima_utils.load_anima_model(dev, ANIMA_PATH, "torch", True, dev, dtype, False)
    anima = anima.to(dev, dtype=dtype).eval().requires_grad_(False)

    print("[2/5] TE", flush=True)
    te, _ = anima_utils.load_qwen3_text_encoder(TE_PATH, dtype=dtype, device=dev)
    te.eval()
    ts_strat = strategy_anima.AnimaTokenizeStrategy(
        qwen3_path=TE_PATH, t5_tokenizer_path=None, qwen3_max_length=512, t5_max_length=512)
    strategy_base.TokenizeStrategy.set_strategy(ts_strat)
    enc = strategy_anima.AnimaTextEncodingStrategy()
    strategy_base.TextEncodingStrategy.set_strategy(enc)

    def text_emb(prompt):
        tn = ts_strat.tokenize(prompt)
        e = enc.encode_tokens(ts_strat, [te], tn)
        ce = anima._preprocess_text_embeds(e[0].to(dev), e[2].to(dev), e[3].to(dev), e[1].to(dev))
        ce[~e[3].to(dev).bool()] = 0
        if ce.shape[1] < 512:
            ce = F.pad(ce, (0, 0, 0, 512 - ce.shape[1]))
        return ce

    ce = text_emb(a.prompt)
    cn = text_emb(a.neg)

    print("[3/5] SigLIP", flush=True)
    siglip = SiglipVisionModel.from_pretrained(SIGLIP_PATH, local_files_only=True,
                                               torch_dtype=dtype, trust_remote_code=True).to(dev).eval()
    proc = AutoImageProcessor.from_pretrained(SIGLIP_PATH, local_files_only=True, trust_remote_code=True)
    n_layers = len(siglip.encoder.layers)
    shallow_idx = [n_layers // 4, n_layers // 2]

    print("[4/5] VAE", flush=True)
    vae = qwen_image_autoencoder_kl.load_vae(VAE_PATH, device=dev, disable_mmap=True)
    vae.to(dtype).eval()

    print("[5/5] IPA", flush=True)
    ipa = IPAdapterSigLIP(siglip_dim=768, siglip_shallow_dim=768, dit_dim=2048, num_blocks=28,
                          num_queries=32, resampler_depth=4, resampler_heads=16, resampler_dim=1024,
                          resampler_dim_head=64, intermediate_dim=768, intermediate_layers=4,
                          intermediate_heads=12, ip_heads=16, time_embed_dim=320,
                          use_intermediate_encoder=True)
    sd = load_file(a.ipa)
    miss, unexp = ipa.load_state_dict(sd, strict=False)
    print(f"  loaded {a.ipa}: missing={len(miss)} unexpected={len(unexp)}", flush=True)
    ipa.to(dev, dtype=dtype).eval()

    ref = Image.open(a.ref).convert("RGB")
    si = proc(images=[pad_to_square(ref, 512)], return_tensors="pt", do_resize=False)
    si = {k: v.to(dev) for k, v in si.items()}
    with torch.no_grad():
        o = siglip(**si, output_hidden_states=True)
        deep = o.last_hidden_state.to(dtype)
        shallow = torch.cat([o.hidden_states[i].to(dtype) for i in shallow_idx], dim=1)

    # inject IPA into each block's cross-attention
    cur = [None]
    orig = {}
    for idx, blk in enumerate(anima.blocks):
        orig[idx] = blk.cross_attn.forward
        def make(ca, bi):
            of = ca.forward
            def f(x, attn_params, context=None, rope_emb=None):
                o_ = of(x, attn_params, context, rope_emb)
                return o_ + ipa.forward_block(bi, x, cur[0]).to(o_.dtype)
            return f
        blk.cross_attn.forward = make(blk.cross_attn, idx)

    tsteps, sigs = hunyuan_image_utils.get_timesteps_sigmas(a.steps, 5.0, dev)
    tsteps = tsteps.to(dev, dtype=dtype) / 1000
    h = w = a.size // 8
    lat = torch.randn(1, 16, 1, h, w, device=dev, dtype=dtype)
    pm = torch.zeros(1, 1, h, w, dtype=dtype, device=dev)
    with torch.no_grad():
        for i, t_ in enumerate(tsteps):
            ts = t_.expand(1).reshape(1, 1)
            cur[0] = ipa.encode_ref(deep, timestep=ts.flatten(), shallow_features=shallow)
            npc = anima(lat, ts, ce, padding_mask=pm)
            npu = anima(lat, ts, cn, padding_mask=pm)
            lat = hunyuan_image_utils.step(lat, npu + a.cfg * (npc - npu), sigs, i).to(lat.dtype)
    for idx, blk in enumerate(anima.blocks):
        blk.cross_attn.forward = orig[idx]

    with torch.no_grad():
        dec = vae.decode_to_pixels(lat.to(dtype))
    if dec.ndim == 5:
        dec = dec.squeeze(2)
    img = dec[0].float().clamp(-1, 1)
    img = ((img + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy().transpose(1, 2, 0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(a.out)
    # side-by-side ref for eyeballing
    combo = Image.new("RGB", (2048, 1024), (255, 255, 255))
    combo.paste(ref.resize((1024, 1024)), (0, 0))
    combo.paste(Image.fromarray(img).resize((1024, 1024)), (1024, 0))
    combo.save(str(Path(a.out).with_name(Path(a.out).stem + "_refpair.png")))
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
