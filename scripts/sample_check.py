"""Sample with / without the trained IP-Adapter, for automated evaluation.

Loads the pipeline once, then generates every (reference image × prompt) pair.
Used for the identity-similarity check in `eval_sim.py`.

examples
  # with IPA
  python sample_check.py --ipa out/dp3/ipa_step7500.safetensors \
      --refs 4281543,4286287 --prompts "1girl, solo, long_hair|1girl, city, night" \
      --size 512 --outdir out/eval/ipa
  # no-IPA baseline (same seeds, IPA injection disabled)
  python sample_check.py --refs 4281543,4286287 --prompts "..." --size 512 --outdir out/eval/noipa
"""
import argparse, os, sys
from pathlib import Path
import torch, torch.nn.functional as F
from PIL import Image

ROOT = Path(os.environ.get("IPA_ROOT", str(Path(__file__).resolve().parent.parent)))
ANIMA_PATH = os.environ.get("IPA_ANIMA", str(ROOT / "models/anima-base-v1.0.safetensors"))
TE_PATH = os.environ.get("IPA_TE", str(ROOT / "models/qwen_3_06b_base.safetensors"))
VAE_PATH = os.environ.get("IPA_VAE", str(ROOT / "models/qwen_image_vae.safetensors"))
SIGLIP_PATH = os.environ.get("IPA_SIGLIP", str(ROOT / "siglip2"))
_sd = os.environ.get("IPA_SDSCRIPTS")
if not _sd:
    _sd = str(ROOT / "sd-scripts") if (ROOT / "sd-scripts").exists() else str(ROOT / "sd-scripts-src")
sys.path.insert(0, _sd)
for _cand in (Path(__file__).resolve().parent, ROOT / "repo/training", ROOT / "scripts"):
    if (_cand / "ip_adapter_siglip.py").exists():
        sys.path.insert(0, str(_cand)); break

from library import anima_utils, strategy_anima, strategy_base, hunyuan_image_utils, qwen_image_autoencoder_kl
from ip_adapter_siglip import IPAdapterSigLIP
from safetensors.torch import load_file
from transformers import SiglipVisionModel, AutoImageProcessor


def pad_to_square(img, size=512):
    w, h = img.size
    nw, nh = (size, int(h * size / w)) if w > h else (int(w * size / h), size)
    im = img.resize((nw, nh))
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ipa", default=None, help="omit for the no-IPA baseline")
    ap.add_argument("--refs", required=True, help="comma separated image ids or paths")
    ap.add_argument("--prompts", required=True, help="prompts separated by |")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--outdir", default="out/eval")
    a = ap.parse_args()

    dev = torch.device("cuda:0"); dtype = torch.bfloat16
    Path(a.outdir).mkdir(parents=True, exist_ok=True)

    print("[1/5] DiT", flush=True)
    anima = anima_utils.load_anima_model(dev, ANIMA_PATH, "torch", True, dev, dtype, False)
    anima = anima.to(dev, dtype=dtype).eval().requires_grad_(False)

    print("[2/5] TE", flush=True)
    te, _ = anima_utils.load_qwen3_text_encoder(TE_PATH, dtype=dtype, device=dev); te.eval()
    ts_strat = strategy_anima.AnimaTokenizeStrategy(qwen3_path=TE_PATH, t5_tokenizer_path=None,
                                                    qwen3_max_length=512, t5_max_length=512)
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

    print("[3/5] SigLIP", flush=True)
    siglip = SiglipVisionModel.from_pretrained(SIGLIP_PATH, local_files_only=True,
                                               torch_dtype=dtype).to(dev).eval()
    proc = AutoImageProcessor.from_pretrained(SIGLIP_PATH, local_files_only=True)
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
    if a.ipa:
        sd = load_file(a.ipa)
        miss, unexp = ipa.load_state_dict(sd, strict=False)
        print(f"  loaded {a.ipa}: missing={len(miss)} unexpected={len(unexp)}", flush=True)
    else:
        print("  no-IPA baseline: injection disabled", flush=True)
    ipa.to(dev, dtype=dtype).eval()

    refs = []
    for r in a.refs.split(","):
        p = Path(r) if r.endswith(".jpg") else ROOT / "data/images" / f"{r}.jpg"
        refs.append(p)
    prompts = a.prompts.split("|")

    # inject IPA into every block once
    cur = [None]; orig = {}
    if a.ipa:
        for idx, blk in enumerate(anima.blocks):
            orig[idx] = blk.cross_attn.forward
            def make(ca, bi):
                of = ca.forward
                def f(x, attn_params, context=None, rope_emb=None):
                    o_ = of(x, attn_params, context, rope_emb)
                    return o_ + ipa.forward_block(bi, x, cur[0]).to(o_.dtype)
                return f
            blk.cross_attn.forward = make(blk.cross_attn, idx)

    h = w = a.size // 8
    with torch.no_grad():
        for ref in refs:
            pil = Image.open(ref).convert("RGB")
            si = proc(images=[pad_to_square(pil, 512)], return_tensors="pt", do_resize=False)
            si = {k: v.to(dev) for k, v in si.items()}
            o = siglip(**si, output_hidden_states=True)
            deep = o.last_hidden_state.to(dtype)
            shallow = torch.cat([o.hidden_states[i].to(dtype) for i in shallow_idx], dim=1)
            for pi, prompt in enumerate(prompts):
                torch.manual_seed(a.seed + pi)
                ce = text_emb(prompt); cn = text_emb("")
                tsteps, sigs = hunyuan_image_utils.get_timesteps_sigmas(a.steps, 5.0, dev)
                tsteps = tsteps.to(dev, dtype=dtype) / 1000
                lat = torch.randn(1, 16, 1, h, w, device=dev, dtype=dtype)
                pm = torch.zeros(1, 1, h, w, dtype=dtype, device=dev)
                for i, t_ in enumerate(tsteps):
                    ts = t_.expand(1).reshape(1, 1)
                    if a.ipa:
                        cur[0] = ipa.encode_ref(deep, timestep=ts.flatten(), shallow_features=shallow)
                    npc = anima(lat, ts, ce, padding_mask=pm)
                    npu = anima(lat, ts, cn, padding_mask=pm)
                    lat = hunyuan_image_utils.step(lat, npu + a.cfg * (npc - npu), sigs, i).to(lat.dtype)
                dec = vae.decode_to_pixels(lat.to(dtype))
                if dec.ndim == 5:
                    dec = dec.squeeze(2)
                img = dec[0].float().clamp(-1, 1)
                img = ((img + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy().transpose(1, 2, 0)
                out = Path(a.outdir) / f"{ref.stem}__p{pi}.png"
                Image.fromarray(img).save(out)
                combo = Image.new("RGB", (2 * a.size, a.size), (255, 255, 255))
                combo.paste(pil.resize((a.size, a.size)), (0, 0))
                combo.paste(Image.fromarray(img).resize((a.size, a.size)), (a.size, 0))
                combo.save(out.with_name(out.stem + "_refpair.png"))
                print("saved", out, flush=True)


if __name__ == "__main__":
    main()
