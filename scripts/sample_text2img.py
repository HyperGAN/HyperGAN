#!/usr/bin/env python3
"""Live prompt sampling, slerp interpolation, intra-prompt diversity, and MoE health probe
for Text-to-Image ParticleGAN runs.

Usage:
  CUDA_VISIBLE_DEVICES=0 /home/martyn/.local/bin/python3.14 scripts/sample_text2img.py \
      --run runs/t2i-flowers102-jev-siglip2-128 \
      --out /tmp/t2i_probe \
      --prompts "A bright red rose" "A yellow sunflower" "A deep purple iris" "A pure white lily"
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoTokenizer

from hypergan.artifacts import _restore_buffers
from hypergan.config import resolve_config
from hypergan.recipes import ComponentGraph, make_prior
from hypergan.text2img import SIGLIP2_MODEL_ID, _compute_train_text_mean, _slerp


def find_latest_bundle_or_checkpoint(run_dir: Path) -> Path:
    bundles = sorted(run_dir.glob("bundles/step*/model.pt"))
    if bundles:
        return bundles[-1]
    ckpts = sorted(run_dir.glob("checkpoints/*/state.pt"))
    if ckpts:
        return ckpts[-1]
    ckpts = sorted(run_dir.glob("checkpoints/step*.pt"))
    if ckpts:
        return ckpts[-1]
    raise FileNotFoundError(f"No bundle or checkpoint found under {run_dir}")


def load_ema_generator(path: Path, device: torch.device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    kind = saved.get("kind")
    if kind == "ema-inference":
        config = resolve_config(saved["config"])
        comp_specs = {"generator": saved["components"]["generator"]}
        graph = ComponentGraph(comp_specs).float().eval().requires_grad_(False)
        graph.models["generator"].load_state_dict(saved["model_states"]["generator"])
        _restore_buffers(graph.models["generator"], saved["model_buffers"]["generator"])
        prior = make_prior(config["prior"], device="cpu", recipe=config.get("recipe")).float().eval().requires_grad_(False)
        prior.load_state_dict(saved["prior"])
        _restore_buffers(prior, saved["prior_buffers"])
        step = int(saved.get("step", 0))
    else:
        config = resolve_config(saved["config"])
        comp_specs = {"generator": config["components"]["generator"]}
        graph = ComponentGraph(comp_specs).float().eval().requires_grad_(False)
        ema_g = saved["ema_graph"]
        if "generator" in ema_g and isinstance(ema_g["generator"], dict):
            graph.models["generator"].load_state_dict(ema_g["generator"])
        else:
            graph.models["generator"].load_state_dict({
                k.replace("models.generator.", "", 1): v
                for k, v in ema_g.items()
                if k.startswith("models.generator.")
            })
        prior = make_prior(config["prior"], device="cpu", recipe=config.get("recipe")).float().eval().requires_grad_(False)
        prior.load_state_dict(saved["ema_prior"])
        step = int(saved.get("step", 0))
    data_args = (config.get("data") or {}).get("args") or {}
    center_text = bool(data_args.get("center_text", False))
    data_root = Path(data_args.get("root", "/nvme/data/text-to-image/xs"))
    return graph.models["generator"].to(device), prior.to(device), step, center_text, data_root


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    arr = x.detach().cpu().clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8).permute(1, 2, 0).numpy()
    return Image.fromarray(arr)


def save_labeled_grid(images: list[list[Image.Image]], col_labels: list[str], out_path: Path):
    rows = len(images)
    cols = len(images[0])
    w, h = images[0][0].size
    header = 28
    canvas = Image.new("RGB", (cols * w, rows * h + header), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for c, label in enumerate(col_labels):
        draw.text((c * w + 4, 6), label[:18], fill=(245, 245, 245))
    for r in range(rows):
        for c in range(cols):
            canvas.paste(images[r][c], (c * w, header + r * h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-seeds", type=int, default=8)
    parser.add_argument("--prompts", nargs="*", default=None)
    parser.add_argument("--eval-csv", type=Path, default=Path("/nvme/data/text-to-image/xs/eval_prompts.csv"))
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt_path = args.checkpoint or find_latest_bundle_or_checkpoint(args.run)
    gen, prior, step, center_text, data_root = load_ema_generator(ckpt_path, device)
    out_dir = args.out or (args.run / f"probe_step_{step:07d}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loaded EMA generator from {ckpt_path} (step={step}, center_text={center_text}) onto {device}")

    if args.prompts:
        prompts = list(args.prompts)
        labels = [f"p{i}" for i in range(len(prompts))]
    else:
        prompts, labels = [], []
        with args.eval_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                prompts.append(row["caption"])
                labels.append(row["name"])

    # Live SigLIP2 text + vision encoding
    tok = AutoTokenizer.from_pretrained(SIGLIP2_MODEL_ID)
    siglip = AutoModel.from_pretrained(SIGLIP2_MODEL_ID, dtype=torch.float32).to(device).eval()

    enc = tok(prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
    text_embs_raw = F.normalize(siglip.text_model(**enc).pooler_output.float(), dim=-1)  # [P, 768]
    if center_text:
        train_mean = _compute_train_text_mean(data_root, image_size=128).to(device)
        text_embs_cond = F.normalize(text_embs_raw - train_mean, dim=-1)
    else:
        text_embs_cond = text_embs_raw

    # Hook MoE routers to measure entropy, dead experts, and prompt-vs-spatial routing variance
    moe_gate_records: dict[str, list[torch.Tensor]] = {}
    hooks = []
    for name, mod in gen.named_modules():
        if hasattr(mod, "router") and isinstance(mod.router, torch.nn.Linear):
            def _make_hook(mname):
                def _hook(_m, _inp, out):
                    # out: [B, T, E] router logits
                    moe_gate_records.setdefault(mname, []).append(out.detach().float().cpu())
                return _hook
            hooks.append(mod.router.register_forward_hook(_make_hook(name)))

    # 1. Generate n_seeds fixed z vectors x all prompts
    rng = torch.Generator(device=device).manual_seed(args.seed)
    z_fixed, _ = prior.sample(args.n_seeds, generator=rng)  # [S, 128]

    all_gen_v = []
    grid_rows: list[list[Image.Image]] = [[] for _ in range(min(4, args.n_seeds))]
    n_grid_cols = min(8, len(prompts))

    # Measure intra-prompt diversity using SigLIP2 vision features across n_seeds per prompt
    intra_prompt_dists = []
    cos_matched_list = []

    for p_idx in range(len(prompts)):
        t_cond = text_embs_cond[p_idx:p_idx + 1].expand(args.n_seeds, -1)
        t_raw = text_embs_raw[p_idx:p_idx + 1].expand(args.n_seeds, -1)
        imgs = gen(z=z_fixed, text=t_cond)  # [S, 3, 128, 128]
        imgs_224 = F.interpolate(imgs.clamp(-1, 1), size=(224, 224), mode="bilinear", align_corners=False)
        v_emb = F.normalize(siglip.vision_model(pixel_values=imgs_224).pooler_output.float(), dim=-1)  # [S, 768]
        all_gen_v.append(v_emb.mean(dim=0, keepdim=True))

        cos_matched_list.append((v_emb * t_raw).sum(dim=-1).mean().item())
        sim_mat = v_emb @ v_emb.T
        triu = torch.triu(torch.ones_like(sim_mat, dtype=torch.bool), diagonal=1)
        intra_prompt_dists.append((1.0 - sim_mat[triu]).mean().item())

        if p_idx < n_grid_cols:
            for r in range(len(grid_rows)):
                grid_rows[r].append(tensor_to_pil(imgs[r]))

    for h in hooks:
        h.remove()

    save_labeled_grid(grid_rows, labels[:n_grid_cols], out_dir / "prompt_x_seed_grid.png")

    # 2. Text-embedding slerp interpolation (prompt 0 -> prompt 1 across 8 steps for 4 fixed z seeds)
    if len(prompts) >= 2:
        n_steps = 8
        slerp_rows: list[list[Image.Image]] = [[] for _ in range(min(4, args.n_seeds))]
        slerp_labels = [f"t={i/(n_steps-1):.2f}" for i in range(n_steps)]
        for s_idx in range(n_steps):
            t_val = s_idx / float(n_steps - 1)
            e_interp = _slerp(text_embs_cond[0:1], text_embs_cond[1:2], t_val).expand(len(slerp_rows), -1)
            imgs = gen(z=z_fixed[:len(slerp_rows)], text=e_interp)
            for r in range(len(slerp_rows)):
                slerp_rows[r].append(tensor_to_pil(imgs[r]))
        save_labeled_grid(slerp_rows, slerp_labels, out_dir / "slerp_grid.png")

    # 3. Quantitative alignment & R@1 across the prompt bank (raw SigLIP2 cosine space)
    V_mean = F.normalize(torch.cat(all_gen_v, dim=0), dim=-1)  # [P, 768]
    sim_pt = V_mean @ text_embs_raw.T  # [P, P]
    r1 = (sim_pt.argmax(dim=-1) == torch.arange(len(prompts), device=device)).float().mean().item()
    diag = sim_pt.diag()
    off_mask = ~torch.eye(len(prompts), dtype=torch.bool, device=device)
    margin = (diag.mean() - sim_pt[off_mask].mean()).item() if len(prompts) > 1 else 0.0

    # 4. MoE Health summary (top-2 entropy, dead experts, prompt vs spatial variance)
    moe_report = {}
    for mname, chunks in moe_gate_records.items():
        logits = torch.stack(chunks, dim=0).reshape(len(prompts), args.n_seeds, -1, chunks[0].shape[-1])
        E = logits.shape[-1]
        scores = torch.sigmoid(logits)
        topk_idx = scores.topk(min(2, E), dim=-1).indices
        usage = torch.bincount(topk_idx.reshape(-1), minlength=E).float()
        usage = usage / (usage.sum() + 1e-8)
        entropy = float((-(usage * (usage + 1e-12).log()).sum() / math.log(E)).item())
        dead = int((usage < 0.01).sum().item())
        probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-8)
        total_var = float(probs.var(dim=(0, 1, 2)).mean().item())
        prompt_var = float(probs.mean(dim=(1, 2)).var(dim=0).mean().item())
        spatial_var = float(probs.mean(dim=(0, 1)).var(dim=0).mean().item())
        seed_var = float(probs.mean(dim=(0, 2)).var(dim=0).mean().item())
        moe_report[mname] = {
            "entropy_norm": round(entropy, 4),
            "dead_experts": dead,
            "num_experts": E,
            "prompt_var_share": round(prompt_var / (total_var + 1e-12), 4),
            "spatial_var_share": round(spatial_var / (total_var + 1e-12), 4),
            "seed_var_share": round(seed_var / (total_var + 1e-12), 4),
        }

    report = {
        "step": step,
        "checkpoint": str(ckpt_path),
        "num_prompts": len(prompts),
        "n_seeds": args.n_seeds,
        "siglip2_cos_matched": round(float(np.mean(cos_matched_list)), 4),
        "siglip2_margin": round(float(margin), 4),
        "siglip2_prompt_bank_r1": round(float(r1), 4),
        "intra_prompt_diversity_cos_dist": round(float(np.mean(intra_prompt_dists)), 4),
        "moe_health": moe_report,
    }
    (out_dir / "probe_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
