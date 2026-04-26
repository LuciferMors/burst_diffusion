"""Generic training loop usable for Burst, AR, MDLM, and any ablation variant.

Variant selection happens at construction time (caller wires the model).
The loop itself is uniform — same optimizer, same LR schedule, same eval cadence.
This is what makes the ablation table honest.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math
import time

import torch


@dataclass
class TrainArgs:
    steps: int = 20_000
    batch_size: int = 32
    seq_len: int = 256
    lr: float = 3e-4
    warmup: int = 500
    grad_clip: float = 1.0
    log_every: int = 100
    eval_every: int = 1000
    save_every: int = 5000
    out_dir: str = "logs/run"


def cosine_lr(step: int, args: TrainArgs) -> float:
    if step < args.warmup:
        return args.lr * step / max(1, args.warmup)
    p = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


@torch.no_grad()
def eval_model(model, val_ds, batch_size: int, n_batches: int = 20, device="cpu"):
    model.eval()
    losses = []
    for _ in range(n_batches):
        x = val_ds.sample(batch_size).to(device)
        out = model(x, x[:, :0])  # empty prompt
        losses.append(out["loss_rec"].item())
    model.train()
    avg = sum(losses) / len(losses)
    return {"val_loss_rec": avg, "val_ppl_rec": math.exp(avg)}


def train(model, train_ds, val_ds, args: TrainArgs, device="cuda"):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"
    cfg_path = out_dir / "args.json"
    cfg_path.write_text(json.dumps(asdict(args), indent=2))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    model.to(device)
    model.train()

    t0 = time.time()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] params={n_params:,}  device={device}  steps={args.steps}")
    print(f"[train] writing logs to {log_path}")

    step = 0
    while step < args.steps:
        x = train_ds.sample(args.batch_size).to(device)
        # Empty context for unconditional LM
        c = x[:, :0]
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, args)
        out = model(x, c)
        opt.zero_grad()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        if step % args.log_every == 0:
            row = {
                "step": step,
                "wall_s": time.time() - t0,
                "lr": opt.param_groups[0]["lr"],
                "loss": float(out["loss"].item()),
                "loss_rec": float(out["loss_rec"].item()),
                "loss_kl": float(out["loss_kl"].item()),
                "loss_oi": float(out["loss_oi"].item()),
                "ppl_rec": math.exp(min(20.0, float(out["loss_rec"].item()))),
            }
            print(
                f"step={step:6d}  loss={row['loss']:.3f}  "
                f"rec={row['loss_rec']:.3f}  kl={row['loss_kl']:.3f}  oi={row['loss_oi']:.4f}  "
                f"ppl={row['ppl_rec']:.1f}  lr={row['lr']:.5f}  t={row['wall_s']:.0f}s"
            )
            with open(log_path, "a") as f:
                f.write(json.dumps(row) + "\n")

        if step > 0 and step % args.eval_every == 0:
            ev = eval_model(model, val_ds, args.batch_size, device=device)
            print(f"  [eval] step={step}  val_loss_rec={ev['val_loss_rec']:.3f}  val_ppl={ev['val_ppl_rec']:.2f}")
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": step, "eval": ev}) + "\n")

        if step > 0 and step % args.save_every == 0:
            ckpt = out_dir / f"ckpt_step{step}.pt"
            torch.save({"model": model.state_dict(), "step": step, "args": asdict(args)}, ckpt)
            print(f"  [ckpt] {ckpt}")

        step += 1

    # Final
    ev = eval_model(model, val_ds, args.batch_size, device=device)
    print(f"[final] val_loss_rec={ev['val_loss_rec']:.3f}  val_ppl={ev['val_ppl_rec']:.2f}")
    with open(log_path, "a") as f:
        f.write(json.dumps({"step": step, "final": ev}) + "\n")
    torch.save({"model": model.state_dict(), "step": step, "args": asdict(args), "final": ev},
               out_dir / "ckpt_final.pt")
    return ev
