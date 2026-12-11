"""
Controlled before-and-after training efficiency experiments:
- Batch size scaling
- Gradient accumulation equivalence
- Activation checkpointing compute vs peak tensor tradeoff
- Pre-batched tensor indexing vs PyTorch DataLoader collation overhead
- Gradient clipping, checkpoint save frequency, and hardware-guarded mixed precision / torch.compile
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from .profiler import ResidualMLPModel, TrainingWorkloadConfig, make_synthetic_dataset


def _run_variant(
    *,
    name: str,
    cfg: TrainingWorkloadConfig,
    batch_size: int,
    grad_accum: int = 1,
    use_activation_ckpt: bool = False,
    prebatched: bool = False,
    grad_clip: float | None = None,
    save_every: int | None = None,
    use_bf16_autocast: bool = False,
) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ResidualMLPModel(cfg.vocab_size, cfg.d_model, cfg.n_layers).to(device).train()
    ds = make_synthetic_dataset(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    if prebatched:
        x_all, y_all = ds.tensors
        batches = [
            (x_all[i : i + batch_size], y_all[i : i + batch_size])
            for i in range(0, len(x_all), batch_size)
        ]
    else:
        batches = list(DataLoader(ds, batch_size=batch_size, shuffle=False))

    total_tokens = 0
    last_loss = 0.0
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp_ckpt_dir:
        for opt_step in range(cfg.steps):
            optimizer.zero_grad(set_to_none=True)
            for acc_i in range(grad_accum):
                xb, yb = batches[(opt_step * grad_accum + acc_i) % len(batches)]
                xb = xb.to(device)
                yb = yb.to(device)
                if use_bf16_autocast:
                    with torch.autocast(device_type=device, dtype=torch.bfloat16):
                        logits = model(xb, use_activation_checkpointing=use_activation_ckpt)
                        loss = loss_fn(logits.view(-1, cfg.vocab_size), yb.view(-1)) / grad_accum
                else:
                    logits = model(xb, use_activation_checkpointing=use_activation_ckpt)
                    loss = loss_fn(logits.view(-1, cfg.vocab_size), yb.view(-1)) / grad_accum
                loss.backward()
                total_tokens += int(xb.numel())
                last_loss = float(loss.item() * grad_accum)

            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            if save_every is not None and (opt_step + 1) % save_every == 0:
                torch.save(model.state_dict(), Path(tmp_ckpt_dir) / f"ckpt_{opt_step + 1}.pt")

    elapsed = max(1e-6, time.perf_counter() - t0)
    return {
        "variant": name,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "activation_checkpointing": use_activation_ckpt,
        "prebatched_loader": prebatched,
        "grad_clip": grad_clip,
        "save_every": save_every,
        "bf16_autocast": use_bf16_autocast,
        "steps": cfg.steps,
        "total_time_ms": round(elapsed * 1000.0, 2),
        "tokens_per_sec": round(total_tokens / elapsed, 2),
        "final_loss": round(last_loss, 5),
    }


def check_torch_compile_support(cfg: TrainingWorkloadConfig) -> dict[str, Any]:
    """
    Tests whether torch.compile produces an executable forward pass on this host
    without assuming C++ compiler / Triton support exists.
    """
    model = ResidualMLPModel(cfg.vocab_size, cfg.d_model, cfg.n_layers)
    sample = torch.randint(0, cfg.vocab_size, (4, cfg.seq_len))
    try:
        compiled = torch.compile(model)
        with torch.no_grad():
            _ = compiled(sample)
        return {"supported": True, "reason": "Compiled and executed successfully"}
    except Exception as exc:  # noqa: BLE001 — environment probe explicitly captures compiler error
        return {"supported": False, "reason": f"{type(exc).__name__}: {str(exc)[:180]}"}


def run_optimization_suite(cfg: TrainingWorkloadConfig) -> dict[str, Any]:
    """Runs controlled before-and-after optimization benchmarks on identical workload."""
    results = [
        _run_variant(name="baseline_bs16_dataloader", cfg=cfg, batch_size=16),
        _run_variant(name="larger_batch_bs32", cfg=cfg, batch_size=32),
        _run_variant(
            name="grad_accum_bs16_x2", cfg=cfg, batch_size=16, grad_accum=2
        ),
        _run_variant(
            name="activation_checkpointing_bs16",
            cfg=cfg,
            batch_size=16,
            use_activation_ckpt=True,
        ),
        _run_variant(
            name="prebatched_zero_collate_bs32",
            cfg=cfg,
            batch_size=32,
            prebatched=True,
        ),
        _run_variant(
            name="grad_clip_1_0_bs16", cfg=cfg, batch_size=16, grad_clip=1.0
        ),
        _run_variant(
            name="frequent_checkpoint_every2", cfg=cfg, batch_size=16, save_every=2
        ),
        _run_variant(
            name="cpu_bf16_autocast_bs16", cfg=cfg, batch_size=16, use_bf16_autocast=True
        ),
    ]
    compile_probe = check_torch_compile_support(cfg)
    return {
        "variants": results,
        "torch_compile_probe": compile_probe,
    }
