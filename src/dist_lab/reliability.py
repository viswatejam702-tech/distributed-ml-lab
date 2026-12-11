"""
Fault-tolerance & checkpoint recovery lab:
- Atomic write via temporary staging + SHA-256 verification manifest
- Corrupt/incomplete checkpoint detection
- Interrupted run vs uninterrupted execution exact-parity verification (weights & loss atol=1e-6)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from .profiler import ResidualMLPModel, TrainingWorkloadConfig, make_synthetic_dataset


class CheckpointIntegrityError(RuntimeError):
    """Raised when a checkpoint is incomplete, corrupted, or fails SHA-256 verification."""


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_atomic_checkpoint(
    ckpt_dir: Path,
    *,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_val: float,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_weights = ckpt_dir / "state.pt.tmp"
    final_weights = ckpt_dir / "state.pt"
    payload = {
        "step": step,
        "loss": loss_val,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "rng_state": torch.get_rng_state(),
    }
    torch.save(payload, tmp_weights)
    os.replace(tmp_weights, final_weights)

    manifest = {
        "step": step,
        "loss": loss_val,
        "state_pt_sha256": _sha256_bytes(final_weights),
        "state_pt_bytes": final_weights.stat().st_size,
        "status": "complete",
    }
    tmp_manifest = ckpt_dir / "manifest.json.tmp"
    final_manifest = ckpt_dir / "manifest.json"
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, final_manifest)
    return ckpt_dir


def load_and_verify_checkpoint(ckpt_dir: Path) -> dict[str, Any]:
    manifest_path = ckpt_dir / "manifest.json"
    weights_path = ckpt_dir / "state.pt"
    if not manifest_path.exists() or not weights_path.exists():
        raise CheckpointIntegrityError(f"Incomplete checkpoint directory: {ckpt_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise CheckpointIntegrityError(f"Checkpoint status not complete: {manifest.get('status')}")
    actual_sha = _sha256_bytes(weights_path)
    if actual_sha != manifest.get("state_pt_sha256"):
        raise CheckpointIntegrityError(
            f"SHA-256 mismatch in {weights_path}: expected {manifest.get('state_pt_sha256')}, got {actual_sha}"
        )
    return torch.load(weights_path, weights_only=False)


def verify_interruption_recovery_parity(
    cfg: TrainingWorkloadConfig,
    *,
    work_dir: Path,
    interrupt_after_step: int = 3,
) -> dict[str, Any]:
    """
    Executes two identical training runs from identical initial seed & batches:
      Run A: Uninterrupted for `cfg.steps` steps.
      Run B: Interrupted after `interrupt_after_step`, checkpoint saved/verified, resumed cleanly.
    Proves exact numerical weight & final-loss parity between uninterrupted vs recovered execution.
    """
    batches = list(DataLoader(make_synthetic_dataset(cfg), batch_size=cfg.batch_size, shuffle=False))
    loss_fn = nn.CrossEntropyLoss()

    # Run A: Uninterrupted
    torch.manual_seed(cfg.seed)
    mdl_a = ResidualMLPModel(cfg.vocab_size, cfg.d_model, cfg.n_layers)
    opt_a = torch.optim.AdamW(mdl_a.parameters(), lr=cfg.lr)
    losses_a: list[float] = []
    for st in range(cfg.steps):
        xb, yb = batches[st % len(batches)]
        opt_a.zero_grad(set_to_none=True)
        out = mdl_a(xb)
        loss = loss_fn(out.view(-1, cfg.vocab_size), yb.view(-1))
        loss.backward()
        opt_a.step()
        losses_a.append(float(loss.item()))

    # Run B: Interrupted at interrupt_after_step, then resumed
    torch.manual_seed(cfg.seed)
    mdl_b1 = ResidualMLPModel(cfg.vocab_size, cfg.d_model, cfg.n_layers)
    opt_b1 = torch.optim.AdamW(mdl_b1.parameters(), lr=cfg.lr)
    ckpt_dir = work_dir / f"ckpt_step_{interrupt_after_step}"
    for st in range(interrupt_after_step):
        xb, yb = batches[st % len(batches)]
        opt_b1.zero_grad(set_to_none=True)
        out = mdl_b1(xb)
        loss = loss_fn(out.view(-1, cfg.vocab_size), yb.view(-1))
        loss.backward()
        opt_b1.step()
        if st + 1 == interrupt_after_step:
            save_atomic_checkpoint(
                ckpt_dir,
                step=st + 1,
                model=mdl_b1,
                optimizer=opt_b1,
                loss_val=float(loss.item()),
            )

    state = load_and_verify_checkpoint(ckpt_dir)
    mdl_b2 = ResidualMLPModel(cfg.vocab_size, cfg.d_model, cfg.n_layers)
    opt_b2 = torch.optim.AdamW(mdl_b2.parameters(), lr=cfg.lr)
    mdl_b2.load_state_dict(state["model_state"])
    opt_b2.load_state_dict(state["optimizer_state"])
    torch.set_rng_state(state["rng_state"])

    losses_b: list[float] = []
    for st in range(int(state["step"]), cfg.steps):
        xb, yb = batches[st % len(batches)]
        opt_b2.zero_grad(set_to_none=True)
        out = mdl_b2(xb)
        loss = loss_fn(out.view(-1, cfg.vocab_size), yb.view(-1))
        loss.backward()
        opt_b2.step()
        losses_b.append(float(loss.item()))

    max_weight_diff = max(
        float((pa.detach() - pb.detach()).abs().max().item())
        for pa, pb in zip(mdl_a.parameters(), mdl_b2.parameters())
    )
    final_loss_diff = abs(losses_a[-1] - losses_b[-1])
    return {
        "steps_total": cfg.steps,
        "interrupted_at_step": interrupt_after_step,
        "uninterrupted_final_loss": round(losses_a[-1], 6),
        "recovered_final_loss": round(losses_b[-1], 6),
        "final_loss_abs_diff": final_loss_diff,
        "max_parameter_abs_diff": max_weight_diff,
        "exact_parity_verified": bool(max_weight_diff < 1e-6 and final_loss_diff < 1e-6),
    }
