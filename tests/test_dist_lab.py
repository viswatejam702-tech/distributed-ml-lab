"""Tests for Distributed ML Systems Lab: profiling, optimizations, Gloo DDP, sharding, and recovery parity."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dist_lab.benchmark_suite import run_systems_benchmark_suite
from dist_lab.distributed import run_ddp_and_sharding_benchmark
from dist_lab.optimizations import run_optimization_suite
from dist_lab.profiler import TrainingWorkloadConfig, profile_single_device_baseline
from dist_lab.reliability import (
    CheckpointIntegrityError,
    load_and_verify_checkpoint,
    save_atomic_checkpoint,
    verify_interruption_recovery_parity,
)


def test_profiler_and_optimizations(tmp_path: Path) -> None:
    cfg = TrainingWorkloadConfig(steps=3, batch_size=8, num_samples=64)
    prof = profile_single_device_baseline(cfg, trace_out=tmp_path / "trace.json")
    assert prof["train_tokens_per_sec"] > 0
    assert prof["inference_tokens_per_sec"] > 0
    assert (tmp_path / "trace.json").exists()

    opt = run_optimization_suite(cfg)
    assert len(opt["variants"]) >= 6


def test_checkpoint_corruption_and_recovery_parity(tmp_path: Path) -> None:
    cfg = TrainingWorkloadConfig(steps=6, batch_size=8, num_samples=64, seed=11)
    parity = verify_interruption_recovery_parity(cfg, work_dir=tmp_path, interrupt_after_step=3)
    assert parity["exact_parity_verified"] is True

    # Verify corrupt state.pt triggers explicit integrity error
    ckpt_dir = tmp_path / "ckpt_step_3"
    (ckpt_dir / "state.pt").write_bytes(b"corrupt")
    with pytest.raises(CheckpointIntegrityError):
        load_and_verify_checkpoint(ckpt_dir)

    # Verify incomplete checkpoint (no manifest) raises error
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    mdl = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(mdl.parameters(), lr=0.1)
    save_atomic_checkpoint(incomplete, step=1, model=mdl, optimizer=opt, loss_val=1.0)
    (incomplete / "manifest.json").unlink()
    with pytest.raises(CheckpointIntegrityError):
        load_and_verify_checkpoint(incomplete)


def test_gloo_ddp_sync_and_sharding() -> None:
    cfg = TrainingWorkloadConfig(steps=3, batch_size=8, num_samples=64, d_model=32, n_layers=2)
    ddp = run_ddp_and_sharding_benchmark(cfg, world_size=2)
    assert ddp["max_cross_rank_weight_drift"] < 1e-6
    assert ddp["fsdp_zero_sharding_demo"][0]["memory_reduction_factor"] == 2.0


def test_full_benchmark_suite_reports(tmp_path: Path) -> None:
    res = run_systems_benchmark_suite(
        out_dir=tmp_path / "reports", experiments_dir=tmp_path / "experiments"
    )
    assert res["reliability_recovery"]["exact_parity_verified"] is True
    assert (tmp_path / "reports" / "PERFORMANCE_REPORT.md").exists()
    assert (tmp_path / "experiments" / "dist_results.json").exists()


def test_dist_lab_fastapi_endpoints() -> None:
    from fastapi.testclient import TestClient

    from dist_lab.api import app

    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    r_rec = client.post("/benchmark/live-recovery")
    assert r_rec.status_code == 200
    assert r_rec.json()["exact_parity_verified"] is True
    r_prof = client.post("/benchmark/live-profile")
    assert r_prof.status_code == 200
    assert r_prof.json()["train_tokens_per_sec"] > 0
