"""
Distributed concepts demonstration:
1. Real multi-process PyTorch Distributed Data Parallel (torch.distributed + gloo backend on localhost)
   using file-store initialization (safe across Windows & Linux without ephemeral port races).
2. Explicit parameter-state & optimizer-state sharding memory model (ZeRO/FSDP concept) across ranks.

NOTE: Single-machine CPU Gloo runs verify gradient all-reduce correctness and local IPC sync
overhead. They explicitly do NOT prove multi-node RDMA/InfiniBand/NVLink throughput scaling.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from .profiler import ResidualMLPModel, TrainingWorkloadConfig


def _ddp_worker(
    rank: int,
    world_size: int,
    init_file: str,
    cfg_dict: dict[str, Any],
    result_dir: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    init_uri = Path(init_file).resolve().as_uri()
    dist.init_process_group(
        backend="gloo",
        init_method=init_uri,
        rank=rank,
        world_size=world_size,
    )
    try:
        cfg = TrainingWorkloadConfig.model_validate(cfg_dict)
        torch.manual_seed(cfg.seed)
        model = ResidualMLPModel(cfg.vocab_size, cfg.d_model, cfg.n_layers)
        ddp_model = DDP(model)
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=cfg.lr)
        loss_fn = nn.CrossEntropyLoss()

        # Different shard data per rank generated deterministically
        gen = torch.Generator().manual_seed(cfg.seed + rank * 101)
        xb = torch.randint(
            0, cfg.vocab_size, (cfg.steps, cfg.batch_size // world_size or 4, cfg.seq_len), generator=gen
        )
        yb = torch.randint(
            0, cfg.vocab_size, (cfg.steps, cfg.batch_size // world_size or 4, cfg.seq_len), generator=gen
        )

        compute_s = 0.0
        sync_s = 0.0
        final_loss = 0.0

        for step in range(cfg.steps):
            optimizer.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            logits = ddp_model(xb[step])
            loss = loss_fn(logits.view(-1, cfg.vocab_size), yb[step].view(-1))
            loss.backward()
            t1 = time.perf_counter()
            compute_s += t1 - t0

            # Measure explicit barrier + optimizer step sync boundary
            t2 = time.perf_counter()
            dist.barrier()
            sync_s += time.perf_counter() - t2
            optimizer.step()
            final_loss = float(loss.item())

        # Verify parameter weights match identically across all ranks after DDP all-reduce
        weight_sample = next(ddp_model.module.parameters()).detach().clone()
        gathered = [torch.zeros_like(weight_sample) for _ in range(world_size)]
        dist.all_gather(gathered, weight_sample)
        max_rank_drift = max(
            float((gathered[0] - g).abs().max().item()) for g in gathered
        )

        out = {
            "rank": rank,
            "final_loss": round(final_loss, 6),
            "compute_ms": round(compute_s * 1000.0, 2),
            "sync_ms": round(sync_s * 1000.0, 2),
            "max_cross_rank_weight_drift": max_rank_drift,
        }
        Path(result_dir, f"rank_{rank}.json").write_text(
            __import__("json").dumps(out), encoding="utf-8"
        )
    finally:
        dist.destroy_process_group()


def _sharded_zero_worker(
    rank: int,
    world_size: int,
    init_file: str,
    dim: int,
    out_dir: str,
) -> None:
    """
    FSDP / ZeRO parameter + optimizer state sharding concept using all_gather & reduce_scatter_tensor:
    each rank owns only (1 / world_size) of the flattened parameter & AdamW moment buffers.
    """
    init_uri = Path(init_file).resolve().as_uri()
    dist.init_process_group(
        backend="gloo", init_method=init_uri, rank=rank, world_size=world_size
    )
    try:
        shard_size = dim // world_size
        torch.manual_seed(100 + rank)
        local_param_shard = torch.ones(shard_size, dtype=torch.float32) * (rank + 1.0)
        local_adam_m = torch.zeros(shard_size, dtype=torch.float32)

        # 1. All-gather full weights for forward pass
        full_params_list = [torch.zeros(shard_size, dtype=torch.float32) for _ in range(world_size)]
        dist.all_gather(full_params_list, local_param_shard)
        full_params = torch.cat(full_params_list)

        # 2. Local gradient on full forward vector, reduced & scattered back per owner shard
        full_grad = full_params * 0.1 * (rank + 1)
        grad_chunks = list(full_grad.chunk(world_size))
        reduced_chunks = [c.clone() for c in grad_chunks]
        for idx, c in enumerate(reduced_chunks):
            dist.reduce(c, dst=idx, op=dist.ReduceOp.SUM)
        my_grad = reduced_chunks[rank] / world_size

        # 3. Update only owned shard
        local_adam_m = 0.9 * local_adam_m + 0.1 * my_grad
        updated_shard = local_param_shard - 0.05 * local_adam_m

        out = {
            "rank": rank,
            "full_param_elements": dim,
            "owned_shard_elements": int(updated_shard.numel()),
            "memory_reduction_factor": round(dim / max(1, int(updated_shard.numel())), 2),
            "shard_mean_after_step": round(float(updated_shard.mean().item()), 6),
        }
        Path(out_dir, f"zero_rank_{rank}.json").write_text(
            __import__("json").dumps(out), encoding="utf-8"
        )
    finally:
        dist.destroy_process_group()


def run_ddp_and_sharding_benchmark(
    cfg: TrainingWorkloadConfig,
    *,
    world_size: int = 2,
) -> dict[str, Any]:
    """
    Runs single-process vs multi-process Gloo DDP (world_size=2) plus a FSDP/ZeRO sharding parity run.
    """
    import json

    # 1. Single-process baseline timing
    single_cfg = cfg.model_copy(deep=True)
    torch.manual_seed(single_cfg.seed)
    t_s0 = time.perf_counter()
    mdl = ResidualMLPModel(single_cfg.vocab_size, single_cfg.d_model, single_cfg.n_layers)
    opt = torch.optim.AdamW(mdl.parameters(), lr=single_cfg.lr)
    fn = nn.CrossEntropyLoss()
    xb = torch.randint(0, single_cfg.vocab_size, (single_cfg.steps, single_cfg.batch_size, single_cfg.seq_len))
    yb = torch.randint(0, single_cfg.vocab_size, (single_cfg.steps, single_cfg.batch_size, single_cfg.seq_len))
    for st in range(single_cfg.steps):
        opt.zero_grad(set_to_none=True)
        logits = mdl(xb[st])
        loss = fn(logits.view(-1, single_cfg.vocab_size), yb[st].view(-1))
        loss.backward()
        opt.step()
    single_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)

    # 2. Multi-process DDP (Gloo)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        init_file = tmp_path / "gloo_ddp_init"
        init_file.write_text("", encoding="utf-8")
        ddp_t0 = time.perf_counter()
        mp.spawn(
            _ddp_worker,
            args=(world_size, str(init_file), single_cfg.model_dump(), tmp_dir),
            nprocs=world_size,
            join=True,
        )
        ddp_wall_ms = round((time.perf_counter() - ddp_t0) * 1000.0, 2)
        rank_logs = [
            json.loads(Path(tmp_dir, f"rank_{r}.json").read_text(encoding="utf-8"))
            for r in range(world_size)
        ]

    # 3. Multi-process ZeRO / FSDP sharding concept demo
    with tempfile.TemporaryDirectory() as z_dir:
        z_init = Path(z_dir) / "gloo_zero_init"
        z_init.write_text("", encoding="utf-8")
        mp.spawn(
            _sharded_zero_worker,
            args=(world_size, str(z_init), 4096, z_dir),
            nprocs=world_size,
            join=True,
        )
        zero_logs = [
            json.loads(Path(z_dir, f"zero_rank_{r}.json").read_text(encoding="utf-8"))
            for r in range(world_size)
        ]

    max_drift = max(float(r["max_cross_rank_weight_drift"]) for r in rank_logs)
    return {
        "caveat": (
            "Single-machine CPU Gloo multiprocessing simulation measures IPC gradient sync "
            "correctness and local process overhead; it does not demonstrate multi-node NVLink/RDMA throughput scaling."
        ),
        "world_size": world_size,
        "single_process_wall_ms": single_ms,
        "ddp_spawn_wall_ms": ddp_wall_ms,
        "max_cross_rank_weight_drift": max_drift,
        "ddp_rank_metrics": rank_logs,
        "fsdp_zero_sharding_demo": zero_logs,
    }
