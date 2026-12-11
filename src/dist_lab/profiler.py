"""
Single-device baseline profiler using torch.profiler, DataLoader latency decomposition,
training & inference throughput, CPU RSS, and Chrome trace export.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import psutil
import torch
from pydantic import BaseModel
from torch import nn
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader, TensorDataset


class TrainingWorkloadConfig(BaseModel):
    vocab_size: int = 512
    seq_len: int = 32
    d_model: int = 96
    n_layers: int = 3
    num_samples: int = 256
    batch_size: int = 16
    steps: int = 8
    lr: float = 1e-3
    seed: int = 42


class ResidualMLPModel(nn.Module):
    """Lightweight stacked transformer-style MLP block for controlled systems benchmarking."""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model * 4),
                    nn.GELU(),
                    nn.Linear(d_model * 4, d_model),
                )
                for _ in range(n_layers)
            ]
        )
        self.head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        x: torch.Tensor,
        *,
        use_activation_checkpointing: bool = False,
    ) -> torch.Tensor:
        h = self.embed(x)
        for blk in self.blocks:
            if use_activation_checkpointing and self.training:
                h = h + torch.utils.checkpoint.checkpoint(blk, h, use_reentrant=False)
            else:
                h = h + blk(h)
        return self.head(h)


def make_synthetic_dataset(cfg: TrainingWorkloadConfig) -> TensorDataset:
    gen = torch.Generator().manual_seed(cfg.seed)
    inputs = torch.randint(0, cfg.vocab_size, (cfg.num_samples, cfg.seq_len), generator=gen)
    targets = torch.randint(0, cfg.vocab_size, (cfg.num_samples, cfg.seq_len), generator=gen)
    return TensorDataset(inputs, targets)


def measure_inference_throughput(
    model: nn.Module,
    sample_inputs: torch.Tensor,
    *,
    repeats: int = 6,
) -> dict[str, float]:
    model.eval()
    t0 = time.perf_counter()
    total_tokens = 0
    with torch.no_grad():
        for _ in range(repeats):
            _ = model(sample_inputs)
            total_tokens += int(sample_inputs.numel())
    dt = max(1e-6, time.perf_counter() - t0)
    return {
        "inference_tokens_per_sec": round(total_tokens / dt, 2),
        "inference_samples_per_sec": round((sample_inputs.shape[0] * repeats) / dt, 2),
        "inference_total_ms": round(dt * 1000.0, 2),
    }


def profile_single_device_baseline(
    cfg: TrainingWorkloadConfig,
    *,
    trace_out: str | Path | None = "experiments/traces/baseline_trace.json",
) -> dict[str, Any]:
    """
    Measures real single-device training throughput, inference throughput, step latency
    decomposition (dataloader vs forward vs backward vs optimizer), RSS memory, CPU util,
    and exports a torch.profiler trace.
    """
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ResidualMLPModel(cfg.vocab_size, cfg.d_model, cfg.n_layers).to(device)
    ds = make_synthetic_dataset(cfg)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    proc = psutil.Process()
    proc.cpu_percent(interval=None)
    rss_start = proc.memory_info().rss / (1024.0 * 1024.0)

    dl_ms = 0.0
    fwd_ms = 0.0
    bwd_ms = 0.0
    opt_ms = 0.0
    total_tokens = 0
    total_samples = 0

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    model.train()
    with profile(activities=activities, record_shapes=True) as prof:
        it = iter(loader)
        for _ in range(cfg.steps):
            t0 = time.perf_counter()
            try:
                xb, yb = next(it)
            except StopIteration:
                it = iter(loader)
                xb, yb = next(it)
            dl_ms += (time.perf_counter() - t0) * 1000.0

            xb = xb.to(device)
            yb = yb.to(device)

            t1 = time.perf_counter()
            logits = model(xb)
            loss = loss_fn(logits.view(-1, cfg.vocab_size), yb.view(-1))
            fwd_ms += (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            loss.backward()
            bwd_ms += (time.perf_counter() - t2) * 1000.0

            t3 = time.perf_counter()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_ms += (time.perf_counter() - t3) * 1000.0

            total_samples += int(xb.shape[0])
            total_tokens += int(xb.numel())

    rss_end = proc.memory_info().rss / (1024.0 * 1024.0)
    cpu_pct = proc.cpu_percent(interval=None)
    total_train_s = max(1e-6, (dl_ms + fwd_ms + bwd_ms + opt_ms) / 1000.0)

    if trace_out is not None:
        t_path = Path(trace_out)
        t_path.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(t_path))

    top_ops = sorted(
        prof.key_averages(),
        key=lambda x: getattr(x, "self_cpu_time_total", 0.0),
        reverse=True,
    )[:6]

    sample_x, _ = next(iter(loader))
    inf_stats = measure_inference_throughput(model, sample_x.to(device))

    return {
        "device": device,
        "steps": cfg.steps,
        "batch_size": cfg.batch_size,
        "train_tokens_per_sec": round(total_tokens / total_train_s, 2),
        "train_samples_per_sec": round(total_samples / total_train_s, 2),
        "mean_step_time_ms": round((total_train_s * 1000.0) / cfg.steps, 3),
        "dataloader_time_ms": round(dl_ms, 3),
        "forward_time_ms": round(fwd_ms, 3),
        "backward_time_ms": round(bwd_ms, 3),
        "optimizer_time_ms": round(opt_ms, 3),
        "rss_start_mb": round(rss_start, 2),
        "rss_end_mb": round(rss_end, 2),
        "cpu_util_percent": round(float(cpu_pct), 2),
        "gpu_peak_mb": round(
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2
        )
        if torch.cuda.is_available()
        else 0.0,
        "trace_path": str(trace_out) if trace_out else None,
        "top_profiler_ops": [
            {
                "name": str(op.key),
                "self_cpu_ms": round(float(op.self_cpu_time_total) / 1000.0, 3),
                "calls": int(op.count),
            }
            for op in top_ops
        ],
        **inf_stats,
    }
