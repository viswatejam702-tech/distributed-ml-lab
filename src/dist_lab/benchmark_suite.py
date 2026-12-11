"""
End-to-end Distributed ML Systems benchmark suite & PERFORMANCE_REPORT.md builder.
"""

from __future__ import annotations

import json
import platform
import tempfile
from pathlib import Path
from typing import Any

import psutil
import torch

from .distributed import run_ddp_and_sharding_benchmark
from .optimizations import run_optimization_suite
from .profiler import TrainingWorkloadConfig, profile_single_device_baseline
from .reliability import verify_interruption_recovery_parity


def run_systems_benchmark_suite(
    *,
    out_dir: str | Path = "reports",
    experiments_dir: str | Path = "experiments",
) -> dict[str, Any]:
    cfg = TrainingWorkloadConfig(steps=6, batch_size=16)
    exp_path = Path(experiments_dir)
    exp_path.mkdir(parents=True, exist_ok=True)
    trace_file = exp_path / "traces" / "baseline_trace.json"

    baseline = profile_single_device_baseline(cfg, trace_out=trace_file)
    optimizations = run_optimization_suite(cfg)
    ddp_res = run_ddp_and_sharding_benchmark(cfg, world_size=2)
    with tempfile.TemporaryDirectory() as tmp_rec:
        recovery = verify_interruption_recovery_parity(
            cfg, work_dir=Path(tmp_rec), interrupt_after_step=3
        )

    payload = {
        "hardware": {
            "platform": platform.platform(),
            "cpu_count": psutil.cpu_count(logical=True),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024.0**3), 2),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "baseline_profile": baseline,
        "optimizations": optimizations,
        "distributed": ddp_res,
        "reliability_recovery": recovery,
    }
    (exp_path / "dist_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rep_path = Path(out_dir)
    rep_path.mkdir(parents=True, exist_ok=True)
    md_out = rep_path / "PERFORMANCE_REPORT.md"

    base_tps = float(
        next(
            v["tokens_per_sec"]
            for v in optimizations["variants"]
            if v["variant"] == "baseline_bs16_dataloader"
        )
    )
    lines = [
        "# Distributed ML Systems Engineering Report",
        "",
        "## 1. Host Hardware & Measurement Baseline",
        f"- **Platform:** `{payload['hardware']['platform']}` | Logical CPUs: `{payload['hardware']['cpu_count']}` | RAM: `{payload['hardware']['total_ram_gb']} GB`",
        f"- **PyTorch:** `{payload['hardware']['torch_version']}` | CUDA Available: `{payload['hardware']['cuda_available']}`",
        f"- **Baseline Training Throughput (`bs=16`):** `{baseline['train_tokens_per_sec']} tok/s` (`{baseline['mean_step_time_ms']} ms/step`), Inference: `{baseline['inference_tokens_per_sec']} tok/s`",
        f"- **Step Time Decomposition (`6` steps total):** DataLoader `{baseline['dataloader_time_ms']} ms`, Forward `{baseline['forward_time_ms']} ms`, Backward `{baseline['backward_time_ms']} ms`, Optimizer `{baseline['optimizer_time_ms']} ms`",
        f"- **Chrome Profiler Trace Exported:** `{baseline['trace_path']}`",
        "",
        "### Top CPU Operators (`torch.profiler`)",
        "| Operator | Self CPU Time (ms) | Calls |",
        "| :--- | ---: | ---: |",
    ]
    for op in baseline["top_profiler_ops"]:
        lines.append(f"| `{op['name']}` | {op['self_cpu_ms']} | {op['calls']} |")

    lines.extend(
        [
            "",
            "## 2. Controlled Optimization Experiments (Before vs After)",
            "",
            "| Variant | Eff. Batch | Time (ms) | Throughput (tok/s) | vs Baseline |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for v in optimizations["variants"]:
        speedup = float(v["tokens_per_sec"]) / max(1e-6, base_tps)
        lines.append(
            f"| `{v['variant']}` | {v['effective_batch_size']} | {v['total_time_ms']} | "
            f"{v['tokens_per_sec']} | `{speedup:.2f}x` |"
        )
    tc = optimizations["torch_compile_probe"]
    lines.append(f"\n- **`torch.compile` Probe:** supported=`{tc['supported']}` ({tc['reason']})")

    lines.extend(
        [
            "",
            "## 3. Distributed Training (`torch.distributed` Gloo CPU) & Sharding",
            f"> **Methodological Limitation:** {ddp_res['caveat']}",
            "",
            f"- **Single-Process Wall Time (`6` steps):** `{ddp_res['single_process_wall_ms']} ms`",
            f"- **2-Process Gloo DDP Spawn Wall Time:** `{ddp_res['ddp_spawn_wall_ms']} ms` (includes Windows process spawn + local IPC sync)",
            f"- **Cross-Rank Parameter Sync Max Drift:** `{ddp_res['max_cross_rank_weight_drift']:.2e}`",
            f"- **FSDP/ZeRO Sharding Memory Factor (2 ranks):** `{ddp_res['fsdp_zero_sharding_demo'][0]['memory_reduction_factor']}x` local shard size (`{ddp_res['fsdp_zero_sharding_demo'][0]['owned_shard_elements']} / {ddp_res['fsdp_zero_sharding_demo'][0]['full_param_elements']}` params per rank)",
            "",
            "## 4. Fault Recovery & Checkpoint Integrity Parity",
            f"- **Interrupted at Step:** `{recovery['interrupted_at_step']}/{recovery['steps_total']}`",
            f"- **Uninterrupted vs Recovered Final Loss:** `{recovery['uninterrupted_final_loss']}` vs `{recovery['recovered_final_loss']}` (`|diff|={recovery['final_loss_abs_diff']:.2e}`)",
            f"- **Max Parameter Tensor Diff:** `{recovery['max_parameter_abs_diff']:.2e}` (Exact Parity Verified: `{recovery['exact_parity_verified']}`)",
            "",
            "## 5. Bottleneck Diagnosis & Hardware Constraints",
            "- Linear matrix multiplications (`aten::addmm` / `aten::mm`) and backward autograd dominate CPU step latency; per-batch `DataLoader` collation overhead shrinks when pre-batched slices or larger batches are used.",
            "- Activation checkpointing deliberately trades extra forward recomputation time during backward for lower intermediate tensor retention.",
            "- Absence of CUDA GPU precludes native NCCL/NVLink multi-GPU scaling measurements on this machine.",
        ]
    )
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload
