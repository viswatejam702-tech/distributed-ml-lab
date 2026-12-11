# Distributed ML Systems Engineering Report

## 1. Host Hardware & Measurement Baseline
- **Platform:** `Windows-10-10.0.26300-SP0` | Logical CPUs: `12` | RAM: `15.69 GB`
- **PyTorch:** `2.14.1+cpu` | CUDA Available: `False`
- **Baseline Training Throughput (`bs=16`):** `10926.24 tok/s` (`46.86 ms/step`), Inference: `29328.65 tok/s`
- **Step Time Decomposition (`6` steps total):** DataLoader `5.925 ms`, Forward `91.376 ms`, Backward `114.094 ms`, Optimizer `69.764 ms`
- **Chrome Profiler Trace Exported:** `experiments\traces\baseline_trace.json`

### Top CPU Operators (`torch.profiler`)
| Operator | Self CPU Time (ms) | Calls |
| :--- | ---: | ---: |
| `aten::mm` | 59.133 | 84 |
| `aten::addmm` | 40.847 | 42 |
| `Optimizer.step#AdamW.step` | 17.218 | 6 |
| `aten::index_select` | 9.77 | 6 |
| `aten::gelu` | 9.391 | 18 |
| `aten::gelu_backward` | 9.313 | 18 |

## 2. Controlled Optimization Experiments (Before vs After)

| Variant | Eff. Batch | Time (ms) | Throughput (tok/s) | vs Baseline |
| :--- | ---: | ---: | ---: | ---: |
| `baseline_bs16_dataloader` | 16 | 276.22 | 11121.6 | `1.00x` |
| `larger_batch_bs32` | 32 | 255.71 | 24027.22 | `2.16x` |
| `grad_accum_bs16_x2` | 32 | 369.08 | 16647.0 | `1.50x` |
| `activation_checkpointing_bs16` | 16 | 337.69 | 9097.12 | `0.82x` |
| `prebatched_zero_collate_bs32` | 32 | 284.91 | 21564.35 | `1.94x` |
| `grad_clip_1_0_bs16` | 16 | 308.92 | 9944.29 | `0.89x` |
| `frequent_checkpoint_every2` | 16 | 207.3 | 14818.91 | `1.33x` |
| `cpu_bf16_autocast_bs16` | 16 | 3636.96 | 844.66 | `0.08x` |

- **`torch.compile` Probe:** supported=`False` (InductorError: InvalidCxxCompiler: Compiler: cl is not found.

Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even mo)

## 3. Distributed Training (`torch.distributed` Gloo CPU) & Sharding
> **Methodological Limitation:** Single-machine CPU Gloo multiprocessing simulation measures IPC gradient sync correctness and local process overhead; it does not demonstrate multi-node NVLink/RDMA throughput scaling.

- **Single-Process Wall Time (`6` steps):** `140.5 ms`
- **2-Process Gloo DDP Spawn Wall Time:** `7195.13 ms` (includes Windows process spawn + local IPC sync)
- **Cross-Rank Parameter Sync Max Drift:** `0.00e+00`
- **FSDP/ZeRO Sharding Memory Factor (2 ranks):** `2.0x` local shard size (`2048 / 4096` params per rank)

## 4. Fault Recovery & Checkpoint Integrity Parity
- **Interrupted at Step:** `3/6`
- **Uninterrupted vs Recovered Final Loss:** `6.463194` vs `6.463194` (`|diff|=0.00e+00`)
- **Max Parameter Tensor Diff:** `0.00e+00` (Exact Parity Verified: `True`)

## 5. Bottleneck Diagnosis & Hardware Constraints
- Linear matrix multiplications (`aten::addmm` / `aten::mm`) and backward autograd dominate CPU step latency; per-batch `DataLoader` collation overhead shrinks when pre-batched slices or larger batches are used.
- Activation checkpointing deliberately trades extra forward recomputation time during backward for lower intermediate tensor retention.
- Absence of CUDA GPU precludes native NCCL/NVLink multi-GPU scaling measurements on this machine.
