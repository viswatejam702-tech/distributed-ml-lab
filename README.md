# Distributed ML Systems Lab (`dist-lab`)

Reproducible engineering suite for measuring single-device bottlenecks (`torch.profiler`), systematic training optimizations, multi-process CPU DDP/sharding overhead (`gloo`), and SHA-256 verified checkpoint interruption/resume parity.

## Modules
- `dist_lab.profiler`: Training & inference throughput, step latency breakdown, CPU/RSS metrics, `torch.profiler` operator table & Chrome trace export.
- `dist_lab.optimizations`: Controlled before-and-after experiments for batch size, gradient accumulation, activation checkpointing, pre-batched data loading, gradient clipping, checkpoint frequency, mixed precision / `torch.compile` hardware checks.
- `dist_lab.distributed`: Real multi-process `torch.distributed` Gloo DDP training & all-reduce synchronization overhead + explicit parameter-sharding memory comparison (strictly labeled as single-machine IPC simulation, not multi-node scaling proof).
- `dist_lab.reliability`: Atomic checkpoint persistence, SHA-256 corruption detection, simulated interruption, and bit-exact weight/loss parity proof against uninterrupted execution.

## Quickstart
```bash
pip install -e . --no-deps
dist-lab run-benchmark --out-dir reports
pytest -q
```
