"""
distributed-ml-lab: Profiling, training efficiency optimizations,
distributed data-parallelism & sharding, and exact-parity checkpoint recovery.
"""

from __future__ import annotations

from .profiler import TrainingWorkloadConfig, profile_single_device_baseline

__version__ = "0.1.0"

__all__ = [
    "TrainingWorkloadConfig",
    "__version__",
    "profile_single_device_baseline",
]
