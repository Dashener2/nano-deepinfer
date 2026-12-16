"""Low-overhead, optional CPU/NPU profiling primitives (schema v1)."""
from .core import ProfileConfig, Profiler, profile_stage

__all__ = ["ProfileConfig", "Profiler", "profile_stage"]
