# PROF-001 Profiling API

`ProfileConfig`/`Profiler` provide one schema for disabled, lightweight and timeline collection. The default is `mode=off`; no event list is allocated in that mode.

```python
from benchmarks.profiling import ProfileConfig, Profiler

profiler = Profiler(ProfileConfig(mode="light", run_id="run-1", case_id="decode", repeat=0))
with profiler:
    with profiler.stage("forward", request_id="q0", round_id=3, tokens=8):
        runner.run_batch(steps)
profiler.write("outputs/profiling/run-1.json")
```

Schema version 1 records `run_id`, `case_id`, `repeat`, `round_id`, request/stage, host monotonic nanoseconds, device-time availability, error, and arbitrary stage fields. `timeline` attempts `torch_npu.profiler.profile`; unavailable or failed collection is recorded as `timeline_error` instead of changing execution semantics.

`off` is the production/default path, `light` is suitable for request/round attribution, and `timeline` is a short diagnostic mode. Device timestamps are never inferred from host timestamps.
