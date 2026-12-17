from __future__ import annotations
"""Optional profiling with a stable event schema and graceful degradation."""
from contextlib import contextmanager
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import platform
import time
import uuid

SCHEMA_VERSION = 1
MODES = ("off", "light", "timeline")

@dataclass(frozen=True)
class ProfileConfig:
    mode: str = "off"
    output_dir: str | None = None
    run_id: str | None = None
    case_id: str = "default"
    repeat: int = 0
    device: str | None = None
    warmup: int = 0
    command: tuple[str, ...] = ()

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.repeat < 0 or self.warmup < 0:
            raise ValueError("repeat and warmup must be nonnegative")

class Profiler:
    """A request/round profiler; off mode performs no event allocation."""
    def __init__(self, config: ProfileConfig | None = None, *, metadata=None, clock=None):
        self.config = config or ProfileConfig()
        self.metadata = dict(metadata or {})
        self.clock = clock or time.perf_counter_ns
        self.run_id = self.config.run_id or uuid.uuid4().hex
        self.events = []
        self._timeline = None
        self._timeline_error = None
        self._active = False

    def __enter__(self):
        self._active = True
        if self.config.mode == "timeline":
            try:
                import torch
                import torch_npu
                if not hasattr(torch, 'npu') or torch.npu.device_count() < 1:
                    raise RuntimeError('NPU device is unavailable; timeline not started')
                self._timeline = torch_npu.profiler.profile(with_stack=False)
                self._timeline.__enter__()
            except Exception as error:
                self._timeline = None
                self._timeline_error = f"{type(error).__name__}: {error}"
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._timeline is not None:
            try:
                self._timeline.__exit__(exc_type, exc, tb)
            except Exception as error:
                self._timeline_error = f"{type(error).__name__}: {error}"
        self._active = False
        return False

    @contextmanager
    def stage(self, name, *, request_id=None, round_id=None, **fields):
        if self.config.mode == "off":
            yield None
            return
        started = self.clock()
        error = None
        try:
            yield started
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            ended = self.clock()
            event = dict(schema_version=SCHEMA_VERSION, run_id=self.run_id,
                         case_id=self.config.case_id, repeat=self.config.repeat,
                         round_id=round_id, request_id=request_id, stage=name,
                         host_start_ns=started, host_end_ns=ended,
                         host_elapsed_ns=ended-started, device_time_available=False,
                         error=error)
            event.update(fields)
            self.events.append(event)

    def mark(self, name, *, request_id=None, round_id=None, **fields):
        if self.config.mode == "off":
            return
        now = self.clock()
        self.events.append(dict(schema_version=SCHEMA_VERSION, run_id=self.run_id,
                                case_id=self.config.case_id, repeat=self.config.repeat,
                                round_id=round_id, request_id=request_id, stage=name,
                                host_start_ns=now, host_end_ns=now, host_elapsed_ns=0,
                                device_time_available=False, error=None, **fields))

    def report(self):
        report = dict(schema_version=SCHEMA_VERSION, run_id=self.run_id,
                      mode=self.config.mode, config=asdict(self.config), metadata=self.metadata,
                      python=platform.python_version(), events=self.events,
                      timeline_available=self._timeline is not None,
                      timeline_error=self._timeline_error)
        return report

    def write(self, path=None):
        target = Path(path) if path else (Path(self.config.output_dir) / f"{self.run_id}.json"
                                         if self.config.output_dir else None)
        if target is None:
            return self.report()
        target.parent.mkdir(parents=True, exist_ok=True)
        timeline_path = None
        if self._timeline is not None and self.config.mode == "timeline":
            try:
                timeline_path = target.with_suffix('.trace.json')
                self._timeline.export_chrome_trace(str(timeline_path))
                self.metadata['timeline_trace_path'] = str(timeline_path)
            except Exception as error:
                self._timeline_error = f"{type(error).__name__}: {error}"
        target.write_text(json.dumps(self.report(), ensure_ascii=False, indent=2) + "\n")
        return target

@contextmanager
def profile_stage(profiler, name, **fields):
    if profiler is None:
        yield None
    else:
        with profiler.stage(name, **fields) as value:
            yield value
