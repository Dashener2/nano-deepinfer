"""Shared CPU references and evidence helpers for QUANT-001 through QUANT-004."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path("docs/new_job/quantization/round01")
RESULTS = ROOT / "results"
MODEL = "/workspace/round10_models/Qwen3.5-0.8B"
EPS = 1e-6
QMAX = 127


def sha256_file(path: str | Path) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_obj(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def runtime_environment(device: str = "npu:1") -> dict[str, Any]:
    import torch
    import torch_npu

    torch.npu.set_device(device)
    torch.npu.init()
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device": device,
        "device_name": torch.npu.get_device_name(int(device.split(":")[-1])),
        "threads": torch.get_num_threads(),
        "cann": None,
        "mapping": None,
    }
    try:
        from torch_npu.utils.collect_env import get_cann_version
        info["cann"] = get_cann_version()
    except Exception as error:
        info["cann_error"] = str(error)
    return info


def _validate_quant_input(tensor: torch.Tensor, reduce_dim: int) -> torch.Tensor:
    import torch
    if tensor.ndim != 2:
        raise ValueError("quantization expects a 2-D tensor")
    if reduce_dim not in (0, 1):
        raise ValueError("reduce_dim must be 0 or 1")
    if not torch.isfinite(tensor).all():
        raise ValueError("non-finite value in quantization input")
    return tensor.detach().float().cpu()


def symmetric_quantize(tensor: torch.Tensor, *, reduce_dim: int = 1, eps: float = EPS,
                       qmax: int = QMAX, rounding: str = "half_to_even") -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric INT8 quantization along the K dimension.

    W[N,K] reduces dim 1 to one scale per output channel; X[M,K] reduces dim 1
    to one scale per token. reduce_dim=0 is available only for wrong-axis tests.
    """
    import torch
    value = _validate_quant_input(tensor, reduce_dim)
    if eps <= 0 or qmax < 1:
        raise ValueError("invalid eps or qmax")
    reduced = value.abs().amax(dim=reduce_dim)
    scale = reduced.clamp_min(eps) / float(qmax)
    scaled = value / (scale.unsqueeze(reduce_dim) if reduce_dim == 1 else scale.unsqueeze(0))
    if rounding == "half_to_even":
        quantized = torch.round(scaled)
    elif rounding == "half_away_from_zero":
        quantized = torch.sign(scaled) * torch.floor(scaled.abs() + 0.5)
    else:
        raise ValueError("unknown rounding mode")
    quantized = torch.clamp(quantized, -qmax, qmax).to(torch.int8)
    return quantized, scale.to(torch.float32)


def dequantize(q: torch.Tensor, scale: torch.Tensor, reduce_dim: int = 1) -> torch.Tensor:
    import torch
    if q.dtype != torch.int8:
        raise ValueError("q must be int8")
    if q.ndim != 2 or reduce_dim not in (0, 1):
        raise ValueError("invalid dequantize axis")
    scale = scale.float()
    expected = q.shape[0] if reduce_dim == 1 else q.shape[1]
    if scale.ndim != 1 or scale.numel() != expected:
        raise ValueError("scale length does not match quantized dimension")
    return q.float() * (scale.unsqueeze(1) if reduce_dim == 1 else scale.unsqueeze(0))


def int32_matmul_reference(xq: torch.Tensor, wq: torch.Tensor) -> torch.Tensor:
    """Independent integer accumulation, returning float32 promoted by scales later."""
    import torch
    if xq.dtype != torch.int8 or wq.dtype != torch.int8:
        raise ValueError("integer inputs must be int8")
    if xq.ndim != 2 or wq.ndim != 2 or xq.shape[1] != wq.shape[1]:
        raise ValueError("expected [M,K] and [N,K]")
    a = xq.to(torch.int64).cpu()
    b = wq.to(torch.int64).cpu()
    accumulator = a @ b.t()
    bound = int(xq.shape[1]) * 127 * 127
    if bound >= 2**31:
        raise ValueError("INT32 accumulator could overflow for this K")
    if int(accumulator.abs().max()) >= 2**31:
        raise ValueError("INT32 accumulator overflow detected")
    return accumulator.to(torch.int32)


def w8a8_reference(x: torch.Tensor, w: torch.Tensor, *, output_dtype: torch.dtype | None = None) -> dict[str, Any]:
    """Compare pseudo-quantized float matmul with independent INT32 accumulation."""
    import torch
    if output_dtype is None:
        output_dtype = torch.float32
    xq, sx = symmetric_quantize(x, reduce_dim=1)
    wq, sw = symmetric_quantize(w, reduce_dim=1)
    scale = sx[:, None] * sw[None, :]
    xdq = dequantize(xq, sx, 1)
    wdq = dequantize(wq, sw, 1)
    pseudo = xdq @ wdq.t()
    integer = int32_matmul_reference(xq, wq).float() * scale
    if not torch.allclose(pseudo, integer, atol=1e-4, rtol=1e-5):
        raise AssertionError("pseudo-quantized and integer-accumulated references disagree")
    return {
        "output": integer.to(output_dtype),
        "pseudo": pseudo.to(output_dtype),
        "xq": xq,
        "sx": sx,
        "wq": wq,
        "sw": sw,
        "integer_max_abs": int(int32_matmul_reference(xq, wq).abs().max()),
    }


def error_metrics(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, Any]:
    import torch
    actual_dtype, reference_dtype = str(actual.dtype), str(reference.dtype)
    actual = actual.detach().float().cpu()
    reference = reference.detach().float().cpu()
    if actual.shape != reference.shape:
        raise ValueError(f"shape mismatch {tuple(actual.shape)} != {tuple(reference.shape)}")
    if not (torch.isfinite(actual).all() and torch.isfinite(reference).all()):
        raise ValueError("non-finite tensor in error metrics")
    delta = actual - reference
    abs_delta = delta.abs()
    denom = reference.abs().clamp_min(1e-12)
    cosine = 1.0 if reference.norm() == 0 and actual.norm() == 0 else float(
        torch.nn.functional.cosine_similarity(actual.flatten(), reference.flatten(), dim=0)
    )
    first = int((delta != 0).flatten().nonzero()[0]) if bool((delta != 0).any()) else None
    worst_flat = int(abs_delta.argmax().flatten()[0])
    worst_row = worst_flat // actual.shape[1] if actual.ndim == 2 else None
    worst_col = worst_flat % actual.shape[1] if actual.ndim == 2 else None
    return {
        "shape": list(actual.shape),
        "actual_dtype": actual_dtype,
        "reference_dtype": reference_dtype,
        "max_abs": float(abs_delta.max()),
        "rmse": float(delta.square().mean().sqrt()),
        "mean_abs": float(abs_delta.mean()),
        "relative_max": float((abs_delta / denom).max()),
        "cosine": cosine,
        "first_difference": first,
        "worst_flat_index": worst_flat,
        "worst_row": worst_row,
        "worst_col": worst_col,
        "finite": bool(torch.isfinite(actual).all()),
    }


def saturation_metrics(q: torch.Tensor) -> dict[str, Any]:
    total = q.numel()
    if not total:
        raise ValueError("empty tensor")
    values = q.abs()
    return {
        "elements": total,
        "saturated": int((values == 127).sum()),
        "saturation_fraction": float((values == 127).float().mean()),
        "zeros": int((q == 0).sum()),
        "min": int(q.min()),
        "max": int(q.max()),
    }


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty percentile input")
    position = q * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def timing_summary(values_ns: list[int]) -> dict[str, Any]:
    ms = [v / 1e6 for v in values_ns]
    return {"median_ms": median(ms), "min_ms": min(ms), "max_ms": max(ms), "n": len(ms)}


def median_of(values: list[float]) -> float:
    if not values:
        raise ValueError("empty values")
    return median(values)


def fixed_tokens(length: int, offset: int = 0) -> tuple[int, ...]:
    return tuple((2 + offset + i) % 248000 for i in range(length))


def load_captured_ffn_inputs(model_path: str, device: str, dtype: torch.dtype) -> dict[str, Any]:
    """Capture real layer-0 FFN gate/up/down inputs from the frozen 128-token prefill."""
    import torch
    import torch_npu  # noqa: F401
    from minideepinfer.engine import Step
    from minideepinfer.model_runner import ModelRunner

    model = ModelRunner.from_pretrained(model_path, device, dtype, 512).model
    runner = ModelRunner(model, 512)
    captured: dict[str, torch.Tensor] = {}
    handles = []

    def capture(name: str):
        def hook(_module, inputs, _output):
            if name not in captured:
                captured[name] = inputs[0].detach().cpu().clone()
        return hook

    mlp = model.model.layers[0].mlp
    handles.append(mlp.gate_proj.register_forward_hook(capture("gate_in")))
    handles.append(mlp.up_proj.register_forward_hook(capture("up_in")))
    handles.append(mlp.down_proj.register_forward_hook(capture("down_in")))
    prompt = fixed_tokens(128)
    step = Step("capture", "prefill", prompt, tuple(range(128)), tuple(range(128)), tuple(range(128)))
    try:
        logits = runner.forward_batch((step,))[0]
        torch.npu.synchronize(device)
    finally:
        for handle in handles:
            handle.remove()
        runner.release("capture")
    if not {"gate_in", "up_in", "down_in"} <= captured.keys():
        raise RuntimeError("failed to capture real FFN inputs")
    return {
        "gate_in": captured["gate_in"],
        "up_in": captured["up_in"],
        "down_in": captured["down_in"],
        "logits": logits.detach().cpu(),
        "model": model,
    }
