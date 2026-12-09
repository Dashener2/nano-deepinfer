"""Versioned P->D state protocol: full-attention KV, conv history and recurrent state."""

import hashlib
import json
from pathlib import Path

import torch

PROTOCOL_VERSION = 1
STATE_FORMAT = "fp32"


def model_identity(directory):
    data = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def _cpu(tensor):
    return tensor.detach().to("cpu").clone()


def export_state(runner, request_id, slots, *, model_id, prompt_len, max_new_tokens,
                 eos_token_id, first_token, handoff_id=None):
    """Copy one computed prefix to host tensors; source slots are not transferred."""
    if getattr(runner.cache, "quantized", False):
        raise ValueError("the first PD protocol supports FP32 cache only")
    index = list(slots[:prompt_len])
    full = {}
    source_index = torch.tensor(index, device=runner.cache.keys.device)
    for layer, storage in runner.cache.full_layers.items():
        full[layer] = (_cpu(runner.cache.keys[storage].index_select(0, source_index)),
                       _cpu(runner.cache.values[storage].index_select(0, source_index)))
    linear = {}
    for (owner, layer), (history, recurrent) in runner.cache.linear_states.items():
        if owner == request_id:
            linear[layer] = (_cpu(history), _cpu(recurrent))
    tensors = [t for pair in full.values() for t in pair]
    tensors += [t for pair in linear.values() for t in pair]
    nbytes = sum(t.numel() * t.element_size() for t in tensors)
    return dict(
        protocol_version=PROTOCOL_VERSION, format=STATE_FORMAT, model_id=model_id,
        request_id=request_id, handoff_id=handoff_id or request_id,
        prompt_len=prompt_len, cached_len=prompt_len, position=prompt_len,
        max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
        first_token=first_token, output_ids=[first_token],
        kv=full, linear=linear, nbytes=nbytes, tensors=len(tensors),
    )


def validate_state(state, *, model_id, prompt_len=None):
    if state.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("unsupported PD protocol version")
    if state.get("format") != STATE_FORMAT:
        raise ValueError("unsupported PD state format")
    if state.get("model_id") != model_id:
        raise ValueError("PD state model identity does not match the receiver")
    if prompt_len is not None and state.get("prompt_len") != prompt_len:
        raise ValueError("PD state prompt length does not match the reservation")
    if state.get("cached_len") != state.get("prompt_len") or state.get("position") != state.get("prompt_len"):
        raise ValueError("PD state prefix length is inconsistent")
    if not state.get("kv") and not state.get("linear"):
        raise ValueError("PD state contains no model state")


def import_state(runner, state, request_id, slots, *, model_id, prompt_len):
    """Write logical prefix order into the receiver's own (possibly different) slots."""
    from .model_runner import PrefixState

    validate_state(state, model_id=model_id, prompt_len=prompt_len)
    if getattr(runner.cache, "quantized", False):
        raise ValueError("the first PD protocol supports FP32 cache only")
    index = torch.tensor(list(slots[:prompt_len]), dtype=torch.long, device=runner.device)
    with torch.no_grad():
        for layer, (keys, values) in state["kv"].items():
            storage = runner.cache.full_layers[layer]
            runner.cache.keys[storage].index_copy_(0, index, keys.to(runner.device))
            runner.cache.values[storage].index_copy_(0, index, values.to(runner.device))
        for layer, (history, recurrent) in state["linear"].items():
            runner.cache.linear_states[(request_id, layer)] = (
                history.to(runner.device).clone(), recurrent.to(runner.device).clone())
    runner._prefixes[request_id] = PrefixState(tuple(slots[:prompt_len]), True)
    return dict(prompt_len=prompt_len, nbytes=state["nbytes"], tensors=state["tensors"])
