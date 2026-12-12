"""Versioned P->D state protocol: full-attention KV, conv history and recurrent state."""

import hashlib
import json
from pathlib import Path

import torch

PROTOCOL_VERSION = 1
STATE_FORMAT = "fp32"


def model_identity(directory):
    root = Path(directory)
    data = (root / "config.json").read_bytes()
    index = root / "model.safetensors.index.json"
    shards = sorted(root.glob("*.safetensors"))
    fingerprint = {"config": hashlib.sha256(data).hexdigest(),
                   "index": hashlib.sha256(index.read_bytes()).hexdigest() if index.exists() else None,
                   "shards": [(path.name, path.stat().st_size) for path in shards]}
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:16]

def _cpu(tensor):
    return tensor.detach().to("cpu").clone()


def estimate_state_bytes(config, prompt_len):
    """Conservative host staging estimate for admission before P exports."""
    full_layers = sum(kind == "full_attention" for kind in getattr(config, "layer_types", ()))
    kv = full_layers * 2 * prompt_len * config.num_key_value_heads * config.head_dim * 4
    linear_layers = sum(kind == "linear_attention" for kind in getattr(config, "layer_types", ()))
    value_state = (config.linear_num_value_heads * config.linear_key_head_dim
                   * config.linear_value_head_dim * 4)
    channels = (2 * config.linear_num_key_heads * config.linear_key_head_dim
                + config.linear_num_value_heads * config.linear_value_head_dim)
    history = channels * (config.linear_conv_kernel_dim - 1) * 4
    return kv + linear_layers * (value_state + history)


def export_state(runner, request_id, slots, *, model_id, prompt_len, max_new_tokens,
                 eos_token_id, first_token, handoff_id=None):
    """Copy one computed prefix to host tensors; source slots are not transferred."""
    quantized = runner.cache.quantized
    if runner.cache.dtype != torch.float32:
        raise ValueError('PD requires FP32 compute state')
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
    extra = {}
    if quantized:
        scales = {layer: tuple(_cpu(t[storage].index_select(0, source_index))
                               for t in (runner.cache.key_scales, runner.cache.value_scales))
                  for layer, storage in runner.cache.full_layers.items()}
        extra.update(scales=scales, group_size=getattr(runner.cache, 'group_size', None))
        tensors.extend(t for pair in scales.values() for t in pair)
    tensors += [t for pair in linear.values() for t in pair]
    nbytes = sum(t.numel() * t.element_size() for t in tensors)
    return dict(
        protocol_version=2 if quantized else PROTOCOL_VERSION,
        format=('int8_group' if hasattr(runner.cache, 'group_size') else 'int8_head') if quantized else STATE_FORMAT,
        model_id=model_id, **extra,
        request_id=request_id, handoff_id=handoff_id or request_id,
        prompt_len=prompt_len, cached_len=prompt_len, position=prompt_len,
        max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
        first_token=first_token, output_ids=[first_token],
        kv=full, linear=linear, nbytes=nbytes, tensors=len(tensors),
    )


def validate_state(state, *, model_id, prompt_len=None):
    quantized = state.get('format') in ('int8_group', 'int8_head')
    if state.get("protocol_version") != (2 if quantized else PROTOCOL_VERSION):
        raise ValueError("unsupported PD protocol version")
    if not quantized and state.get("format") != STATE_FORMAT:
        raise ValueError("unsupported PD state format")
    if state.get("model_id") != model_id:
        raise ValueError("PD state model identity does not match the receiver")
    if prompt_len is not None and state.get("prompt_len") != prompt_len:
        raise ValueError("PD state prompt length does not match the reservation")
    if state.get("cached_len") != state.get("prompt_len") or state.get("position") != state.get("prompt_len"):
        raise ValueError("PD state prefix length is inconsistent")
    if not state.get("kv") and not state.get("linear"):
        raise ValueError("PD state contains no model state")
    tensors = [tensor for pair in state.get("kv", {}).values() for tensor in pair]
    if quantized:
        if any(t.dtype != torch.int8 for t in tensors) or set(state.get('scales', {})) != set(state['kv']):
            raise ValueError('invalid INT8 payload or missing scales')
        tensors = [t for pair in state['scales'].values() for t in pair]
        if any(not torch.isfinite(t).all() or (t <= 0).any() for t in tensors):
            raise ValueError('invalid quantization scale')
    tensors += [tensor for pair in state.get("linear", {}).values() for tensor in pair]
    if any(tensor.dtype != torch.float32 for tensor in tensors):
        raise ValueError("PD state is not FP32")


def import_state(runner, state, request_id, slots, *, model_id, prompt_len, handoff_id=None,
                 max_new_tokens=None, eos_token_id=None):
    """Write logical prefix order into the receiver's own (possibly different) slots."""
    from .model_runner import PrefixState

    validate_state(state, model_id=model_id, prompt_len=prompt_len)
    if state.get("request_id") != request_id:
        raise ValueError("PD state request identity does not match")
    if handoff_id is not None and state.get("handoff_id") != handoff_id:
        raise ValueError("PD state handoff identity does not match")
    if max_new_tokens is not None and state.get("max_new_tokens") != max_new_tokens:
        raise ValueError("PD state output budget does not match the reservation")
    if eos_token_id is not None and state.get("eos_token_id") != eos_token_id:
        raise ValueError("PD state EOS does not match the reservation")
    cache = runner.cache
    fmt = ('int8_group' if hasattr(cache, 'group_size') else 'int8_head') if cache.quantized else 'fp32'
    if cache.dtype != torch.float32 or state['format'] != fmt or state.get('group_size') != getattr(cache, 'group_size', None):
        raise ValueError('incompatible PD storage format or group size')
    expected_kv = set(runner.cache.full_layers)
    layer_types = getattr(runner.model.config, "layer_types", ())
    expected_linear = {index for index, kind in enumerate(layer_types) if kind == "linear_attention"}
    if set(state["kv"]) != expected_kv:
        raise ValueError("PD state full-attention layer set does not match")
    if set(state["linear"]) != expected_linear:
        raise ValueError("PD state linear layer set does not match")
    for layer, (keys, values) in state["kv"].items():
        if keys.shape != values.shape or keys.ndim != 3 or keys.shape[0] != prompt_len:
            raise ValueError("PD state KV shape does not match the reserved prompt")
        if keys.shape[1:] != (runner.cache.keys.shape[2], runner.cache.keys.shape[3]):
            raise ValueError("PD state KV head layout does not match")
        if cache.quantized:
            expected = (prompt_len, *cache.key_scales.shape[2:])
            if len(state['scales'][layer]) != 2 or any(t.shape != expected for t in state['scales'][layer]):
                raise ValueError('PD scale shape mismatch')
    config = runner.model.config
    channels = (2 * config.linear_num_key_heads * config.linear_key_head_dim
                + config.linear_num_value_heads * config.linear_value_head_dim)
    history_shape = (channels, config.linear_conv_kernel_dim - 1)
    recurrent_shape = (config.linear_num_value_heads, config.linear_key_head_dim,
                       config.linear_value_head_dim)
    for layer, (history, recurrent) in state["linear"].items():
        if history.shape != history_shape or recurrent.shape != recurrent_shape:
            raise ValueError("PD state linear shape does not match the receiver")
    first_token = state.get("first_token")
    eos = state.get("eos_token_id")
    if (type(first_token) is not int or not 0 <= first_token < config.vocab_size
            or state.get("output_ids") != [first_token]
            or type(state.get("max_new_tokens")) is not int or state["max_new_tokens"] < 1
            or (eos is not None and (type(eos) is not int or not 0 <= eos < config.vocab_size))):
        raise ValueError("PD state token metadata is inconsistent")
    index = torch.tensor(list(slots[:prompt_len]), dtype=torch.long, device=runner.device)
    with torch.no_grad():
        for layer, (keys, values) in state["kv"].items():
            storage = runner.cache.full_layers[layer]
            runner.cache.keys[storage].index_copy_(0, index, keys.to(runner.device))
            runner.cache.values[storage].index_copy_(0, index, values.to(runner.device))
            if cache.quantized:
                for target, tensor in zip((cache.key_scales, cache.value_scales), state['scales'][layer]):
                    target[storage].index_copy_(0, index, tensor.to(runner.device))
        for layer, (history, recurrent) in state["linear"].items():
            runner.cache.linear_states[(request_id, layer)] = (
                history.to(runner.device).clone(), recurrent.to(runner.device).clone())
    runner._prefixes[request_id] = PrefixState(tuple(slots[:prompt_len]), True)
    return dict(prompt_len=prompt_len, nbytes=state["nbytes"], tensors=state["tensors"])
