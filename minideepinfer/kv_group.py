"""Group-wise INT8 storage for full-attention KV, used by the long-context sweep."""

import torch

from .hybrid_cache import HybridCache


class GroupQuantizedCache(HybridCache):
    """Token-addressed KV plus request-owned Qwen3.5 recurrent state.

    K/V use symmetric INT8 with one FP32 scale per (token, head, group).
    Linear-attention convolution/recurrent state stays FP32.
    """

    def __init__(self, config, capacity, device, dtype, group_size=32):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("cache capacity must be a positive integer")
        if type(group_size) is not int or group_size < 1 or config.head_dim % group_size:
            raise ValueError("group_size must divide head_dim")
        self.capacity = capacity
        self.quantized = True
        self.dtype = dtype
        self.group_size = group_size
        self.groups = config.head_dim // group_size
        types = config.layer_types
        self.full_layers = {layer: index for index, layer in enumerate(
            i for i, kind in enumerate(types) if kind == "full_attention")}
        layers, heads = len(self.full_layers), config.num_key_value_heads
        self.keys = torch.empty((layers, capacity, heads, config.head_dim), device=device, dtype=torch.int8)
        self.values = torch.empty_like(self.keys)
        scale_shape = (layers, capacity, heads, self.groups)
        self.key_scales = torch.empty(scale_shape, device=device, dtype=torch.float32)
        self.value_scales = torch.empty_like(self.key_scales)
        self.linear_states = {}
        self.stats = dict(write_calls=0, read_calls=0, write_ms=0.0, read_ms=0.0,
                          quantize_ms=0.0, dequantize_ms=0.0)

    def _quantize(self, tensor):
        grouped = tensor.detach().reshape(tensor.shape[0], tensor.shape[1], self.groups, self.group_size)
        scale = grouped.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
        quant = (grouped / scale).round().clamp(-127, 127).to(torch.int8)
        return quant.reshape(tensor.shape), scale.squeeze(-1).float()

    def write(self, layer, slots, keys, values):
        from time import perf_counter_ns
        started = perf_counter_ns()
        quant_started = perf_counter_ns()
        storage = self.full_layers[layer]
        qk, ks = self._quantize(keys)
        qv, vs = self._quantize(values)
        self.stats['quantize_ms'] += (perf_counter_ns() - quant_started) / 1e6
        self.keys[storage].index_copy_(0, slots, qk)
        self.values[storage].index_copy_(0, slots, qv)
        self.key_scales[storage].index_copy_(0, slots, ks)
        self.value_scales[storage].index_copy_(0, slots, vs)
        self.stats['write_calls'] += 1
        self.stats['write_ms'] += (perf_counter_ns() - started) / 1e6

    def read(self, layer, slots):
        from time import perf_counter_ns
        started = perf_counter_ns()
        storage = self.full_layers[layer]
        dequant_started = perf_counter_ns()
        keys = self.keys[storage].index_select(0, slots).to(self.dtype)
        values = self.values[storage].index_select(0, slots).to(self.dtype)
        key_scale = self.key_scales[storage].index_select(0, slots)
        value_scale = self.value_scales[storage].index_select(0, slots)
        shape = (keys.shape[0], keys.shape[1], self.groups, self.group_size)
        keys = (keys.reshape(shape) * key_scale.unsqueeze(-1)).reshape(keys.shape).to(self.dtype)
        values = (values.reshape(shape) * value_scale.unsqueeze(-1)).reshape(values.shape).to(self.dtype)
        self.stats['dequantize_ms'] += (perf_counter_ns() - dequant_started) / 1e6
        self.stats['read_calls'] += 1
        self.stats['read_ms'] += (perf_counter_ns() - started) / 1e6
        return keys, values

    def release(self, request_id):
        for key in [key for key in self.linear_states if key[0] == request_id]:
            del self.linear_states[key]

    def memory_bytes(self):
        tensors = [self.keys, self.values, self.key_scales, self.value_scales]
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    def stats_snapshot(self):
        return dict(self.stats)
