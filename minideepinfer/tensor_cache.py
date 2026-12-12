"""Reference tensor storage addressed by the engine's logical token slots."""

import torch
from time import perf_counter_ns


class TensorKVCache:
    def __init__(self, config, capacity, device, dtype, quantize=False):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("cache capacity must be a positive integer")
        if type(quantize) is not bool:
            raise ValueError("quantize must be a boolean")
        self.capacity = capacity
        self.dtype = dtype
        self.quantized = quantize
        self.stats = dict(write_calls=0, read_calls=0, write_ms=0.0, read_ms=0.0,
                          quantize_ms=0.0, dequantize_ms=0.0)
        heads = config.num_key_value_heads
        shape = (config.num_hidden_layers, capacity, heads, config.head_dim)
        if quantize:
            # Symmetric per-token, per-head INT8 storage. Scales stay FP32 and
            # add 4 bytes per head-row, so the full-attention KV is ~4x smaller.
            self.keys = torch.empty(shape, device=device, dtype=torch.int8)
            self.values = torch.empty_like(self.keys)
            scale_shape = (config.num_hidden_layers, capacity, heads)
            self.key_scales = torch.empty(scale_shape, device=device, dtype=torch.float32)
            self.value_scales = torch.empty_like(self.key_scales)
        else:
            self.keys = torch.empty(shape, device=device, dtype=dtype)
            self.values = torch.empty_like(self.keys)

    def write(self, layer, slots, keys, values):
        started = perf_counter_ns()
        # RoPE has already been applied to keys; values are unrotated.
        if not self.quantized:
            self.keys[layer].index_copy_(0, slots, keys)
            self.values[layer].index_copy_(0, slots, values)
            self.stats['write_calls'] += 1
            self.stats['write_ms'] += (perf_counter_ns() - started) / 1e6
            return
        quant_started = perf_counter_ns()
        key_scale = keys.detach().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
        value_scale = values.detach().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
        self.keys[layer].index_copy_(0, slots, (keys / key_scale).round().clamp(-127, 127).to(torch.int8))
        self.values[layer].index_copy_(0, slots, (values / value_scale).round().clamp(-127, 127).to(torch.int8))
        self.key_scales[layer].index_copy_(0, slots, key_scale.squeeze(-1).float())
        self.value_scales[layer].index_copy_(0, slots, value_scale.squeeze(-1).float())
        self.stats['quantize_ms'] += (perf_counter_ns() - quant_started) / 1e6
        self.stats['write_calls'] += 1
        self.stats['write_ms'] += (perf_counter_ns() - started) / 1e6

    def read(self, layer, slots):
        started = perf_counter_ns()
        # Gather is intentionally explicit. This is not a paged attention kernel.
        if not self.quantized:
            result = (self.keys[layer].index_select(0, slots),
                      self.values[layer].index_select(0, slots))
            self.stats['read_calls'] += 1
            self.stats['read_ms'] += (perf_counter_ns() - started) / 1e6
            return result
        dequant_started = perf_counter_ns()
        keys = self.keys[layer].index_select(0, slots).to(self.dtype)
        values = self.values[layer].index_select(0, slots).to(self.dtype)
        keys = (keys * self.key_scales[layer].index_select(0, slots).unsqueeze(-1)).to(self.dtype)
        values = (values * self.value_scales[layer].index_select(0, slots).unsqueeze(-1)).to(self.dtype)
        self.stats['dequantize_ms'] += (perf_counter_ns() - dequant_started) / 1e6
        self.stats['read_calls'] += 1
        self.stats['read_ms'] += (perf_counter_ns() - started) / 1e6
        return keys, values

    def stats_snapshot(self):
        return dict(self.stats)

    def memory_bytes(self):
        tensors = [self.keys, self.values]
        if self.quantized:
            tensors += [self.key_scales, self.value_scales]
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)
