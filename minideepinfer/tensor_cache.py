"""Reference tensor storage addressed by the engine's logical token slots."""

import torch


class TensorKVCache:
    def __init__(self, config, capacity, device, dtype, quantize=False):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("cache capacity must be a positive integer")
        if type(quantize) is not bool:
            raise ValueError("quantize must be a boolean")
        self.capacity = capacity
        self.dtype = dtype
        self.quantized = quantize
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
        # RoPE has already been applied to keys; values are unrotated.
        if not self.quantized:
            self.keys[layer].index_copy_(0, slots, keys)
            self.values[layer].index_copy_(0, slots, values)
            return
        key_scale = keys.detach().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
        value_scale = values.detach().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
        self.keys[layer].index_copy_(0, slots, (keys / key_scale).round().clamp(-127, 127).to(torch.int8))
        self.values[layer].index_copy_(0, slots, (values / value_scale).round().clamp(-127, 127).to(torch.int8))
        self.key_scales[layer].index_copy_(0, slots, key_scale.squeeze(-1).float())
        self.value_scales[layer].index_copy_(0, slots, value_scale.squeeze(-1).float())

    def read(self, layer, slots):
        # Gather is intentionally explicit. This is not a paged attention kernel.
        if not self.quantized:
            return (self.keys[layer].index_select(0, slots),
                    self.values[layer].index_select(0, slots))
        keys = self.keys[layer].index_select(0, slots).to(self.dtype)
        values = self.values[layer].index_select(0, slots).to(self.dtype)
        keys = (keys * self.key_scales[layer].index_select(0, slots).unsqueeze(-1)).to(self.dtype)
        values = (values * self.value_scales[layer].index_select(0, slots).unsqueeze(-1)).to(self.dtype)
        return keys, values

    def memory_bytes(self):
        tensors = [self.keys, self.values]
        if self.quantized:
            tensors += [self.key_scales, self.value_scales]
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)
