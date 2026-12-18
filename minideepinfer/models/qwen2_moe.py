"""Single-device Qwen1.5-MoE with the original per-expert safetensors layout."""

from dataclasses import dataclass, replace

import torch
from torch import nn

from .qwen2 import MLP, Qwen2Config, Qwen2ForCausalLM


@dataclass(frozen=True, kw_only=True)
class Qwen2MoeConfig(Qwen2Config):
    model_type = "qwen2_moe"
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool = False

    def __post_init__(self):
        super().__post_init__()
        sizes = (self.num_experts, self.num_experts_per_tok, self.moe_intermediate_size,
                 self.shared_expert_intermediate_size)
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("MoE dimensions must be positive integers")
        if self.num_experts_per_tok > self.num_experts or type(self.norm_topk_prob) is not bool:
            raise ValueError("invalid MoE routing configuration")

    @classmethod
    def from_dict(cls, data):
        if data.get("decoder_sparse_step", 1) != 1 or data.get("mlp_only_layers"):
            raise ValueError("expected a sparse MLP in every decoder layer")
        return super().from_dict(data)


class SparseMLP(nn.Module):
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.normalize = config.norm_topk_prob
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False, device=device, dtype=dtype)
        expert = replace(config, intermediate_size=config.moe_intermediate_size)
        shared = replace(config, intermediate_size=config.shared_expert_intermediate_size)
        self.experts = nn.ModuleList(MLP(expert, device, dtype) for _ in range(config.num_experts))
        self.shared_expert = MLP(shared, device, dtype)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False, device=device, dtype=dtype)

    def route(self, x):
        probabilities = self.gate(x).softmax(dim=-1, dtype=torch.float32)
        weights, experts = probabilities.topk(self.top_k, dim=-1)
        if self.normalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return experts, weights.to(x.dtype)

    def forward(self, x):
        # Packed token rows. Group assignments once, preserving their original
        # token/top-k slots so the reduction never needs an atomic scatter-add.
        experts, weights = self.route(x)
        ids, order = experts.flatten().sort()
        active, counts = ids.unique_consecutive(return_counts=True)
        plan = torch.stack((active, counts), dim=1).tolist()
        grouped = x.index_select(0, order // self.top_k)
        routed = torch.empty_like(grouped)
        start = 0
        for expert_id, count in plan:
            end = start + count
            routed[start:end] = self.experts[expert_id](grouped[start:end])
            start = end
        outputs = routed.index_select(0, order.argsort()).view(x.size(0), self.top_k, x.size(1))
        shared = self.shared_expert(x) * self.shared_expert_gate(x).sigmoid()
        return (outputs * weights.unsqueeze(-1)).sum(dim=1) + shared


class Qwen2MoeForCausalLM(Qwen2ForCausalLM):
    config_cls = Qwen2MoeConfig
    mlp_cls = SparseMLP
