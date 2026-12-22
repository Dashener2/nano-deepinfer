"""Single-device Qwen1.5-MoE with the original per-expert safetensors layout."""

from dataclasses import dataclass, replace
from collections import Counter
import hashlib
import json
import os
import time

import torch
import torch.distributed as dist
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
        if hasattr(self, 'benchmark_calls'):
            self.benchmark_calls.update(dict(plan))
        grouped = x.index_select(0, order // self.top_k)
        routed = torch.empty_like(grouped)
        start = 0
        for expert_id, count in plan:
            end = start + count
            routed[start:end] = self.experts[expert_id](grouped[start:end])
            start = end
        outputs = routed.index_select(0, order.argsort()).view(x.size(0), self.top_k, x.size(1))
        if hasattr(self, 'observe_routes'):
            self.observe_routes(experts, weights, outputs)
        shared = self.shared_expert(x) * self.shared_expert_gate(x).sigmoid()
        return (outputs * weights.unsqueeze(-1)).sum(dim=1) + shared


class Qwen2MoeForCausalLM(Qwen2ForCausalLM):
    config_cls = Qwen2MoeConfig
    mlp_cls = SparseMLP


class ExpertParallelSparseMLP(SparseMLP):
    def __init__(self, config, device=None, dtype=None, *, rank, world_size, group=None, layer_index=None, placement=None, route_policy="fixed"):
        if world_size < 1 or not 0 <= rank < world_size or config.num_experts % world_size:
            raise ValueError("routed experts must divide across EP ranks")
        nn.Module.__init__(self)
        self.top_k = config.num_experts_per_tok
        self.normalize = config.norm_topk_prob
        self.rank = rank
        self.world_size = world_size
        self.group = group
        self.layer_index = layer_index
        self.route_policy = route_policy
        self.experts_per_rank = config.num_experts // world_size
        if route_policy not in ('fixed', 'round_robin', 'static_local'):
            raise ValueError('unknown replica policy')
        if placement is not None and set(placement) != {str(i) for i in range(config.num_hidden_layers)}:
            raise ValueError('incomplete or unexpected layer mapping')
        layer_placement = (placement or {}).get(str(layer_index), ({} if placement else None))
        if layer_placement is None:
            layer_placement = {str(expert): (expert // self.experts_per_rank,)
                              for expert in range(config.num_experts)}
        if set(layer_placement) != {str(i) for i in range(config.num_experts)}:
            raise ValueError('incomplete or unexpected expert mapping')
        for key, targets in layer_placement.items():
            if (not isinstance(targets, (list, tuple)) or not targets
                    or any(type(r) is not int or not 0 <= r < world_size for r in targets)
                    or targets[0] != int(key) // self.experts_per_rank or len(set(targets)) != len(targets)):
                raise ValueError('invalid primary or replica mapping')
        self.expert_targets = {int(expert): tuple(int(rank) for rank in ranks)
                              for expert, ranks in layer_placement.items()}
        self.local_expert_ids = tuple(expert for expert, ranks in self.expert_targets.items()
                                      if rank in ranks)
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False, device=device, dtype=dtype)
        expert = replace(config, intermediate_size=config.moe_intermediate_size)
        shared = replace(config, intermediate_size=config.shared_expert_intermediate_size)
        self.experts = nn.ModuleDict({
            str(expert_id): MLP(expert, device, dtype) for expert_id in self.local_expert_ids
        })
        self.shared_expert = MLP(shared, device, dtype)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False, device=device, dtype=dtype)
        self.ep_calls = {}
        self.ep_sends = [0] * world_size
        self.ep_receives = [0] * world_size
        self.ep_payload_bytes = 0
        self.ep_metadata_bytes = 0
        self.ep_layer_calls = 0
        self.profile_stage = os.getenv("QWEN15_EP_STAGE_TIMING") == "1"
        self.profile_sync = os.getenv("QWEN15_EP_STAGE_SYNC") == "1"
        self.compact_metadata = os.getenv("QWEN15_EP_COMPACT_METADATA") == "1"
        self.expert_mask_cache = os.getenv("QWEN15_EP_EXPERT_MASK") == "1"
        self.ep_stages_ns = {}
        self.ep_route_counts = {}
        self.round_robin_state = {}
        # Preserve the source batch's GEMM shape. Pooling sources can change
        # BF16 rounding and flip greedy predictions at near ties.
        self.split_sources = True
        self.replicated = [e for e in sorted(self.expert_targets) if len(self.expert_targets[e]) > 1]
        self.replica_hits = Counter()
        self.vector = os.getenv('QWEN15_EP_VECTOR') == '1'
        self.grouped = os.getenv('QWEN15_EP_SEGMENTS') == '1'
        self.gmm = os.getenv('QWEN15_EP_GMM') == '1'
        self.wire = os.getenv('QWEN15_EP_WIRE') == '1'
        self.hits = Counter()
        self.route_tables = {}

    def device_destinations(self, ids):
        key = (ids.device, self.route_policy)
        if key not in self.route_tables:
            targets = [self.expert_targets[i] for i in range(len(self.expert_targets))]
            local = self.route_policy == 'static_local'
            primary = [self.rank if local and self.rank in t else t[0] for t in targets]
            self.route_tables[key] = torch.tensor(primary, dtype=torch.int32, device=ids.device)
        owner = self.route_tables[key].index_select(0, ids)
        totals = []
        if self.route_policy == 'round_robin':
            for expert in self.replicated:
                targets = self.expert_targets[expert]
                mask = ids == expert
                cursor = self.round_robin_state.get(expert, 0)
                ordinal = mask.cumsum(0, dtype=torch.int32) + cursor - 1
                count = mask.sum(dtype=torch.int32)
                self.round_robin_state[expert] = (count + cursor) % len(targets)
                totals.append(count)
                for j, target in enumerate(targets[1:], 1):
                    owner = owner.masked_fill(mask & (ordinal % len(targets) == j), target)
        return owner, totals

    def device_pack(self, x, ids):
        owner, totals = self.device_destinations(ids)
        # Include the original slot as the tie-breaker, even on unstable sorts.
        slots = torch.arange(ids.numel(), device=x.device, dtype=torch.int32)
        if ids.numel() * self.world_size > 2**24:
            raise ValueError('dispatch key exceeds exact float32 index range')
        order = (owner * ids.numel() + slots).float().argsort()
        token = order // self.top_k
        payload = x.index_select(0, token)
        source = torch.full_like(order, self.rank)
        fields = (token, order % self.top_k, ids.index_select(0, order))
        meta = torch.stack((*fields, source) if self.compact_metadata else (source, *fields), dim=1).float()
        counts = torch.stack([(owner == r).sum(dtype=torch.int32) for r in range(self.world_size)] + totals).float()
        self.hits['vector'] += 1
        if hasattr(self, 'audit_dispatch'):
            self.audit_dispatch(ids, owner, counts, order)
        if self.replicated and os.getenv('QWEN15_EP_AUDIT_HITS') == '1':
            for expert,rank in zip(ids.tolist(),owner.tolist()):
                if expert in self.replicated:
                    self.replica_hits[f'{expert}/{rank}'] += 1
        return payload, meta, counts

    def destination(self, expert):
        targets = self.expert_targets[expert]
        dest = targets[0]
        if len(targets) > 1:
            if self.route_policy == 'static_local' and self.rank in targets:
                dest = self.rank
            elif self.route_policy == 'round_robin':
                cursor = self.round_robin_state.get(expert, 0)
                dest = targets[cursor % len(targets)]
                self.round_robin_state[expert] = cursor + 1
            self.replica_hits[f'{expert}/{dest}'] += 1
        return dest

    @staticmethod
    def gmm_eligible(sizes):
        return 8 <= len(sizes) <= 128 and all(0 < n <= 64 for n in sizes)

    def run_groups(self, parts, layers):
        if self.gmm and parts[0].device.type == 'npu' and parts[0].dtype == torch.bfloat16 and self.gmm_eligible([len(x) for x in parts]):
            import torch_npu
            def mm(xs, name):
                weights = [getattr(e,name).weight.t() for e in layers]
                self.hits['gmm'] += 1
                return torch_npu.npu_grouped_matmul(xs, weights, split_item=0, group_type=-1)
            gate, up = mm(parts,'gate_proj'), mm(parts,'up_proj')
            return mm([nn.functional.silu(a)*b for a,b in zip(gate,up)], 'down_proj')
        if self.gmm:
            self.hits['fallback_shape_or_device'] += 1
        return [expert(x) for expert,x in zip(layers,parts)]

    def segments(self, received, expert_ids, sources, original_sizes):
        self.hits['segments'] += 1
        if not len(received):
            return received
        # A single host copy supplies all boundaries. Sort on the composite
        # key so no GEMM includes rows from different source ranks.
        width = len(self.expert_targets)
        keys = sources * width + expert_ids
        order = keys.float().argsort(stable=True)
        counts = torch.bincount(keys.cpu(), minlength=width*self.world_size)
        if counts.numel() != width*self.world_size:
            raise ValueError('invalid received source/expert')
        groups = [(key//width,key%width,n) for key,n in enumerate(counts.tolist()) if n]
        packed = received.index_select(0,order)
        parts, layers = [], []
        for (src,e,n), part in zip(groups,packed.split([g[2] for g in groups])):
            if str(e) not in self.experts:
                raise ValueError('received nonlocal expert')
            size = original_sizes[e][src] if e in original_sizes else n
            if size < n:
                raise ValueError('invalid source expert count')
            self.ep_calls[str(e)] = self.ep_calls.get(str(e),0) + n
            self.hits['groups'] += 1
            self.hits['rows'] += n
            self.hits['padding'] += size-n
            padded = nn.functional.pad(part,(0,0,0,size-n)) if size>n else part
            parts.append(padded)
            layers.append(self.experts[str(e)])
        values = self.run_groups(parts,layers)
        parts = [v[:n] if len(v)>n else v for v,(_,_,n) in zip(values,groups)]
        out = torch.empty_like(received)
        out.index_copy_(0,order,torch.cat(parts))
        return out

    def _stage_start(self):
        if not self.profile_stage:
            return None
        npu = getattr(torch, "npu", None)
        if self.profile_sync and npu is not None:
            if npu.is_available() and self.gate.weight.device.type == "npu":
                npu.synchronize(self.gate.weight.device)
        return time.perf_counter_ns()

    def _stage_end(self, name, started):
        if started is None:
            return
        if self.profile_sync and hasattr(torch, "npu") and torch.npu.is_available() and self.gate.weight.device.type == "npu":
            torch.npu.synchronize(self.gate.weight.device)
        self.ep_stages_ns[name] = self.ep_stages_ns.get(name, 0) + time.perf_counter_ns() - started

    def legacy_pack(self, x, flat_experts):
        count = x.size(0)
        flat_x = x.repeat_interleave(self.top_k, dim=0)
        slots = torch.arange(count * self.top_k, device=x.device)
        token_ids = slots // self.top_k
        positions = slots % self.top_k
        expert_values = flat_experts.detach().cpu().tolist()
        destinations = [self.destination(e) for e in expert_values]
        owner = torch.tensor(destinations, dtype=torch.long, device=x.device)
        payload_parts, meta_parts, sends = [], [], []
        if self.compact_metadata and count:
            order = torch.argsort(owner, stable=True)
            flat_x = flat_x.index_select(0, order)
            flat_experts = flat_experts.index_select(0, order)
            token_ids = token_ids.index_select(0, order)
            positions = positions.index_select(0, order)
            owner = owner.index_select(0, order)
        for destination in range(self.world_size):
            mask = owner == destination
            amount = int(mask.sum().item())
            sends.append(amount)
            if amount:
                payload_parts.append(flat_x[mask])
                if self.compact_metadata:
                    meta_parts.append(torch.stack((
                        token_ids[mask].float(), positions[mask].float(),
                        flat_experts[mask].float(),
                        torch.full((amount,), float(self.rank), dtype=torch.float32, device=x.device)), dim=1))
                else:
                    meta_parts.append(torch.stack((
                        torch.full((amount,), float(self.rank), dtype=torch.float32, device=x.device),
                        token_ids[mask].float(), positions[mask].float(),
                        flat_experts[mask].float()), dim=1))
            else:
                payload_parts.append(torch.empty((0, x.shape[1]), dtype=x.dtype, device=x.device))
                meta_parts.append(torch.empty((0, 4), dtype=torch.float32, device=x.device))
        payload = torch.cat(payload_parts, dim=0)
        meta = torch.cat(meta_parts, dim=0)
        return payload, meta, sends, expert_values

    def transfer(self, meta, payload, sends, receives):
        from ..moe_collective import exchange, exchange_rows
        if self.wire:
            self.hits['wire'] += 1
            return exchange_rows(meta,payload,sends,receives,self.group)
        return exchange(meta,sends,receives,self.group), exchange(payload,sends,receives,self.group)

    def forward(self, x):
        if x.size(0)*self.top_k > 2**24:
            raise ValueError('dispatch slot exceeds float32 exact range')

        total_started = self._stage_start()
        route_started = self._stage_start()
        count = x.size(0)
        if count:
            experts, weights = self.route(x)
        else:
            experts = torch.empty((0, self.top_k), dtype=torch.long, device=x.device)
            weights = torch.empty((0, self.top_k), dtype=x.dtype, device=x.device)
        self._stage_end("router", route_started)
        flat_experts = experts.reshape(-1)
        if os.getenv("QWEN15_EP_ROUTE_ANALYSIS") == "1":
            for expert_id in flat_experts.detach().cpu().tolist():
                key = str(int(expert_id))
                self.ep_route_counts[key] = self.ep_route_counts.get(key, 0) + 1
        pack_started = self._stage_start()
        if self.vector:
            payload, meta, counts = self.device_pack(x, flat_experts)
            if not (self.grouped or self.gmm):
                sends = list(map(int, counts[:self.world_size].tolist()))
        else:
            payload, meta, sends, expert_values = self.legacy_pack(x, flat_experts)
        self._stage_end("pack", pack_started)
        count_started = self._stage_start()
        # A rotating expert may receive only part of the source's logical batch.
        # Include its original row count so padding preserves the GEMM shape.
        rotating = self.replicated if self.route_policy == 'round_robin' else []
        if not self.vector:
            counts = torch.tensor(sends + [expert_values.count(e) for e in rotating], dtype=torch.float32, device=x.device)
        # CPU Gloo writes these tensors on a worker outside inference mode.
        with torch.inference_mode(torch.is_inference_mode_enabled() and x.device.type != "cpu"):
            gathered = [torch.empty_like(counts) for _ in range(self.world_size)]
        dist.all_gather(gathered, counts, group=self.group)
        if self.grouped or self.gmm:
            matrix = torch.stack(gathered).int().tolist()
            sends = matrix[self.rank][:self.world_size]
            receives = [row[self.rank] for row in matrix]
            original_sizes = {e:[row[self.world_size+j] for row in matrix] for j,e in enumerate(rotating)}
        else:
            receives = [int(gathered[source][self.rank].item()) for source in range(self.world_size)]
            original_sizes = {e: [int(row[self.world_size+j].item()) for row in gathered]
                              for j,e in enumerate(rotating)}
        self._stage_end("count_exchange", count_started)
        for destination in range(self.world_size):
            self.ep_sends[destination] += sends[destination]
            self.ep_receives[destination] += receives[destination]
        self.ep_payload_bytes += sum(sends) * x.shape[1] * x.element_size() * 2
        self.ep_metadata_bytes += sum(sends) * 4 * 4 * 2
        self.ep_layer_calls += 1
        dispatch_started = self._stage_start()
        received_meta, received = self.transfer(meta,payload,sends,receives)
        self._stage_end("dispatch", dispatch_started)
        if self.compact_metadata:
            received_experts = received_meta[:, 2].long()
            received_source = received_meta[:, 3].long()
        else:
            received_experts = received_meta[:, 3].long()
            received_source = received_meta[:, 0].long()
        expert_started = self._stage_start()
        if self.grouped or self.gmm:
            executed = self.segments(received, received_experts, received_source, original_sizes)
        else:
            executed = self.legacy_experts(received, received_experts, received_source, original_sizes)
        self._stage_end('expert', expert_started)
        return self.combine(x, experts, weights, payload, meta, received_meta, executed,
                            receives, sends, total_started)

    def legacy_experts(self, received, received_experts, received_source, original_sizes):
        if received_experts.numel():
            if any(self.rank not in self.expert_targets.get(int(expert), ())
                   for expert in set(received_experts.tolist())):
                raise ValueError(f"received token for a nonlocal expert rank={self.rank} layer={self.layer_index} experts={sorted(set(received_experts.tolist()))} local={self.local_expert_ids} targets={self.expert_targets}")
        executed = torch.empty_like(received)
        expert_positions = {}
        if self.expert_mask_cache:
            for expert_id in sorted(set(received_experts.tolist())):
                expert_positions[expert_id] = (received_experts == expert_id).nonzero(as_tuple=False).squeeze(1)
        for expert_id in sorted(set(received_experts.tolist())):
            positions = expert_positions.get(expert_id) if self.expert_mask_cache else (received_experts == expert_id).nonzero(as_tuple=False).squeeze(1)
            self.ep_calls[str(expert_id)] = self.ep_calls.get(str(expert_id), 0) + int(positions.numel())
            values = received.index_select(0, positions).contiguous()
            expert = self.experts[str(expert_id)]
            if self.split_sources:
                sources = received_source.index_select(0, positions)
                sizes = [int((sources == r).sum()) for r in range(self.world_size)]
                parts = []
                for part, size in zip(values.split(sizes), original_sizes.get(expert_id, sizes)):
                    if not len(part):
                        continue
                    if size < len(part):
                        raise ValueError('invalid source expert count')
                    padded = nn.functional.pad(part, (0, 0, 0, size-len(part))) if size > len(part) else part
                    parts.append(expert(padded)[:len(part)])
                output = torch.cat(parts)
                if hasattr(self, 'check_shape'):
                    self.check_shape(expert_id, expert, values, output, sizes)
            else:
                output = expert(values)
            executed.index_copy_(0, positions, output)
        return executed

    def combine(self, x, experts, weights, payload, meta, received_meta, executed,
                receives, sends, total_started):
        count = len(x)
        return_started = self._stage_start()
        returned_meta, returned = self.transfer(received_meta,executed,receives,sends)
        self._stage_end("return", return_started)
        expected_slots = count * self.top_k
        if returned_meta.shape[0] != expected_slots:
            raise ValueError("expert return count mismatch")
        if not torch.equal(returned_meta, meta):
            raise ValueError('corrupt returned source/token/slot/expert metadata')
        if self.compact_metadata:
            return_source = returned_meta[:, 3].long()
            return_token = returned_meta[:, 0].long()
            return_position = returned_meta[:, 1].long()
        else:
            return_source = returned_meta[:, 0].long()
            return_token = returned_meta[:, 1].long()
            return_position = returned_meta[:, 2].long()
        return_slots = return_token * self.top_k + return_position
        if return_slots.numel():
            if bool(((return_slots < 0) | (return_slots >= expected_slots)).any().item()):
                raise ValueError("invalid returned token/slot metadata")
            if torch.unique(return_slots).numel() != expected_slots:
                raise ValueError("duplicate returned token/slot metadata")
            if not torch.equal(return_source, torch.full_like(return_slots, self.rank)):
                raise ValueError("returned token to a different source rank")
        combine_started = self._stage_start()
        flat_output = torch.empty_like(payload)
        if return_slots.numel():
            flat_output.index_copy_(0, return_slots, returned)
        if not count:
            self._stage_end("combine", combine_started)
            self._stage_end("total", total_started)
            return x.new_empty(x.shape)
        outputs = flat_output.view(count, self.top_k, x.shape[1])
        if hasattr(self, 'observe_routes'):
            self.observe_routes(experts, weights, outputs)
        shared = self.shared_expert(x) * self.shared_expert_gate(x).sigmoid()
        result = (outputs * weights.unsqueeze(-1)).sum(dim=1) + shared
        self._stage_end("combine", combine_started)
        self._stage_end("total", total_started)
        return result


class Qwen2MoeEPForCausalLM(Qwen2MoeForCausalLM):
    mlp_cls = ExpertParallelSparseMLP

    @classmethod
    def from_pretrained_ep(cls, directory, device, dtype, rank, world_size=2, group=None, placement=None, route_policy="fixed"):
        from pathlib import Path
        import json
        import re
        from safetensors import safe_open

        root = Path(directory).resolve()
        config = cls.config_cls.from_dict(json.loads((root / "config.json").read_text(encoding="utf-8")))
        protocol = int(os.getenv('QWEN15_EP_WIRE') == '1')
        identity = hashlib.sha256(json.dumps([route_policy, placement, protocol,
            os.getenv('QWEN15_EP_COMPACT_METADATA') == '1'], sort_keys=True).encode()).digest()
        if dist.is_initialized():
            digest = torch.tensor(list(identity), dtype=torch.float32, device=device)
            peers = [torch.empty_like(digest) for _ in range(world_size)]
            dist.all_gather(peers, digest, group=group)
            if any(not torch.equal(peer, digest) for peer in peers):
                raise ValueError('EP placement or policy mismatch across ranks')
        model = cls(config, device="meta", dtype=dtype, mlp_kwargs={
            "rank": rank, "world_size": world_size, "group": group,
            "placement": placement, "route_policy": route_policy,
        })
        model.to_empty(device=device)
        params = dict(model.named_parameters())
        if any(parameter.device.type == "meta" for parameter in params.values()):
            raise ValueError("EP model still has meta parameters after materialization")
        index = root / "model.safetensors.index.json"
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        filenames = sorted(set(weight_map.values()))
        paths = [(root / name).resolve() for name in filenames]
        if any(not path.is_relative_to(root) for path in paths):
            raise ValueError("checkpoint index points outside the model directory")
        expert_pattern = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.")
        def is_local_expert(name):
            match = expert_pattern.match(name)
            if not match:
                return False
            layer, expert = match.groups()
            layer_placement = (placement or {}).get(str(layer))
            if layer_placement is None:
                return rank == int(expert) // (config.num_experts // world_size)
            return rank in tuple(int(item) for item in layer_placement.get(str(expert), ()))
        loaded, skipped = set(), 0
        with torch.no_grad():
            for path in paths:
                with safe_open(path, framework="pt", device="cpu") as shard:
                    for name in shard.keys():
                        match = expert_pattern.match(name)
                        if name not in params:
                            if match and not is_local_expert(name):
                                skipped += 1
                                continue
                            raise ValueError(f"unexpected checkpoint parameter: {name}")
                        if name in loaded:
                            raise ValueError(f"duplicate checkpoint parameter: {name}")
                        if weight_map.get(name) is None or (root / weight_map[name]).resolve() != path:
                            raise ValueError(f"parameter is in the wrong shard: {name}")
                        value = shard.get_tensor(name)
                        if value.shape != params[name].shape:
                            raise ValueError(f"shape mismatch for {name}: {tuple(value.shape)}")
                        params[name].copy_(value)
                        loaded.add(name)
        if loaded != set(params):
            raise ValueError(f"missing checkpoint parameters: {sorted(set(params) - loaded)}")
        model.eval()
        info = {
            'mapping_sha256': identity.hex(), 'policy': route_policy, 'wire_version': protocol,
            "rank": rank,
            "world_size": world_size,
            "local_expert_ids": sorted({expert for layer in model.model.layers
                                       for expert in layer.mlp.local_expert_ids}),
            "experts_per_layer": {
                str(layer): len(model.model.layers[layer].mlp.local_expert_ids)
                for layer in range(config.num_hidden_layers)
            },
            "expert_ids_per_layer": {
                str(layer): list(model.model.layers[layer].mlp.local_expert_ids)
                for layer in range(config.num_hidden_layers)
            },
            "weight_bytes": sum(p.numel() * p.element_size() for p in params.values()),
            "expert_weight_bytes": sum(
                p.numel() * p.element_size()
                for name, p in params.items() if ".mlp.experts." in name
            ),
            "skipped_nonlocal_expert_tensors": skipped,
            "loaded_tensor_count": len(loaded),
        }
        return model, info

    def reset_ep_stats(self):
        for layer in self.model.layers:
            mlp = layer.mlp
            mlp.ep_calls = {}
            mlp.ep_sends = [0] * mlp.world_size
            mlp.ep_receives = [0] * mlp.world_size
            mlp.ep_payload_bytes = 0
            mlp.ep_metadata_bytes = 0
            mlp.ep_layer_calls = 0
            mlp.ep_stages_ns = {}
            mlp.ep_route_counts = {}
            mlp.round_robin_state = {}
            mlp.replica_hits.clear()
            mlp.hits.clear()

    def ep_stats(self):
        calls, sends, receives = {}, [0] * 2, [0] * 2
        payload_bytes = metadata_bytes = layer_calls = 0
        stages_ns = {}
        route_counts = {}
        route_counts_by_layer = {}
        for layer_index, layer in enumerate(self.model.layers):
            mlp = layer.mlp
            for expert, count in mlp.ep_calls.items():
                calls[expert] = calls.get(expert, 0) + count
            for index in range(2):
                sends[index] += mlp.ep_sends[index]
                receives[index] += mlp.ep_receives[index]
            payload_bytes += mlp.ep_payload_bytes
            metadata_bytes += mlp.ep_metadata_bytes
            layer_calls += mlp.ep_layer_calls
            for stage, value in mlp.ep_stages_ns.items():
                stages_ns[stage] = stages_ns.get(stage, 0) + value
            route_counts_by_layer[str(layer_index)] = dict(mlp.ep_route_counts)
            for expert, count in mlp.ep_route_counts.items():
                route_counts[expert] = route_counts.get(expert, 0) + count
        return {"expert_calls": calls, "route_counts": route_counts,
                "route_counts_by_layer": route_counts_by_layer, "sends": sends, "receives": receives,
                "payload_bytes": payload_bytes, "metadata_bytes": metadata_bytes,
                "layer_calls": layer_calls, "stages_ns": stages_ns}

    @torch.inference_mode()
    def sync_empty(self):
        weight = next(self.parameters())
        x = torch.empty((0, self.config.hidden_size), device=weight.device, dtype=weight.dtype)
        for layer in self.model.layers:
            layer.mlp(x)
