"""Versioned, length-checked wire format for PD state (metadata + FP32 payload)."""

import hashlib
import json
import struct

import torch

MAGIC = b"PDQ1"


def _tensors(state):
    rows = []
    for layer in sorted(state["kv"]):
        keys, values = state["kv"][layer]
        rows.append(("kv", layer, "k", keys))
        rows.append(("kv", layer, "v", values))
    for layer in sorted(state["linear"]):
        history, recurrent = state["linear"][layer]
        rows.append(("linear", layer, "history", history))
        rows.append(("linear", layer, "recurrent", recurrent))
    for layer, (ks, vs) in sorted(state.get('scales', {}).items()):
        rows.extend([('scales', layer, 'k', ks), ('scales', layer, 'v', vs)])
    return rows


def encode_state(state):
    """Return a picklable packet with JSON metadata and one contiguous payload."""
    rows = _tensors(state)
    descriptors, chunks = [], []
    for category, layer, kind, tensor in rows:
        expected = torch.int8 if state.get('protocol_version') == 2 and category == 'kv' else torch.float32
        if tensor.dtype != expected:
            raise ValueError('unexpected PD tensor dtype')
        tensor = tensor.detach().to("cpu").contiguous()
        chunk = tensor.numpy().tobytes()
        descriptors.append(dict(category=category, layer=layer, kind=kind,
                                shape=list(tensor.shape), dtype=str(expected).split('.')[-1],
                                offset=sum(len(item) for item in chunks), size=len(chunk)))
        chunks.append(chunk)
    payload = b"".join(chunks)
    meta = {key: value for key, value in state.items() if key not in ("kv", "linear", "scales")}
    meta.update(wire_format='pdq2' if state.get('protocol_version') == 2 else 'pdq1', tensor_count=len(rows), payload_bytes=len(payload),
                payload_sha256=hashlib.sha256(payload).hexdigest(), tensors=descriptors)
    return dict(meta=json.dumps(meta, sort_keys=True).encode("utf-8"), payload=payload)


def decode_state(packet):
    if set(packet) != {"meta", "payload"}:
        raise ValueError("invalid PD packet envelope")
    meta = json.loads(packet["meta"].decode("utf-8"))
    payload = packet["payload"]
    version = meta.get('protocol_version')
    if version not in (1, 2) or meta.get('wire_format') != f'pdq{version}':
        raise ValueError("unsupported PD wire format")
    if len(payload) != meta.get("payload_bytes"):
        raise ValueError("PD payload length mismatch")
    if hashlib.sha256(payload).hexdigest() != meta.get("payload_sha256"):
        raise ValueError("PD payload checksum mismatch")
    kv, linear, scales = {}, {}, {}
    seen = set()
    offset = 0
    for descriptor in meta.get("tensors", []):
        key = (descriptor["category"], descriptor["layer"], descriptor["kind"])
        if key in seen:
            raise ValueError("duplicate PD tensor descriptor")
        seen.add(key)
        shape = tuple(descriptor["shape"])
        size = descriptor["size"]
        if descriptor['offset'] != offset or size <= 0 or offset + size > len(payload):
            raise ValueError("PD tensor descriptor exceeds payload")
        integer = meta['wire_format'] == 'pdq2' and descriptor['category'] == 'kv'
        if descriptor['dtype'] != ('int8' if integer else 'float32'):
            raise ValueError('PD descriptor dtype mismatch')
        expected = 1 if integer else 4
        for dimension in shape:
            if type(dimension) is not int or dimension < 1:
                raise ValueError('invalid PD tensor shape')
            expected *= dimension
        if size != expected:
            raise ValueError("PD tensor size does not match shape")
        raw = payload[descriptor["offset"]:descriptor["offset"] + size]
        offset += size
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.int8 if integer else torch.float32).reshape(shape).clone()
        if (descriptor['category'] == 'kv' or (version == 2 and descriptor['category'] == 'scales')) and descriptor['kind'] in ('k', 'v'):
            group = kv if descriptor['category'] == 'kv' else scales
            pair = group.setdefault(descriptor["layer"], [None, None])
            pair[0 if descriptor["kind"] == "k" else 1] = tensor
        elif descriptor['category'] == 'linear' and descriptor['kind'] in ('history', 'recurrent'):
            pair = linear.setdefault(descriptor["layer"], [None, None])
            pair[0 if descriptor["kind"] == "history" else 1] = tensor
        else:
            raise ValueError("unknown PD tensor category")
    if offset != len(payload) or len(seen) != meta.get('tensor_count'):
        raise ValueError('incomplete PD payload or descriptor count')
    if any(item[0] is None or item[1] is None for item in kv.values()):
        raise ValueError("incomplete PD KV tensor set")
    if any(item[0] is None or item[1] is None for item in linear.values()):
        raise ValueError("incomplete PD linear tensor set")
    state = {key: value for key, value in meta.items()
             if key not in ("wire_format", "tensor_count", "payload_bytes", "payload_sha256", "tensors")}
    state["tensors"] = meta["tensor_count"]
    state["kv"] = {layer: tuple(pair) for layer, pair in kv.items()}
    if meta['wire_format'] == 'pdq2':
        if set(scales) != set(kv) or any(None is t for pair in scales.values() for t in pair):
            raise ValueError('missing PD scales')
        state['scales'] = {layer: tuple(pair) for layer, pair in scales.items()}
    state["linear"] = {layer: tuple(pair) for layer, pair in linear.items()}
    return state
