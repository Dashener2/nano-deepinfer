"""Rebuild the GitHub overview figures from archived trials (stdlib only)."""
import json
from html import escape
from pathlib import Path
from statistics import median

DOC = Path(__file__).resolve().parents[1] / 'docs'
RUN = DOC / 'new_job'
PROF = RUN / 'profiling_optimization'
INK, GRAY, TEAL, BLUE = '#132d42', '#486079', '#007b70', '#365fb5'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Figure:
    def __init__(self, title, height):
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" '
            f'viewBox="0 0 1080 {height}" role="img" aria-label="{escape(title)}">',
            '<rect width="100%" height="100%" rx="16" fill="#f3f7fa"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]

    def text(self, x, y, label, size=19, color=INK, weight=400, anchor='start'):
        self.lines.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                          f'text-anchor="{anchor}" fill="{color}">{escape(str(label))}</text>')

    def box(self, x, y, w, h, color='white', radius=10):
        self.lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
                          f'rx="{radius}" fill="{color}"/>')

    def arrow(self, path, tip, color=TEAL):
        self.lines.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="3"/>'
                          f'<path d="{tip}" fill="{color}"/>')

    def save(self, name):
        target = DOC / 'assets' / f'nano-{name}.svg'
        with target.open('w', encoding='utf-8', newline='\n') as handle:
            handle.write('\n'.join(self.lines + ['</g></svg>', '']))


def architecture():
    f = Figure('Nano-DeepInfer execution and measurement paths', 404)
    f.text(28, 39, 'Nano-DeepInfer', 25, INK, 700)
    f.text(1050, 37, 'SINGLE DEVICE   /   ASCEND 910C', 16, GRAY, 700, 'end')
    for i, (name, line1, line2) in enumerate([
        ('Workload', 'Fixed token IDs', 'Azure trace replay'),
        ('BatchEngine', 'Admission & KV slots', 'Prefill / Decode plan'),
        ('ModelRunner', 'Qwen3.5 forward', 'Sampling & readback'),
        ('Commit', 'Deliver output tokens', 'Finish & free slots'),
    ]):
        x = 28 + i * 262
        f.box(x, 66, 236, 128)
        f.text(x+15, 101, name, 23, TEAL, 700)
        f.text(x+15, 137, line1)
        f.text(x+15, 166, line2)
        if i:
            f.arrow(f'M{x-26} 130 h16', f'M{x-12} 123 l11 7 -11 7Z')
    f.arrow('M932 194 V232 H408 V204', 'M401 206 l7 -12 7 12Z')
    f.box(568, 213, 220, 36, '#f3f7fa')
    f.text(678, 238, 'Next decoding step', 19, TEAL, 700, 'middle')
    for x, header, label, sub in [
        (28, '01   /   BENCHMARK', 'Profiler off', 'Delivery timestamps → TTFT, ITL, tokens/s'),
        (552, '02   /   PROFILING', 'Separate trace run', 'Host stages + device tasks → hotspots'),
    ]:
        f.box(x, 267, 500, 113, INK)
        f.text(x+18, 296, header, 16, '#80e2d2', 700)
        f.text(x+18, 329, label, 22, 'white', 700)
        f.text(x+18, 358, sub, 19, '#d8e7f2')
    f.save('architecture')


def panel(f, x, y, title, note, labels, metrics):
    f.box(x, y, 500, 265)
    f.text(x+18, y+33, title, 23, INK, 700)
    f.text(x+18, y+61, note, 17, GRAY)
    for i, label in enumerate(labels):
        f.text(x+18, y+139+i*49, label, 18, INK, 700)
    for j, (unit, values, digits) in enumerate(metrics):
        start = x + 146 + j*173
        color = [TEAL, BLUE][j]
        f.text(start, y+99, unit, 16, color, 700)
        for i, value in enumerate(values):
            top = y+119+i*49
            f.box(start, top, 82, 22, '#eaf0f5', 3)
            f.box(start, top, round(82*value/max(values), 2), 22, color, 3)
            f.text(start+156, top+18, f'{value:.{digits}f}', 18, INK, 700, 'end')


def med(rows, key):
    return median(r[key] for r in rows)


def performance():
    a = read(RUN/'chunked_prefill/bench-002c/results/2026-12-17/formal-groups3-candidate.json')
    groups = [[r for r in a['trials'] if r['mode'] == k] for k in (False, True, 'candidate')]
    c = read(PROF/'prof-002/formal.json')['trials']
    batches = [[r for r in c if r['case_id'] == f'batch-{i}'] for i in (1, 2, 3)]
    d = read(RUN/'public_benchmarks/bench-004b/2048.json')['rows']
    kv = [[r for r in d if r['fmt'] == k] for k in ('fp32', 'int8_head', 'int8_group')]
    types = [read(PROF/f'prof-004/results/2026-12-17/formal-{k}-decode.json')['trials']
             for k in ('float32', 'bfloat16', 'float16')]
    assert all(len(g) == 3 for g in groups + kv + types)
    assert all(len(g) == 5 for g in batches)
    f = Figure('Latency, throughput and memory trade-offs on Qwen3.5-0.8B', 660)
    f.text(28, 40, 'Qwen3.5-0.8B   /   Ascend 910C', 25, INK, 700)
    f.text(1050, 38, 'MEDIANS   ·   SEPARATE EXPERIMENTS', 16, GRAY, 700, 'end')
    panel(f, 28, 65, '01   Prefill scheduling', 'Resident Decode + 3 prompt pairs  ·  budget 128',
          ['Whole', 'Chunked', 'Cap 64'], [
              ('P95 ITL · ms', [median(r['requests']['decode']['p95_itl_ms'] for r in g) for g in groups], 1),
              ('Total · tok/s', [med(g, 'output_tokens_per_s') for g in groups], 2)])
    panel(f, 552, 65, '02   Batch scaling', 'FP32  ·  64 in / 65 out per request',
          ['Batch 1', 'Batch 2', 'Batch 3'], [
              ('P95 ITL · ms', [med(g, 'itl_p95_ms') for g in batches], 2),
              ('Decode · tok/s', [med(g, 'decode_tps') for g in batches], 2)])
    panel(f, 28, 346, '03   KV format', 'FP32 compute  ·  2048 in / 32 forced steps',
          ['FP32', 'INT8 head', 'INT8 g32'], [
              ('Cache · MiB', [med(g, 'total_cache')/2**20 for g in kv], 2),
              ('Decode · tok/s', [med(g, 'decode_tps') for g in kv], 2)])
    panel(f, 552, 346, '04   Model precision', 'Single request  ·  128 in / 65 out  ·  first series',
          ['FP32', 'BF16', 'FP16'], [
              ('Peak alloc. · MiB', [med(g, 'peak_bytes')/2**20 for g in types], 1),
              ('Decode · tok/s', [med(g, 'decode_tps') for g in types], 2)])
    f.text(28, 642, 'Each column starts at zero and scales to its own maximum.  Batch scaling: 5 runs per row.  Others: 3.', 17, GRAY)
    f.save('performance')


if __name__ == '__main__':
    architecture()
    performance()
