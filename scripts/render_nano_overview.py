"""Rebuild the GitHub overview figures from archived trials (stdlib only)."""
import csv
import gzip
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
    f = Figure('Scheduling, hybrid GDN state, two-rank experts and measurement', 1048)
    f.text(28, 39, 'Nano-DeepInfer', 25, INK, 700)
    f.text(1050, 37, 'ASCEND 910C   /   REQUEST LIFECYCLE', 16, GRAY, 700, 'end')
    for i, (name, line1, line2) in enumerate([
        ('Workload', 'Fixed token IDs', 'Azure trace replay'),
        ('BatchEngine', 'Admission & KV slots', 'FIFO or Deadline'),
        ('ModelRunner', 'Dense or MoE forward', 'Sampling & readback'),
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
    f.text(678, 238, 'Update step costs', 19, TEAL, 700, 'middle')
    f.box(28, 263, 1024, 200)
    f.text(48, 300, 'Qwen3.5-0.8B   /   Hybrid attention', 23, INK, 700)
    f.text(1030, 299, '18 GDN + 6 FULL ATTENTION LAYERS', 16, GRAY, 700, 'end')
    for i, (title, line1, line2) in enumerate([
        ('Full attention', 'KV by token slot', 'Native or INT8 storage'),
        ('Gated DeltaNet', 'Warm one-token rows', 'Batch independent states'),
        ('GDN fallback', 'Cold state or longer chunk', 'Scan each request'),
    ]):
        x = 48 + i * 336
        f.box(x, 320, 312, 118, '#e1f4ee' if i == 1 else '#edf3f8')
        f.text(x+16, 353, title, 21, TEAL if i == 1 else INK, 700)
        f.text(x+16, 386, line1, 18)
        f.text(x+16, 414, line2, 18)
    f.lines.append('<g transform="translate(0,220)">')
    f.box(28, 263, 1024, 406)
    f.text(48, 300, 'Qwen1.5-MoE-A2.7B   /   Expert parallelism', 23, INK, 700)
    f.text(1030, 299, '24 LAYERS   ·   TOP 4 OF 60', 16, GRAY, 700, 'end')
    for x, rank, experts, color, tint in [
        (48, 0, '00–29', TEAL, '#e1f4ee'), (718, 1, '30–59', BLUE, '#e9effc')
    ]:
        f.box(x, 322, 314, 165, tint)
        f.text(x+17, 355, f'Rank {rank}   /   NPU {rank}', 21, color, 700)
        f.text(x+17, 390, 'Local requests + KV cache', 18)
        f.text(x+17, 424, 'Attention + shared expert', 18)
        f.text(x+17, 460, f'Routed experts {experts}', 19, color, 700)
    f.text(540, 352, 'HCCL All-to-All', 21, INK, 700, 'middle')
    for y, label, color in [(385, 'Dispatch tokens', TEAL), (451, 'Return outputs', BLUE)]:
        f.text(540, y, label, 18, GRAY, 400, 'middle')
        f.arrow(f'M392 {y+17} H688', f'M394 {y+10} l-12 7 12 7Z M686 {y+10} l12 7 -12 7Z', color)
    for i, (title, detail) in enumerate([
        ('01   Route on device', 'Map top-4 slots to ranks'),
        ('02   Group once', 'Sort by source and expert'),
        ('03   Project and combine', 'Grouped GEMM or fallback'),
    ]):
        x = 48 + i * 336
        f.box(x, 507, 312, 85, '#edf3f8')
        f.text(x+15, 540, title, 20, INK, 700)
        f.text(x+15, 571, detail, 18, GRAY)
        if i:
            f.arrow(f'M{x-24} 549 h15', f'M{x-11} 542 l10 7 -10 7Z')
    f.text(540, 633, 'Each rank combines the returned top-4 outputs with its local shared expert.', 19, INK, 400, 'middle')
    for x, header, label, sub in [
        (28, '01   /   BENCHMARK', 'Profiler off', 'Delivery timestamps → TTFT, ITL, tokens/s'),
        (552, '02   /   PROFILING', 'Separate trace run', 'Host stages + device tasks → hotspots'),
    ]:
        f.box(x, 689, 500, 113, INK)
        f.text(x+18, 718, header, 16, '#80e2d2', 700)
        f.text(x+18, 751, label, 22, 'white', 700)
        f.text(x+18, 780, sub, 19, '#d8e7f2')
    f.lines.append('</g>')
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
    root = RUN/'chunked_prefill/bench-002h'
    summary = read(root/'summary.json')
    with gzip.open(root/'formal.jsonl.gz', 'rt', encoding='utf8') as source:
        rows = [r for r in map(json.loads, source) if r['group'] >= 0]
    assert len(rows) == 40
    d = read(RUN/'public_benchmarks/bench-004b/2048.json')['rows']
    kv = [[r for r in d if r['fmt'] == k] for k in ('fp32', 'int8_head', 'int8_group')]
    types = [read(PROF/f'prof-004/results/2026-12-17/formal-{k}-decode.json')['trials']
             for k in ('float32', 'bfloat16', 'float16')]
    assert all(len(g) == 3 for g in kv + types)
    f = Figure('Qwen3.5 decode throughput, resident latency and new request service', 974)
    f.text(28, 40, 'Qwen3.5-0.8B   /   Ascend 910C', 25, INK, 700)
    f.text(1050, 38, 'BENCH-002H   ·   FP32   ·   FIVE PAIRS', 16, GRAY, 700, 'end')
    for i, (metric, title, unit) in enumerate([
        ('throughput', 'Steady decode throughput', 'tok/s'),
        ('p95', 'Decode P95 inter-token latency', 'ms'),
    ]):
        x = 28 + i * 524
        f.box(x, 65, 500, 244)
        f.text(x+18, 100, title, 22, INK, 700)
        f.text(x+478, 100, unit, 18, GRAY, 700, 'end')
        f.text(x+18, 130, 'Concurrent requests', 16, GRAY)
        for col, (tag, label, color) in enumerate([('G0', 'Original', BLUE), ('G1', 'Batched', TEAL)]):
            f.box(x+258+col*110, 117, 12, 12, color, 2)
            f.text(x+276+col*110, 130, label, 16, color, 700)
        data = [summary[f'pure{n}'] for n in (1, 2, 3)]
        limit = max(r[metric] for scene in data for r in scene.values())
        for n, scene in enumerate(data):
            y = 148 + n * 51
            f.text(x+30, y+24, n+1, 20, INK, 700)
            for j, (tag, color) in enumerate([('G0', BLUE), ('G1', TEAL)]):
                value = scene[tag+'/OFF'][metric]
                width = round(324*value/limit, 2)
                f.box(x+65, y+20*j, width, 13, color, 3)
                f.text(x+74+width, y+13+20*j, f'{value:.2f}', 16, INK, 700)
    f.box(28, 327, 1024, 321)
    f.text(48, 364, 'Mixed workload   /   One resident request and six arrivals', 23, INK, 700)
    f.text(48, 395, 'Five trials per policy. New requests must meet both TTFT ≤ 2 s and end-to-end time ≤ 10 s.', 18, GRAY)
    for x, label in [(48, 'Policy'), (295, 'Resident P95'), (500, 'Total output'),
                     (690, 'Median TTFT'), (885, 'New SLO hits')]:
        f.text(x, 434, label, 17, GRAY, 700)
    for i, (tag, label) in enumerate([('G0/FIFO', 'Original · FIFO'), ('G1/FIFO', 'Batched · FIFO'),
                                       ('G1/cap16', 'Batched · Cap 16'), ('G1/Deadline', 'Batched · Deadline')]):
        stat = summary['formal'][tag]
        ttft = [q['first_token_ms'] for r in rows if r['gdn']+'/'+r['mode'] == tag
                for name, q in r['requests'].items() if name != 'decode']
        assert len(ttft) == 30
        hits = sum(r['successes'] for r in stat['trials'])
        y = 475 + 46*i
        f.box(40, y-28, 1000, 40, '#fdf0e4' if not hits else '#edf3f8', 5)
        f.text(48, y, label, 19, INK, 700)
        f.text(295, y, f"{stat['p95']:.2f} ms", 19, TEAL, 700)
        f.text(500, y, f"{stat['throughput']:.2f} tok/s", 19, INK)
        f.text(690, y, f'{median(ttft)/1000:.2f} s', 19, INK)
        f.text(885, y, f'{hits} / 30', 19, TEAL if hits else '#a03b09', 700)
    panel(f, 28, 666, 'KV format', 'FP32 compute  ·  2048 in / 32 forced steps',
          ['FP32', 'INT8 head', 'INT8 g32'], [
              ('Cache · MiB', [med(g, 'total_cache')/2**20 for g in kv], 2),
              ('Decode · tok/s', [med(g, 'decode_tps') for g in kv], 2)])
    panel(f, 552, 666, 'Model precision', 'Single request  ·  128 in / 65 out  ·  first series',
          ['FP32', 'BF16', 'FP16'], [
              ('Peak alloc. · MiB', [med(g, 'peak_bytes')/2**20 for g in types], 1),
              ('Decode · tok/s', [med(g, 'decode_tps') for g in types], 2)])
    f.text(28, 958, 'Separate cache and precision tests use three runs. All bars start at zero and scale to their metric maximum.', 17, GRAY)
    f.save('performance')


def moe_comparison():
    root = RUN/'moe_eplb/qwen15'
    directory = root/'round10/moe050'
    with (directory/'summary.csv').open(encoding='utf-8', newline='') as stream:
        rows = {(r['mode'], r['scenario']): r for r in csv.DictReader(stream)
                if r['mode'] in ('overall', 'reference')}
    scenarios = [('single', 'Single', '1 × 64 / 8'), ('uniform', 'Uniform', '4 × 64 / 8'),
                 ('uneven', 'Mixed', '32–128 / 8'), ('prefill', 'Prefill', '128–160 / 2'),
                 ('decode', 'Decode', '4 × 16 / 24')]
    f = Figure('Qwen1.5-MoE paired throughput on two Ascend NPUs', 626)
    f.text(28, 41, 'Qwen1.5-MoE-A2.7B   /   BF16', 25, INK, 700)
    f.text(1052, 39, 'FREE GENERATION   ·   FIXED SHARDS', 16, GRAY, 700, 'end')
    f.box(28, 66, 680, 445)
    f.box(724, 66, 328, 445)
    f.text(48, 103, 'Two-NPU throughput', 23, INK, 700)
    f.text(686, 102, 'OUTPUT TOKENS / SECOND', 16, GRAY, 700, 'end')
    for x, color, name in [(48, BLUE, 'Original EP'), (213, TEAL, 'Optimized EP')]:
        f.box(x, 122, 16, 16, color, 3)
        f.text(x+24, 136, name, 17, GRAY)
    f.text(686, 136, 'Paired ratio', 17, GRAY, 400, 'end')
    f.text(744, 103, 'Versus one NPU', 23, INK, 700)
    f.text(744, 136, 'Optimized EP  ·  separate trials', 17, GRAY)
    f.box(862, 157, 2, 335, '#b4c5d4', 0)
    for i, (key, label, shape) in enumerate(scenarios):
        a, b = rows['overall', key], rows['reference', key]
        assert a['a'] == 'base' and b['a'] == 'single'
        assert all(r['b'] == 'fixed' and int(r['n']) == 5 for r in (a, b))
        y = 165 + i*69
        f.text(48, y+18, label, 19, INK, 700)
        f.text(48, y+42, shape, 16, GRAY)
        for j, col in enumerate(('a_tok_s', 'b_tok_s')):
            value = float(a[col])
            width = round(10 * value, 2)
            f.box(182, y+j*25, width, 17, (BLUE, TEAL)[j], 3)
            f.text(190+width, y+15+j*25, f'{value:.2f}', 17, INK, 700)
        ratio = float(a['median_ratio'])
        f.text(686, y+30, f'{ratio:.2f}×', 22, TEAL, 700, 'end')
        delta = float(b['median_ratio']) - 1
        dx = round(delta * 386, 2)
        color = TEAL if delta >= 0 else '#9a531f'
        f.box(863+min(dx, 0), y+12, abs(dx), 21, color, 3)
        f.text(1034, y+30, f'{delta:+.1%}', 19, color, 700, 'end')
    f.text(30, 548, 'Input / output tokens per request. Each row uses five alternating pairs after two warm-ups.', 18, INK)
    f.text(30, 578, 'Rates are medians. Ratios and changes are medians of within-pair comparisons.', 17, GRAY)
    f.text(30, 605, 'Uniform and Decode had prediction differences across batch shapes in the one-NPU comparison.', 17, GRAY)
    f.save('moe')


if __name__ == '__main__':
    architecture()
    performance()
    moe_comparison()
