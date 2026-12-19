"""Freeze prompts from CPython 3.11.15 and original dialogues."""
import ast
import hashlib
import itertools
import json
from pathlib import Path
import re
import statistics
import sysconfig
import unicodedata

ROOT = Path('docs/new_job/moe_eplb/qwen15/round09/moe042')
MODEL = Path('/workspace/models/qwen1.5-moe-a2.7b-base')
SOURCES = {
    'calibration': ('calendar fractions textwrap shutil zipfile wave statistics random csv inspect queue pathlib',
                    'bisect heapq colorsys fnmatch glob posixpath shlex tempfile copy weakref functools contextlib', [
        'Where can I see the Milky Way? | Find a dark site far from city lights. | How does the phase of the moon affect the best date?',
        'My sourdough comes out dense. | How long do you let the dough rise? | Four hours in a cold kitchen. What signs should I look for before shaping?',
        '孩子刚开始学钢琴，左右手总是跟不上。 | 可以先分手慢练，再合起来。 | 每天只有一刻钟，怎么安排练习？',
        'The bus stops outside the museum. | Is there an accessible entrance nearby? | The west door has a ramp. Give directions from the stop to that door.',
        'Can we grow mint on a balcony? | A container will keep its roots in check. | Which other herbs would thrive in the afternoon shade?',
        'I need to interview a retired firefighter. | Ask about a memorable day on duty. | Suggest a gentle follow-up about teamwork during emergencies.',
        '这段录音有很强的风声。 | 可以试试低切滤波器。 | 说话人的声音也很低沉，怎样避免损失清晰度？',
        'Help me set a price for handmade mugs. | Start with clay, glaze and firing costs. | How should I factor in pieces that crack in the kiln?']),
    'holdout': ('graphlib difflib pickle gzip ipaddress argparse socket threading logging/__init__ unittest/mock enum dataclasses',
                'base64 uuid linecache pydoc html/__init__ string traceback tarfile timeit platform pprint secrets', [
        'Our trail crosses a stream twice. | Check the water level after heavy rain. | What should the group do if the bridge is underwater?',
        'I am translating a poem with internal rhymes. | Keep the central image intact. | Show how changing word order can preserve the rhythm.',
        '自行车换挡时链条会跳。 | 先检查链条磨损和后拨位置。 | 只有上坡用力蹬时才出现，应该先查哪里？',
        'The library has several boxes of old maps. | Store them flat in archival folders. | Can volunteers photograph the maps without using a flash?',
        'My apartment loses heat through the windows. | Try removable weather stripping. | How do I tell whether the draft comes from the frame or the sash?',
        'We have thirty students and six microscopes. | Rotate small groups between stations. | Design a worksheet for students waiting for a turn.',
        '海边拍的照片天空过曝了。 | 下次可以试试包围曝光。 | 浪花一直在动，合成多张照片时怎么避免重影？',
        'A client paid the same invoice twice. | Confirm both deposits have cleared. | Draft a short note offering a refund or credit toward next month.'])}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def extract(name, kind):
    src = (Path(sysconfig.get_path('stdlib')) / (name + '.py')).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.Module, ast.ClassDef)):
            continue
        if kind == 'code':
            if not isinstance(node, ast.FunctionDef):
                continue
            text = ast.get_source_segment(src, node)
        else:
            text = ast.get_docstring(node) or ''
        if 160 <= len(text) <= 900:
            line = getattr(node, 'lineno', 1)
            return text, f'https://github.com/python/cpython/blob/v3.11.15/Lib/{name}.py#L{line}'
    raise ValueError(name)


def normalize(text):
    return re.sub(r'[\W_\d]+', '', unicodedata.normalize('NFKC', text).casefold())


def audit(rows):
    maxima = dict(text_prefix=0, token_prefix=0, containment=0)
    for a, b in itertools.combinations(rows, 2):
        x, y = map(normalize, (a['text'], b['text']))
        for field in ('text', 'ids'):
            if a[field] == b[field]:
                raise ValueError(field)
        if not x or not y or x == y:
            raise ValueError('normalized')
        for key, s, t, limit in [('text_prefix', x, y, 32), ('token_prefix', a['ids'], b['ids'], 12)]:
            common = sum(1 for _ in itertools.takewhile(lambda p: p[0] == p[1], zip(s, t)))
            if common >= min(len(s), len(t), limit):
                raise ValueError(key, a['source'], b['source'])
            maxima[key] = max(maxima[key], common)
        sets = [{s[i:i+5] for i in range(len(s)-4)} for s in (x, y)]
        score = len(sets[0] & sets[1]) / min(map(len, sets))
        if score >= 0.6:
            raise ValueError('near duplicate', a['source'], b['source'])
        maxima['containment'] = max(maxima['containment'], score)
    return maxima


def main():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    data = {}
    for split, (docs, code, chats) in SOURCES.items():
        rows = data[split] = []
        for kind, sources in [('natural', docs.split()), ('code', code.split()), ('dialogue', chats)]:
            for name in sources:
                if kind == 'dialogue':
                    text = 'User: %s\nAssistant: %s\nUser: %s' % tuple(name.split(' | '))
                    source = 'round09 original dialogue'
                else:
                    text, source = extract(name, kind)
                ids = tokenizer.encode(text, add_special_tokens=False)
                rows.append(dict(text=text, source=source, kind=kind, ids=ids, length=len(ids),
                                 sha256=sha(text.encode()), token_sha256=sha(json.dumps(ids).encode())))
    report = audit(data['calibration'] + data['holdout'])
    ROOT.mkdir(exist_ok=True, parents=True)
    for split, rows in data.items():
        lengths = sorted(r['length'] for r in rows)
        blob = json.dumps(rows, ensure_ascii=False, indent=1).encode()
        report[split] = dict(sha256=sha(blob), lengths=lengths, median=statistics.median(lengths))
        path = ROOT / (split + '.json')
        if path.exists() and path.read_bytes() != blob:
            raise RuntimeError('frozen data changed')
        path.write_bytes(blob)
    (ROOT / 'audit.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    main()
