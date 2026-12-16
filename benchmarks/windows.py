"""Build disjoint validation windows without changing the first-round filter."""
import argparse
from pathlib import Path
from .azure_trace import convert


def build(source, out):
    for dataset, day, scale in [('code', 10, .5), ('conversation', 12, .07)]:
        last = None
        for window, hour in enumerate((1, 2), 1):
            data = convert(source / f'{dataset}.csv', dataset, out / f'{dataset}-w{window}.json',
                           window_start=f'2024-05-{day}T{hour:02d}:00:00+00:00', limit=128,
                           time_scale=scale, max_context=192, max_generated=32)
            rows = data['requests']
            if len(rows) != 128 or (last and rows[0]['source_line'] <= last):
                raise ValueError('short or overlapping window')
            last = rows[-1]['source_line']
            print(dataset, window, rows[0]['source_line'], last, rows[-1]['arrival_ms'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    build(args.source, args.out)
