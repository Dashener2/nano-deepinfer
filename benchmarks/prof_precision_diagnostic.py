"""Replay only the common prefix of the archived BF16 single/batch divergence."""
import argparse
import json
from pathlib import Path

from .prof_baseline import CAPACITY, compare, digest, environment, inputs, save, sha


def run(model_dir, record):
    import torch
    from minideepinfer.engine import Step
    from minideepinfer.model_runner import ModelRunner

    data = json.loads(record.read_text())
    failed = data['failed_warmup']
    prompts = inputs(64, 3)
    tokens = failed['output_ids']
    expected = data['reference']['batch-3'][2]
    index = compare(tokens[2], expected)
    env = environment(model_dir, 'npu:0')
    if (env['model_sha256'] != data['environment']['model_sha256'] or index != 26
            or digest(prompts) != failed['input_sha256'] or data['config']['dtype'] != 'bfloat16'):
        raise ValueError('unexpected record or model')
    model = ModelRunner.from_pretrained(model_dir, 'npu:0', torch.bfloat16, 1).model

    def replay(indices):
        runner = ModelRunner(model, CAPACITY)
        for pos in range(index + 1):
            steps = []
            for slot, i in enumerate(indices):
                start = 64 + pos - 1 if pos else 0
                ids = (tokens[i][pos-1],) if pos else prompts[i]
                end = start + len(ids)
                context = tuple(range(slot*128, slot*128+end))
                steps.append(Step(f'req-{slot}', 'decode' if pos else 'prefill', ids,
                                  tuple(range(start, end)), context[start:], context))
            rows = runner.forward_batch(tuple(steps)) if len(indices) > 1 else [runner.forward(steps[0])]
        logits = rows[-1][-1].float().cpu()
        for step in steps:
            runner.release(step.request_id)
        if runner._prefixes or runner.cache.linear_states or not torch.isfinite(logits).all():
            raise RuntimeError('unclean state or non-finite logits')
        return logits

    def top(row):
        ids = row.argsort(descending=True, stable=True)[:2]
        return dict(argmax=int(row.argmax()), top2_ids=ids.tolist(), scores=row[ids].tolist(),
                    margin=float(row[ids[0]]-row[ids[1]]), max_ties=int((row == row.max()).sum()))

    single, batch = replay([2]), replay([0, 1, 2])
    delta = (single-batch).abs()
    return dict(source=sha(Path(__file__)), record_sha256=sha(record), physical=env['physical'],
                dtype='bfloat16', request=2, zero_based_index=index, prefix=digest(tokens[2][:index]),
                single=top(single), batch=top(batch), max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                reproduced=[int(single.argmax()), int(batch.argmax())] == [expected[index], tokens[2][index]],
                valid_for_performance=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('record', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run(args.model, args.record)
    save(args.output, result)
    print(result)
