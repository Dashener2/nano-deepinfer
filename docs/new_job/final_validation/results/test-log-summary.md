# Final integration failure review: log summary and reproduction commands

Review scope: small-scope recheck of the failures from `d7f30f8` on `test/final-integration`, with the pre-integration baseline `4d9324ff3c735a11df0812c8ccb105dd432a1dba`. No feature code changed and no large benchmark was rerun.

Environment used for CPU tests:

- Container: `flagos-op-ascend-daizijian` (`/workspace/deepinfer/nano-final-integration`)
- Python 3.11.15, PyTorch 2.10.0+cpu, torch_npu 2.10.0, CANN 9.0.0
- Default Transformers: 5.5.3
- Isolated venv: `/tmp/tf5121-venv`, Transformers 5.12.1, `--system-site-packages`; shared site-packages were not modified

The container mount translates the worktree path, so the Git path is supplied explicitly for historical-evidence tests:

```bash
export GIT_DIR=/workspace/deepinfer/mini-deepinfer/.git/worktrees/nano-final-integration
export GIT_WORK_TREE=/workspace/deepinfer/nano-final-integration
```

## Full suite (default Transformers 5.5.3)

```bash
cd /workspace/deepinfer/nano-final-integration
GIT_DIR=/workspace/deepinfer/mini-deepinfer/.git/worktrees/nano-final-integration \
GIT_WORK_TREE=/workspace/deepinfer/nano-final-integration \
python3 -B -m unittest discover -s tests -v
```

Summary: `Ran 371 tests in 75.028s`; `FAILED (failures=5, errors=4, skipped=2)`; effective passes `360`.

- 5 failures: `test_whole_chunked_and_cached_reference_with_noncontiguous_slots` subtests `size=2, length=4..8`
- 4 errors: 2 recurrent-fp32 reference methods plus the `verify` subtest error and its follow-on JSON error in `test_verification_tools_report_explicit_reference_scope_and_source`
- 2 skips: existing optional dependency/data skips

## Isolated Transformers 5.12.1 environment

Setup performed only inside the container `/tmp`:

```bash
python3 -m venv --system-site-packages /tmp/tf5121-venv
/tmp/tf5121-venv/bin/python -m pip install --no-cache-dir transformers==5.12.1
```

Full suite:

```bash
cd /workspace/deepinfer/nano-final-integration
GIT_DIR=/workspace/deepinfer/mini-deepinfer/.git/worktrees/nano-final-integration \
GIT_WORK_TREE=/workspace/deepinfer/nano-final-integration \
/tmp/tf5121-venv/bin/python -B -m unittest discover -s tests -v
```

Summary: `Ran 371 tests in 76.651s`; `OK (skipped=2)`; effective passes `369`, failures `0`, errors `0`.

All 12 `tests.test_qwen3_5` methods pass in this environment; the same 12/12 pass on baseline `4d9324f` with Transformers 5.12.1.

## Baseline versus current Qwen3.5 comparison

Baseline tree was extracted from `4d9324f` without changing the shared worktree:

```bash
mkdir -p .tmp-baseline-4d9324f
git archive 4d9324f | tar -x -C .tmp-baseline-4d9324f
```

Targeted run command (run with either `python3` for 5.5.3 or `/tmp/tf5121-venv/bin/python` for 5.12.1):

```bash
cd /workspace/deepinfer/nano-final-integration
python3 -B -m unittest -v tests.test_qwen3_5
```

Results:

| Tree | Transformers 5.5.3 | Transformers 5.12.1 |
|---|---|---|
| Baseline `4d9324f` | 12 tests; failures=5, errors=4 | 12 tests; OK |
| Current | 12 tests; failures=5, errors=4 | 12 tests; OK |

The failure values are identical between baseline and current, and `minideepinfer/models/qwen3_5.py`, `minideepinfer/reference_qwen3_5.py`, `minideepinfer/model_runner.py`, `minideepinfer/hybrid_cache.py`, and `tests/test_qwen3_5.py` are unchanged between `4d9324f` and `d7f30f8`. No new functional regression was introduced by the final integration branch; default 5.5.3 remains below the project's pinned `qwen35` dependency (`transformers==5.12.1`).

## Git provenance/evidence environment conflict

Reproduce the historical evidence tests under the inherited Git environment:

```bash
cd /workspace/deepinfer/nano-final-integration
GIT_DIR=/workspace/deepinfer/mini-deepinfer/.git/worktrees/nano-final-integration \
GIT_WORK_TREE=/workspace/deepinfer/nano-final-integration \
python3 -B -m unittest -v tests.test_evidence tests.test_prof_precision_report
```

Before the fix, `test_immutable_history_does_not_certify_changed_working_source` errored (baseline `4d9324f` reproduces the same 1 error under this inherited environment). `tests/test_evidence.py` now isolates the temporary Git repository and `verify` subprocess from inherited `GIT_*` variables. Current result: `Ran 7 tests in 1.570s`; `OK`.

## BF16 verify recheck

```bash
cd /workspace/deepinfer/nano-final-integration
/tmp/tf5121-venv/bin/python -B -m minideepinfer.verify \
  --model /model --device npu:1 --dtype bfloat16 --steps 4 \
  --output /tmp/bf16-verify-tf5121.json
```

Both Transformers 5.5.3 (`results/bf16-verify.json`) and 5.12.1 produce identical step results: all 20 Top1 comparisons agree (`top1_agreement=1.0`), 11/20 tolerance checks pass, 9 fail with `max_abs=0.1875`, `max_rms=0.037541698664426804` against unchanged `atol=0.125`, `rtol=0.01`. The overall BF16 verification therefore remains a known failure and the limitation is preserved, not relaxed.

## README figure compatibility check

The renderer fix in `c3a151e` is a **Python 3.9 compatibility fix**, not a Python 3.11 failure:

- Host default Python 3.9.9: baseline `4d9324f` fails with `TypeError: write_text() got an unexpected keyword argument 'newline'`.
- Container Python 3.11.15: baseline and current both pass because its `Path.write_text` accepts `newline`.
- After `c3a151e`, current renderer passes on both Python 3.9.9 and 3.11.15, and regenerated SVGs match the committed assets.

```bash
python3 scripts/render_nano_overview.py
```

## Focused/archived evidence

The preceding focused regression run (`41 tests, OK`, `results/focused.log` in the local run) and profiling precision run (`2 tests, OK`, local `results/prof-precision.log`) are superseded for this review by the full-suite counts above; both focused areas are included in the 371-test suite and pass there. Raw logs are not committed because `*.log` is ignored and the full log is large; this summary and `failure-list.json` retain the machine-readable and reproducible evidence.
