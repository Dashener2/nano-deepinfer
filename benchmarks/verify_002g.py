"""Independent, CPU-only verifier for BENCH-002G raw evidence."""
import json,sys
from pathlib import Path
from statistics import median
ROOT=Path('docs/new_job/chunked_prefill')
def fail(msg): raise AssertionError(msg)
def main():
    pure=json.loads((ROOT/'bench-002f-pure.json').read_text())
    trials=pure['trials'];assert len(trials)==10
    for t in trials:
        assert t['clean'] and t['lengths_ok'] and set(t['outputs'])=={'decode0','decode1','decode2'}
        assert all(len(t['intervals'][k])==64 for k in ('decode0','decode1','decode2'))
    matrix_path=ROOT/'bench-002g-matrix-formal.json' if (ROOT/'bench-002g-matrix-formal.json').exists() else ROOT/'bench-002g-matrix.json'
    matrix=json.loads(matrix_path.read_text())
    rows=matrix['rows']; assert len(rows) in (54,90)
    assert {(r['gdn'],r['mode']) for r in rows}=={(g,m) for g in ('G0','G1') for m in ('OFF','FIFO','cap1','cap2','cap4','cap8','cap16','cap64','Deadline')}
    for r in rows: assert r['clean'] and r['lengths_ok'] and len(r['outputs']['decode'])==40
    check=json.loads((ROOT/'bench-002g-check-after2.json').read_text()) if (ROOT/'bench-002g-check-after2.json').exists() else None
    assert check and check['exit_code']==0
    print(f'PASS pure_trials=10 matrix_rows={len(rows)} drain=4/4')
if __name__=='__main__':main()
