"""Gate 1 of the next-run brief: check a preflight run before the overnight launch.
python tools/gate1.py RESULTS_DIR [--run TAG] [--from-minute 5]      exit code 0 = pass, 1 = fail

Measured from minute 5 on:  within-group variance >= 0.05, mixed share >= 20%, levels 0-2 at 100% coverage,
no stuck problems, a sampled entry pass rate on B1 of at least 5%, and retention (owner, 2026-12-07): problems
once solved stay solved, so a variant that only makes noise cannot pass."""
import argparse, glob, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument('dir'); ap.add_argument('--run', default=''); ap.add_argument('--from-minute', type=float, default=5)
a = ap.parse_args()
paths = sorted(glob.glob(os.path.join(a.dir, f'metrics-{a.run or "*"}.jsonl')))
if not paths:
    sys.exit(f'no metrics-*.jsonl in {a.dir}')
bad = False
for path in paths:
    tag = os.path.basename(path)[8:-6]
    M = [json.loads(l) for l in open(path)]
    late = [x for x in M if x['t'] >= a.from_minute * 60]
    if not late:
        print(tag, 'FAIL: the run is shorter than the measurement window'); bad = True; continue
    ev = []
    cp = os.path.join(a.dir, f'curriculum-{tag}.jsonl')
    if os.path.exists(cp):
        ev = [json.loads(l) for l in open(cp)]
    mean = lambda k: sum(x[k] for x in late) / len(late)
    cov = late[-1]['cov']
    b1 = [e for e in ev if e.get('kind') == 'entry' and str(e.get('name', '')).startswith('B1')]
    tail = late[-max(1, len(late) // 10):]
    if 'ret' in late[-1]:  # share of tracked problems that were once solved and still are, over the last tenth
        ret = sum(x['ret'] for x in tail) / len(tail)
    else:                  # older logs: per level, coverage at the end against the best coverage it ever had
        nl = max(len(x['cov']) for x in M)
        best = [max((x['cov'][i] for x in M if len(x['cov']) > i), default=0) for i in range(nl)]
        end = [sum(x['cov'][i] for x in tail if len(x['cov']) > i) / max(1, sum(1 for x in tail if len(x['cov']) > i)) for i in range(nl)]
        r = [e / b for e, b in zip(end, best) if b >= 0.5]
        ret = min(r) if r else 0.0
    checks = [
        ('within-group variance >= 0.05', mean('wgv'), mean('wgv') >= 0.05),
        ('mixed share >= 0.20', mean('g_mixed'), mean('g_mixed') >= 0.20),
        ('levels 0-2 at 100% coverage', min(cov[:3]) if len(cov) >= 3 else 0.0, len(cov) >= 3 and min(cov[:3]) >= 1.0),
        ('no stuck problems', max(x['stuck'] for x in late), max(x['stuck'] for x in late) == 0),
        ('B1 entry pass rate >= 0.05', b1[0]['pass_rate'] if b1 else None, bool(b1) and b1[0]['pass_rate'] >= 0.05),
        ('retention >= 0.95', ret, ret >= 0.95),
    ]
    ok = all(c[2] for c in checks)
    bad |= not ok
    print(f'{tag}: {"PASS" if ok else "FAIL"}  ({len(late)} steps from minute {a.from_minute:g}, top level L{late[-1]["top"]}, '
          f'{late[-1]["rollouts"] / 1e6:.2f}M rollouts)')
    for name, val, good in checks:
        print(f'   {"ok  " if good else "FAIL"} {name}: {"not reached" if val is None else round(val, 4)}')
    print('   also: all-right %.2f, all-wrong %.2f, skipped minibatches %.3f, zv gradient share %s, coverage %s' % (
        mean('g_right'), mean('g_wrong'), sum(x['mb_skip'] for x in late) / max(1, sum(x['mb'] for x in late)),
        (lambda v: round(sum(v) / len(v), 3) if v else None)([x['zv_gshare'] for x in late if x.get('zv_gshare') is not None]),
        cov))
sys.exit(1 if bad else 0)
