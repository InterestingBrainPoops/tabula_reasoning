"""Gate 1 of the next-run brief, as revised by the owner on 2026-12-07: check a preflight before the long run.
python tools/gate1.py RESULTS_DIR [--run TAG] [--from-minute 5]      exit code 0 = pass, 1 = fail

Hard checks: levels 0-2 covered, solved problems still rising, no stuck problems at the end, retention.
The original text below lists the first version; variance, mixed share and B1 entry are now reported only.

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
    sizes = []
    mp = os.path.join(a.dir, f'meta-{tag}.json')
    if os.path.exists(mp):
        sizes = [n or 0 for n in json.load(open(mp)).get('tracked', [])]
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
    # Hard checks (owner, 2026-12-07): problems keep getting solved, none stay stuck, solved ones stay solved.
    # Mixed share, variance and the B1 entry rate are reported only: with a push on all-wrong groups the mixed
    # share no longer measures "rollouts that teach", and a 30-minute run cannot reach B1.
    def solved(x):
        if 'solved' in x:
            return x['solved']
        return sum(c * n for c, n in zip(x['cov'], sizes) if n)
    third = max(1, len(M) // 3)
    s_mid = sum(solved(x) for x in M[third:2 * third]) / max(1, len(M[third:2 * third]))
    s_end = sum(solved(x) for x in tail) / len(tail)
    stuck_end = max(x['stuck'] for x in tail)
    checks = [
        ('levels 0-2 covered >= 0.95', min(cov[:3]) if len(cov) >= 3 else 0.0, len(cov) >= 3 and min(cov[:3]) >= 0.95),
        ('solved problems still rising (end vs middle third)', s_end - s_mid, s_end > s_mid + 1),
        ('no stuck problems at the end', stuck_end, stuck_end == 0),
        ('retention >= 0.95', ret, ret >= 0.95),
    ]
    info = [('solved problems at the end', s_end), ('waste: prompts on solved problems', mean('waste') if 'waste' in late[-1] else None),
            ('within-group variance', mean('wgv')), ('mixed share', mean('g_mixed')), ('all-right share', mean('g_right')),
            ('all-wrong share', mean('g_wrong')), ('stuck problems, max in window', max(x['stuck'] for x in late)),
            ('B1 entry pass rate', b1[0]['pass_rate'] if b1 else None)]
    ok = all(c[2] for c in checks)
    bad |= not ok
    print(f'{tag}: {"PASS" if ok else "FAIL"}  ({len(late)} steps from minute {a.from_minute:g}, top level L{late[-1]["top"]}, '
          f'{late[-1]["rollouts"] / 1e6:.2f}M rollouts)')
    for name, val, good in checks:
        print(f'   {"ok  " if good else "FAIL"} {name}: {"not reached" if val is None else round(val, 4)}')
    for name, val in info:
        print(f'   info {name}: {"n/a" if val is None else round(val, 4)}')
    print('   also: all-right %.2f, all-wrong %.2f, skipped minibatches %.3f, zv gradient share %s, coverage %s' % (
        mean('g_right'), mean('g_wrong'), sum(x['mb_skip'] for x in late) / max(1, sum(x['mb'] for x in late)),
        (lambda v: round(sum(v) / len(v), 3) if v else None)([x['zv_gshare'] for x in late if x.get('zv_gshare') is not None]),
        cov))
sys.exit(1 if bad else 0)
