"""Phase 0, step 4: greedy accuracy of final weights at every digit offset (training drew 0-23 per rollout,
evaluation always used 0).  python tools/offset_eval.py WEIGHTS_DIR OUT_JSON [--runs s,m] [--levels 7]
Every problem of v5 levels 0-6 is evaluated at each offset."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import torch
from arith import LEVELS_V5, enumerate_level
from model import GPT
from grpo import run_eval

ap = argparse.ArgumentParser()
ap.add_argument('wdir'); ap.add_argument('out')
ap.add_argument('--runs', default='s,m'); ap.add_argument('--levels', type=int, default=7)
a = ap.parse_args()
probs = [enumerate_level(LEVELS_V5[i]) for i in range(a.levels)]
res = dict(levels=[LEVELS_V5[i]['name'] for i in range(a.levels)], n=[len(p) for p in probs], runs={})
for R in a.runs.split(','):
    ck = torch.load(os.path.join(a.wdir, f'final-{R}.pt'), map_location='cpu', weights_only=True)
    c = ck['cfg']
    m = GPT(c['d'], c['L'], c['H']).cuda()
    m.load_state_dict({k: v.float() for k, v in ck['model'].items()})
    rows = []
    for off in range(c['dig_off_max']):
        acc = [sum(r['c'] for r in run_eval(m, ps, 0, c['max_ans'], keep_text=False, dig_off=off)) / len(ps) for ps in probs]
        rows.append([round(x, 4) for x in acc])
        print(R, 'offset', off, ' '.join(f'{x:.2f}' for x in acc), flush=True)
    spread = [max(r[i] for r in rows) - min(r[i] for r in rows) for i in range(a.levels)]
    res['runs'][R] = dict(by_offset=rows, spread=[round(x, 4) for x in spread])
    print(R, 'max-min across offsets per level:', ' '.join(f'{x:.2f}' for x in spread), flush=True)
with open(a.out, 'w') as f:
    json.dump(res, f)
