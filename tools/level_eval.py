"""Greedy per-curriculum-level accuracy of the final weights (run locally after the job).
usage: python tools/level_eval.py WEIGHTS_DIR OUT_JSON [--n 512] [--levels 13]
For each run: every level L0..L{levels-1} at budget 0 and the training budget; 2x budget for l and lk.
Uses the same greedy run_eval as the in-job eval; problems come from a fixed seed, identical across runs."""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import torch
from arith import LEVELS, make_problem
from model import GPT
from grpo import run_eval, summarize

ap = argparse.ArgumentParser()
ap.add_argument('wdir'); ap.add_argument('out')
ap.add_argument('--n', type=int, default=512); ap.add_argument('--levels', type=int, default=13)
ap.add_argument('--batch', type=int, default=256)
a = ap.parse_args()

rng = random.Random(4321)
probs = {i: [make_problem(rng, LEVELS[i]) for _ in range(a.n)] for i in range(a.levels)}
res = dict(n=a.n, levels=[LEVELS[i]['name'] for i in range(a.levels)], runs={}, device=torch.cuda.get_device_name(0))
t0 = time.time()
for R in ['xs', 's', 'm', 'l', 'nt', 'lk']:
    ck = torch.load(os.path.join(a.wdir, f'final-{R}.pt'), map_location='cpu', weights_only=True)
    cfg = ck['cfg']
    m = GPT(cfg['d'], cfg['L'], cfg['H']).cuda()
    m.load_state_dict({k: v.float() for k, v in ck['model'].items()})
    tb = cfg['budget']
    budgets = sorted({0, tb} | ({2 * tb} if R in ('l', 'lk') else set()))
    out = dict(step=ck.get('step'), top=ck.get('top'), budget=tb, params=m.n_params(), by_budget={})
    for b in budgets:
        rows = []
        for i in range(a.levels):
            recs = run_eval(m, probs[i], b, cfg.get('max_ans', 24), batch=a.batch, keep_text=False,
                            min_scratch=cfg.get('min_scratch', 0))
            s = summarize(recs)
            rows.append(dict(level=i, acc=s['acc'], scratch=s['scratch'], trunc=s['trunc'], probe=s['probe']))
        out['by_budget'][str(b)] = rows
        print(R, 'budget', b, ' '.join(f"L{r['level']}:{r['acc']:.2f}" for r in rows), f'{time.time() - t0:.0f}s', flush=True)
    res['runs'][R] = out
    del m
    torch.cuda.empty_cache()
    with open(a.out, 'w') as f:
        json.dump(res, f)
print('done', f'{time.time() - t0:.0f}s')
