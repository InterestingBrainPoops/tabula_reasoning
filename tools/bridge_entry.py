"""Direct test of the bridge (owner, 2026-12-07): do models that know the one-digit facts get a foothold on B1-B6?
python tools/bridge_entry.py WEIGHTS_DIR OUT_JSON [--runs s,m] [--n 512]
For each bridge level: 16 samples per problem at temperature 1 with strict answers (the level-entry test of the
brief, target >= 5%), the share of mixed groups, and greedy accuracy. Padded-answer rate is reported too, since
run 1 was trained with padded answers counted as correct."""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import torch
from arith import LEVELS_BRIDGE, enumerate_level, encode, THINK, parse_answer
from model import GPT, generate
from grpo import run_eval

ap = argparse.ArgumentParser()
ap.add_argument('wdir'); ap.add_argument('out'); ap.add_argument('--runs', default='s,m'); ap.add_argument('--n', type=int, default=512)
a = ap.parse_args()
G = 16
rng = random.Random(7)
levels = [(i, lv) for i, lv in enumerate(LEVELS_BRIDGE) if lv.get('enum')]
probs = {}
for i, lv in levels:
    ps = enumerate_level(lv)
    probs[i] = rng.sample(ps, min(a.n, len(ps)))
res = dict(group=G, levels=[lv['name'] for _, lv in levels], runs={})
for R in a.runs.split(','):
    ck = torch.load(os.path.join(a.wdir, f'final-{R}.pt'), map_location='cpu', weights_only=True)
    c = ck['cfg']
    m = GPT(c['d'], c['L'], c['H']).cuda()
    m.load_state_dict({k: v.float() for k, v in ck['model'].items()})
    m.eval()
    rows = []
    for i, lv in levels:
        ps = probs[i]
        prompts = [encode(p['expr']) + [THINK] for p in ps for _ in range(G)]
        torch.manual_seed(i)
        gen = []
        for k in range(0, len(prompts), 4096):
            ch = prompts[k:k + 4096]
            gen += generate(m, ch, 0, [0] * len(ch), [0] * len(ch))['gen'].tolist()
        hit = [parse_answer(g, True)[1] == ps[j // G]['value'] for j, g in enumerate(gen)]
        loose = [parse_answer(g, False)[1] == ps[j // G]['value'] for j, g in enumerate(gen)]
        padded = [isinstance(parse_answer(g, True)[1], str) for g in gen]
        hg = [sum(hit[j * G:(j + 1) * G]) for j in range(len(ps))]
        greedy = sum(r['c'] for r in run_eval(m, ps, 0, c['max_ans'], keep_text=False, strict=True)) / len(ps)
        row = dict(level=lv['name'], n=len(ps), sampled_pass=sum(hit) / len(hit), sampled_pass_padding_allowed=sum(loose) / len(loose),
                   padded=sum(padded) / len(padded), mixed_groups=sum(1 for h in hg if 0 < h < G) / len(hg),
                   allwrong_groups=sum(1 for h in hg if h == 0) / len(hg), greedy=greedy)
        rows.append(row)
        print(R, ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()), flush=True)
    res['runs'][R] = rows
json.dump(res, open(a.out, 'w'), indent=1)
