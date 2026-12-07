"""Post-hoc summary of runs from their per-step logs (no need to watch a job while it runs).
python tools/runstats.py RESULTS_DIR [--from-minute 0] [--json OUT]

Per run: speed (steps per minute, generation vs update time), signal metrics, coverage, unlock events, and the
signal-free check of phase 0 (does answer entropy still drift across stretches without any mixed group?)."""
import argparse, glob, json, os, statistics as st

ap = argparse.ArgumentParser()
ap.add_argument('dir'); ap.add_argument('--from-minute', type=float, default=0); ap.add_argument('--json', default='')
a = ap.parse_args()
out = {}
for path in sorted(glob.glob(os.path.join(a.dir, 'metrics-*.jsonl'))):
    tag = os.path.basename(path)[8:-6]
    M = [json.loads(l) for l in open(path)]
    M = [x for x in M if x['t'] >= a.from_minute * 60]
    if len(M) < 3:
        continue
    mean = lambda k: sum(x.get(k) or 0 for x in M) / len(M)
    dur = M[-1]['t'] - M[0]['t']
    # entropy drift across signal-free stretches of 16+ steps: last measured value before vs first after
    drifts, i = [], 0
    while i < len(M):
        if M[i]['n_keep'] == 0:
            j = i
            while j < len(M) and M[j]['n_keep'] == 0:
                j += 1
            if j - i >= 16 and i > 0 and j < len(M) and M[i - 1].get('ent_ans') is not None and M[j].get('ent_ans') is not None:
                drifts.append(M[j]['ent_ans'] - M[i - 1]['ent_ans'])
            i = j
        else:
            i += 1
    r = dict(steps=len(M), minutes=round(dur / 60, 1), steps_per_min=round(60 * (len(M) - 1) / max(1e-9, dur), 1),
             t_gen=round(mean('t_gen'), 3), t_train=round(mean('t_train'), 3),
             rollouts_M=round(M[-1].get('rollouts', 0) / 1e6, 3), top=M[-1]['top'],
             wgv=round(mean('wgv'), 4), mixed=round(mean('g_mixed'), 3), right=round(mean('g_right'), 3),
             wrong=round(mean('g_wrong'), 3), polish_of_mixed=round(mean('g_polish') / max(1e-9, mean('g_mixed')), 3),
             signal_free_steps=round(sum(1 for x in M if x['n_keep'] == 0) / len(M), 3),
             mb_skipped=round(sum(x.get('mb_skip', 0) for x in M) / max(1, sum(x.get('mb', 0) for x in M)), 3),
             stuck_max=max(x.get('stuck', 0) for x in M), cov=M[-1].get('cov'),
             zv_gshare=(lambda v: round(sum(v) / len(v), 3) if v else None)([x['zv_gshare'] for x in M if x.get('zv_gshare') is not None]),
             sigfree_stretches=len(drifts),
             sigfree_entropy_drift=(round(st.mean(drifts), 4) if drifts else None),
             mem_gib=round(max(x.get('mem', 0) for x in M), 2))
    cp = os.path.join(a.dir, f'curriculum-{tag}.jsonl')
    if os.path.exists(cp):
        ev = [json.loads(l) for l in open(cp)]
        r['events'] = [(e.get('kind', 'unlock'), e.get('level', e.get('unlocked')), round(e.get('rollouts', 0) / 1e6, 2) if 'rollouts' in e else e.get('step'),
                        round(e['pass_rate'], 3) if 'pass_rate' in e else None) for e in ev]
    out[tag] = r
    print(tag)
    for k, v in r.items():
        print(f'   {k}: {v}')
if a.json:
    json.dump(out, open(a.json, 'w'), indent=1)
