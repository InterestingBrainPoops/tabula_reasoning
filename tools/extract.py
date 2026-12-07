"""Turn a downloaded results directory into compact JSON for the results website.

usage: python tools/extract.py RESULTS_DIR SITE_DATA_DIR [--grotto grotto_history.json] [--label NAME]

Nothing is dropped silently: time series are bin-averaged (not subsampled), every eval record is
used for the error analysis, and the transcript browser gets a stratified sample of every source.
"""
import argparse, glob, gzip, json, math, os, random, re, sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from arith import human, TOKENS  # noqa: E402

RUN_ORDER = ['xs', 's', 'm', 'l', 'nt', 'lk']


def jl(path):
    op = gzip.open if path.endswith('.gz') else open
    out = []
    with op(path, 'rt') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut by a kill
    return out


def jload(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def rnd(x, k=4):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(x, k) if isinstance(x, float) else x


# ------------------------------------------------------------------ metrics: bin-averaged series
SCALARS = ['reward', 'frac_keep', 'n_extra', 'ent', 'ent_ans', 'ent_scr', 'c_ans', 'ans_target', 'ent_coef',
           'scratch', 'scratch_max', 'empty', 'trunc', 'loss', 'pg', 'clipfrac', 'kl', 'gnorm', 'lr',
           'probe', 'probe_chance', 'rps', 't_gen', 't_train', 'gen_len', 'mem']


def bin_metrics(M, nbins=900):
    if not M:
        return None
    tmax = max(m['t'] for m in M) or 1.0
    w = tmax / nbins
    bins = defaultdict(list)
    for m in M:
        bins[min(nbins - 1, int(m['t'] / w))].append(m)
    out = defaultdict(list)
    nlev = max(m['top'] for m in M) + 1
    lv_r, lv_s, lv_n = [], [], []
    for b in sorted(bins):
        g = bins[b]
        out['t'].append(round(sum(m['t'] for m in g) / len(g), 1))
        out['step'].append(g[-1]['step'])
        out['top'].append(max(m['top'] for m in g))
        for k in SCALARS:
            vals = [m[k] for m in g if isinstance(m.get(k), (int, float))]
            out[k].append(rnd(sum(vals) / len(vals)) if vals else None)
        # per-level reward / scratch / share of rollouts in this bin
        n = [0] * nlev
        r = [0.0] * nlev
        s = [0.0] * nlev
        for m in g:
            for lk, (cnt, mr, ms) in (m.get('lvl') or {}).items():
                i = int(lk)
                if i < nlev:
                    n[i] += cnt
                    r[i] += cnt * mr
                    s[i] += cnt * ms
        tot = sum(n) or 1
        lv_r.append([rnd(r[i] / n[i], 3) if n[i] else None for i in range(nlev)])
        lv_s.append([rnd(s[i] / n[i], 1) if n[i] else None for i in range(nlev)])
        lv_n.append([rnd(n[i] / tot, 3) for i in range(nlev)])
    out['lvl_reward'], out['lvl_scratch'], out['lvl_share'] = lv_r, lv_s, lv_n
    # last-known EMA per level, sampled per bin (pass-rate estimate used by the curriculum)
    ema = []
    for b in sorted(bins):
        e = bins[b][-1].get('ema') or []
        ema.append([rnd(x, 3) for x in e])
    out['ema'] = ema
    return dict(out)


def bin_hist(M, nb=160):
    H = [(m['t'], m['hist']) for m in M if m.get('hist')]
    if not H:
        return None
    tmax = max(t for t, _ in H) or 1.0
    w = tmax / nb
    acc = defaultdict(lambda: [0] * len(TOKENS))
    for t, h in H:
        a = acc[min(nb - 1, int(t / w))]
        for i, c in enumerate(h):
            a[i] += c
    rows = []
    for b in sorted(acc):
        a = acc[b]
        tot = sum(a) or 1
        rows.append(dict(t=round((b + .5) * w, 1), n=tot, f=[round(c / tot, 4) for c in a]))
    return rows


# ------------------------------------------------------------------ error analysis over eval records
OP_RE = re.compile(r'[+\-*/]')


def digits_lsb(n):
    return [int(c) for c in str(abs(n))[::-1]]


def classify(r):
    p, v = r.get('p'), r['v']
    if r.get('c'):
        return 'correct'
    if p is None:
        return 'truncated' if r.get('tr') else 'no answer'
    if abs(p) == abs(v):
        return 'sign'
    if len(str(abs(p))) != len(str(abs(v))):
        return 'length'
    nd = sum(1 for a, b in zip(digits_lsb(p), digits_lsb(v)) if a != b)
    return 'one digit' if nd == 1 else 'several digits'


def error_analysis(recs):
    """recs: eval records of one run/phase/budget."""
    kinds = defaultdict(int)
    pos_n, pos_bad = defaultdict(int), defaultdict(int)  # digit position (0 = units)
    op_n, op_c = defaultdict(int), defaultdict(int)
    nops_n, nops_c = defaultdict(int), defaultdict(int)
    vlen_n, vlen_c = defaultdict(int), defaultdict(int)
    mag = defaultdict(int)
    for r in recs:
        k = classify(r)
        kinds[k] += 1
        e = r.get('e') or ''
        ops = set(OP_RE.findall(e.replace('~', '')))
        for o in ops:
            op_n[o] += 1
            op_c[o] += r['c']
        nops_n[r.get('n', 0)] += 1
        nops_c[r.get('n', 0)] += r['c']
        L = len(str(abs(r['v'])))
        vlen_n[L] += 1
        vlen_c[L] += r['c']
        p = r.get('p')
        if p is not None and k in ('one digit', 'several digits', 'correct'):  # same-length answers only
            dv, dp = digits_lsb(r['v']), digits_lsb(p)
            for i in range(len(dv)):
                pos_n[i] += 1
                pos_bad[i] += int(i >= len(dp) or dp[i] != dv[i])
        if p is not None and not r['c']:
            mag[min(12, int(math.log10(abs(p - r['v']))))] += 1
    n = len(recs) or 1
    return dict(
        n=len(recs),
        kinds={k: v for k, v in kinds.items()},
        pos=[[i, pos_n[i], rnd(pos_bad[i] / pos_n[i], 3)] for i in sorted(pos_n)],
        ops={o: [op_n[o], rnd(op_c[o] / op_n[o], 3)] for o in sorted(op_n)},
        nops=[[k, nops_n[k], rnd(nops_c[k] / nops_n[k], 3)] for k in sorted(nops_n)],
        vlen=[[k, vlen_n[k], rnd(vlen_c[k] / vlen_n[k], 3)] for k in sorted(vlen_n)],
        mag=[[k, mag[k]] for k in sorted(mag)],
        acc=rnd(sum(r['c'] for r in recs) / n, 4),
    )


# ------------------------------------------------------------------ transcripts
def trec(run, src, step, t, r, **kw):
    e = r.get('e', '')
    s = r.get('s', '')
    big = lambda n: str(n) if isinstance(n, int) and abs(n) > 2 ** 53 else n  # keep exact digits in JSON
    d = dict(run=run, src=src, step=step, t=rnd(t, 1), e=e, h=r.get('h') or human(e), v=big(r.get('v')),
             p=big(r.get('p')) if not isinstance(r.get('p'), float) else None, c=int(bool(r.get('c', r.get('r', 0)))), s=s, hs=r.get('hs') or human(s),
             sl=r.get('sl', len(s)), tr=r.get('tr'), pr=rnd(r.get('pr'), 3))
    d.update(kw)
    return d


def stratified(items, key, cap, seed=0):
    """keep up to cap items, spread evenly over the groups given by key."""
    groups = defaultdict(list)
    for it in items:
        groups[key(it)].append(it)
    rng = random.Random(seed)
    for g in groups.values():
        rng.shuffle(g)
    out, i = [], 0
    keys = sorted(groups, key=str)
    while len(out) < cap and any(groups.values()):
        k = keys[i % len(keys)]
        if groups[k]:
            out.append(groups[k].pop())
        i += 1
        if i > 10 * cap + len(keys):
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--grotto', default=None, help='metrics_history JSON saved from projects_control_read')
    ap.add_argument('--label', default='main')
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    S = a.src
    report = jload(os.path.join(S, 'report.json'), {})
    plan = jload(os.path.join(S, 'plan.json'), report.get('plan'))
    runs = [r for r in RUN_ORDER if os.path.exists(os.path.join(S, f'meta-{r}.json'))]
    summary = dict(label=a.label, plan=plan, exit_codes=report.get('exit_codes'), killed=report.get('killed'),
                   resume_check=report.get('resume_check'), env=jload(os.path.join(S, 'env.json')), runs={},
                   tokens=TOKENS)
    errors, probes, curves, hists = {}, {}, {}, {}
    sizes = {}
    for R in runs:
        meta = jload(os.path.join(S, f'meta-{R}.json'), {})
        status = jload(os.path.join(S, f'status-{R}.json'), {})
        cur = jl(os.path.join(S, f'curriculum-{R}.jsonl')) if os.path.exists(os.path.join(S, f'curriculum-{R}.jsonl')) else []
        M = jl(os.path.join(S, f'metrics-{R}.jsonl'))
        evals = {}
        for tag in ('mid', 'final'):
            ej = jload(os.path.join(S, f'eval-{tag}-{R}.json'))
            if ej:
                evals[tag] = dict(step=ej.get('step'), t=ej.get('t'), summary=ej.get('summary'))
        log_tail = ''
        lp = os.path.join(S, f'log-{R}.txt')
        if os.path.exists(lp):
            with open(lp, errors='replace') as f:
                txt = f.read()
            log_tail = txt[-6000:]
        summary['runs'][R] = dict(
            params=meta.get('params'), cfg=meta.get('cfg'), levels=[l.get('name') for l in meta.get('levels', [])],
            level_specs=meta.get('levels'), status=status,
            curriculum=[dict(step=c['step'], t=rnd(c['t'], 1), unlocked=c['unlocked'], name=c['name'],
                             forced=c.get('forced', False),
                             ema_prev=rnd(c['ema'][c['unlocked'] - 1], 3) if c['unlocked'] > 0 else None,
                             cnt_prev=c['cnt'][c['unlocked'] - 1] if c['unlocked'] > 0 else None) for c in cur],
            steps=M[-1]['step'] + 1 if M else 0, t_rl=M[-1]['t'] if M else 0,
            rollouts=sum((m.get('n_keep', 0) * 0 + sum(v[0] for v in (m.get('lvl') or {}).values())) for m in M),
            evals=evals, log_tail=log_tail)
        sizes[R] = meta.get('params')
        curves[R] = bin_metrics(M)
        hists[R] = bin_hist(M)
        P = jl(os.path.join(S, f'probe-{R}.jsonl')) if os.path.exists(os.path.join(S, f'probe-{R}.jsonl')) else []
        probes[R] = [dict(step=p['step'], t=rnd(p['t'], 1), tag=p.get('tag'), ood=rnd(p.get('ood_acc'), 3),
                          g={k: [rnd(v['acc'], 3), rnd(v['scratch'], 1), rnd(v['trunc'], 3), rnd(v.get('probe'), 3)]
                             for k, v in p['groups'].items()}) for p in P]
        # ---- eval records: error analysis on all, browser sample
        errors[R] = {}
        browse = []
        for tag in ('mid', 'final'):
            pth = os.path.join(S, f'eval-{tag}-{R}.jsonl.gz')
            if not os.path.exists(pth):
                continue
            ER = jl(pth)
            by_b = defaultdict(list)
            for r in ER:
                by_b[r['budget']].append(r)
            errors[R][tag] = {}
            for b, rs in by_b.items():
                ea = error_analysis(rs)
                # also per cell
                byc = defaultdict(list)
                for r in rs:
                    byc[r['cell']].append(r)
                ea['cells'] = {c: dict(kinds=error_analysis(v)['kinds'], n=len(v)) for c, v in byc.items()}
                errors[R][tag][str(b)] = ea
            st = evals.get(tag, {}).get('step')
            et = evals.get(tag, {}).get('t')
            pick = stratified(ER, lambda r: (r['budget'], r['cell'], r['c']), cap=1400 if tag == 'final' else 500,
                              seed=hash(R) & 0xffff)
            browse += [trec(R, f'eval-{tag}', st, et, r, cell=r['cell'], budget=r['budget']) for r in pick]
        # ---- training samples (sampled rollouts, temperature 1)
        smp = []
        sp = os.path.join(S, f'samples-{R}.jsonl.gz')
        if os.path.exists(sp):
            for blk in jl(sp):
                for x in blk['samples']:
                    smp.append(trec(R, 'train', blk['step'], blk['t'], dict(x, c=x.get('r', 0) > 0), lvl=x.get('lvl'),
                                    grp=rnd(x.get('grp_mean'), 3)))
        tmax = max([x['t'] or 0 for x in smp] or [1]) or 1
        browse += stratified(smp, lambda x: (int(10 * (x['t'] or 0) / (tmax + 1e-9)), x['lvl'], x['c']), cap=1800, seed=1)
        # ---- periodic greedy transcripts (fresh problems at levels <= top+2) - keep all
        tp = os.path.join(S, f'transcripts-{R}.jsonl.gz')
        if os.path.exists(tp):
            for blk in jl(tp):
                for r in blk['recs']:
                    browse.append(trec(R, 'greedy', blk['step'], blk['t'], r, lvl=r.get('lvl'), tag=blk.get('tag')))
        with open(os.path.join(a.dst, f'transcripts-{R}.json'), 'w') as f:
            f.write('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in browse) + '\n]\n')
        summary['runs'][R]['n_transcripts'] = len(browse)
    summary['sizes'] = sizes
    if a.grotto and os.path.exists(a.grotto):
        summary['grotto'] = jload(a.grotto)
    for name, obj in (('summary', summary), ('curves', curves), ('hists', hists), ('probes', probes), ('errors', errors)):
        with open(os.path.join(a.dst, f'{name}.json'), 'w') as f:
            json.dump(obj, f, separators=(',', ':'))
    for fn in sorted(os.listdir(a.dst)):
        print(f'{fn:28s} {os.path.getsize(os.path.join(a.dst, fn)) / 1024:9.1f} KiB')


if __name__ == '__main__':
    main()
