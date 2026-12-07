"""One run: GRPO from random init with an adaptive curriculum, logging everything.

python grpo.py --run SIZE --out DIR --rl-end EPOCH --end EPOCH [--mid EPOCH] [--resume PATH] [--preflight]
               [--arm ARM --seed N --rollout-budget N]

Without --arm this is the v5 run of job a230c6d5. With --arm the config comes from configs.ARMS (changes 0-6
of the 2026-12-06 next-run brief, each behind its own flag) and every output file carries arm, size and seed.
"""
import argparse, gzip, json, math, os, random, sys, time
from collections import Counter
import torch
import arith
from arith import (eval_grid, make_problem, encode, THINK, ETHINK, parse_answer,
                   probe_score, human, intermediates, V, TOKENS, level_list, ans_len, bucket_key)
from configs import run_cfg, run_tag
from frontier import Frontier, PROBE
from model import GPT, generate, seq_logprobs, LEARN_STATES


def now():
    return time.time()


class JL:
    """append-only jsonl (optionally gzip) writer with flush."""
    def __init__(self, path, gz=False):
        self.f = gzip.open(path, 'at') if gz else open(path, 'a', buffering=1)

    def w(self, obj):
        self.f.write(json.dumps(obj, separators=(',', ':')) + '\n')
        self.f.flush()


def atomic_json(path, obj):
    tmp = os.path.join(os.path.dirname(path), '.' + os.path.basename(path) + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    for k in range(20):  # on Windows the replace fails while run_sweep has the file open
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)


def atomic_save(obj, path):
    tmp = os.path.join(os.path.dirname(path), '.' + os.path.basename(path) + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Curriculum:
    """v5 level sampler and (auto=True) v5 unlock rule: fast level average >= thresh, or the stall failsafe."""
    def __init__(self, levels, thresh, min_n, stall_n=None, stall_thresh=None, auto=True):
        self.levels, self.n, self.thresh, self.min_n = levels, len(levels), thresh, min_n
        self.stall_n, self.stall_thresh, self.auto = stall_n, stall_thresh, auto
        self.top = 0
        self.ema = [0.0] * self.n
        self.cnt = [0] * self.n
        self.events = []

    def weights(self):
        w = []
        for i in range(self.top + 1):
            p = self.ema[i]
            wi = 0.05 if p > 0.97 else 0.2 + 4 * p * (1 - p)
            if i == self.top:
                wi = max(wi, 1.0)
            w.append(wi)
        return w

    def sample(self, k, rng):
        return rng.choices(range(self.top + 1), weights=self.weights(), k=k)

    def update(self, lvl, rewards, step, t):
        m = len(rewards)
        r = sum(rewards) / m
        a = min(0.5, m / 400) if self.cnt[lvl] > 200 else min(0.5, m / max(1, self.cnt[lvl] + m))
        self.ema[lvl] += a * (r - self.ema[lvl])
        self.cnt[lvl] += m
        if not self.auto:
            return None
        normal = self.ema[lvl] >= self.thresh and self.cnt[lvl] >= self.min_n
        # failsafe: a long plateau at a decent pass rate unlocks anyway (flagged as forced)
        forced = (not normal and self.stall_n is not None and self.cnt[lvl] >= self.stall_n
                  and self.ema[lvl] >= self.stall_thresh)
        if lvl == self.top and self.top < self.n - 1 and (normal or forced):
            self.top += 1
            ev = dict(step=step, t=t, unlocked=self.top, name=self.levels[self.top]['name'],
                      ema=list(self.ema), cnt=list(self.cnt), forced=bool(forced))
            self.events.append(ev)
            return ev
        return None

    def state(self):
        return dict(top=self.top, ema=self.ema, cnt=self.cnt, events=self.events)

    def load(self, s):
        self.top, self.ema, self.cnt, self.events = s['top'], s['ema'], s['cnt'], s['events']


def scratch_str(ids):
    return ''.join(TOKENS[i] for i in ids)


def run_eval(model, problems, budget, max_ans, batch=1024, keep_text=True, min_scratch=0, dig_off=0, strict=False):
    """greedy eval. returns per-problem records."""
    model.eval()
    recs = []
    for i in range(0, len(problems), batch):
        ch = problems[i:i + batch]
        prompts = [encode(p['expr']) + [THINK] for p in ch]
        out = generate(model, prompts, budget, [0] * len(ch), [dig_off] * len(ch), greedy=True, max_ans=max_ans,
                       min_scratch=min(min_scratch, budget))
        gen = out['gen'].tolist()
        st = out['states'].tolist()
        for p, g, s in zip(ch, gen, st):
            scr, ans, ended = parse_answer(g, strict)
            inter = intermediates(p['tree'])
            pr = probe_score(scr, inter)
            r = dict(c=int(ans == p['value']), p=ans, v=p['value'], sl=len(scr), tr=int(5 in s),
                     pr=pr, n=p['nops'], d=p['depth'])
            if keep_text:
                r['e'] = p['expr']
                r['s'] = scratch_str(scr)
            recs.append(r)
    model.train()
    return recs


def summarize(recs):
    n = len(recs)
    if n == 0:
        return {}
    prs = [r['pr'] for r in recs if r['pr'] is not None]
    return dict(n=n, acc=sum(r['c'] for r in recs) / n, scratch=sum(r['sl'] for r in recs) / n,
                trunc=sum(r['tr'] for r in recs) / n, probe=(sum(prs) / len(prs)) if prs else None)


def strata(recs, probs, multi_digit):
    """accuracy by answer length (tokens, sign included) and, on multi-digit levels, by stratum; plus two
    diagnostics that never feed the loss: units-digit accuracy and the share with the right number of digits."""
    n = max(1, len(recs))
    by_len, by_b = {}, {}
    units = digs = 0
    for r, p in zip(recs, probs):
        d = by_len.setdefault(str(ans_len(r['v'])), [0, 0])
        d[0] += 1
        d[1] += r['c']
        if isinstance(r['p'], int):
            units += abs(r['p']) % 10 == abs(r['v']) % 10
            digs += len(str(abs(r['p']))) == len(str(abs(r['v'])))
        if multi_digit:
            d = by_b.setdefault(str(bucket_key(p)), [0, 0])
            d[0] += 1
            d[1] += r['c']
    out = dict(n=len(recs), acc=sum(r['c'] for r in recs) / n, units=units / n, digits_ok=digs / n, by_len=by_len)
    if multi_digit:
        out['by_bucket'] = by_b
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='model size (a key of configs.RUNS)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--rl-end', type=float, required=True)
    ap.add_argument('--end', type=float, required=True)
    ap.add_argument('--mid', type=float, default=0)
    ap.add_argument('--resume', default='')
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--arm', default='')
    ap.add_argument('--var', default='', help='a key of configs.VARIANTS (preflight tuning)')
    ap.add_argument('--rollout-budget', type=int, default=0)
    ap.add_argument('--set', default='', help='config overrides as JSON, e.g. {"zv_weight":0.1}')
    a = ap.parse_args()
    arm = a.arm or None
    over = json.loads(a.set) if a.set else {}
    if a.rollout_budget:
        over['rollout_budget'] = a.rollout_budget
    cfg = run_cfg(a.run, arm, a.var or None, **over)
    if a.preflight:
        cfg.update(ckpt_every=240, snap_every=300, probe_every=180, transcript_every=240,
                   eval_n=48, eval_n_mid=16, level_eval_every=300)
    out = a.out
    R = run_tag(a.run, arm, a.seed, a.var or None)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    smoke = bool(os.environ.get('ARITH_SMOKE'))
    if smoke:
        cfg.update(prompts_per_step=8, group=4, budget=min(cfg['budget'], 12), eval_n=4, eval_n_mid=2,
                   probe_every=20, transcript_every=20, ckpt_every=15, snap_every=25, unlock_min=16,
                   fr_bucket_init=300, fr_entry_n=64, fr_bucket_min_rollouts=64, level_eval_every=20,
                   level_eval_n=4, gshare_every=3, fr_confirm_every=5)
        if cfg['fr_stall_open']:
            cfg['fr_stall_open'] = 300
    torch.backends.cuda.matmul.allow_tf32 = True
    # v5 runs keep their seed rule; arm runs fold arm, size and seed in
    seed = a.seed + sum(map(ord, R)) * 7919 if arm is None else a.seed * 1000003 + sum(map(ord, R)) * 7919
    rng = random.Random(seed)
    torch.manual_seed(seed)
    levels = level_list(cfg['levels'])
    NL = len(levels)

    model = GPT(cfg['d'], cfg['L'], cfg['H']).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], betas=(0.9, 0.95), weight_decay=cfg['wd'],
                            fused=(dev == 'cuda'))
    G, NP = cfg['group'], cfg['prompts_per_step']
    cov_unlock = cfg['unlock'] == 'coverage'
    cur = Curriculum(levels, cfg['unlock_thresh'], cfg['unlock_min'], cfg.get('stall_rollouts'),
                     cfg.get('stall_thresh'), auto=not cov_unlock)
    fr = Frontier(levels, G, cfg, seed)
    c_ans = cfg['ans_ent_coef0']  # adaptive coefficient of the answer-token entropy floor
    c_lvl = [cfg['ans_ent_coef0']] * NL  # ... one per level when ans_ent_scope == 'level'
    step, t_start = 0, now()
    rl_start = t_start
    rollouts = tokens = 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        cur.load(ck['cur'])
        step = ck['step']
        rl_start = ck.get('rl_start', t_start)
        c_ans = ck.get('c_ans', c_ans)
        c_lvl = ck.get('c_lvl', c_lvl)
        rollouts = ck.get('rollouts', step * NP * G)
        tokens = ck.get('tokens', 0)
        if 'fr' in ck:
            fr.load(ck['fr'])
        rng.setstate(ck['py_rng'])
        torch.set_rng_state(ck['torch_rng'].cpu())
        print(f'[{R}] resumed from {a.resume} at step {step}, top level {cur.top}', flush=True)

    try:
        import buildinfo
        commit = buildinfo.COMMIT
    except Exception:
        commit = os.environ.get('ARITH_COMMIT')
    meta = dict(run=R, size=a.run, arm=arm, var=a.var or None, seed=a.seed, rng_seed=seed, commit=commit, cfg=cfg,
                params=model.n_params(), levels=levels, grid=[g[:4] for g in eval_grid()],
                tracked=[len(fr.items[i]) if fr.tracked(i) else None for i in range(NL)],
                vocab=TOKENS, torch=torch.__version__, start=t_start, rl_end=a.rl_end, end=a.end,
                resumed_from=a.resume or None, resume_step=step)
    atomic_json(os.path.join(out, f'meta-{R}.json'), meta)
    print(f'[{R}] params={model.n_params():,} commit={commit} cfg={cfg}', flush=True)

    mlog = JL(os.path.join(out, f'metrics-{R}.jsonl'))
    slog = JL(os.path.join(out, f'samples-{R}.jsonl.gz'), gz=True)
    clog = JL(os.path.join(out, f'curriculum-{R}.jsonl'))
    plog = JL(os.path.join(out, f'probe-{R}.jsonl'))
    tlog = JL(os.path.join(out, f'transcripts-{R}.jsonl.gz'), gz=True)
    llog = JL(os.path.join(out, f'leveleval-{R}.jsonl'))
    xlog = JL(os.path.join(out, f'exhaustive-{R}.jsonl.gz'), gz=True)

    # fixed probe set (same problems all training long, identical across runs)
    prng = random.Random(1234)
    probe_set = []
    for i, lv in enumerate(levels):
        for _ in range(32):
            p = make_problem(prng, lv)
            p['grp'] = f'L{i}'
            probe_set.append(p)
    for name, axis, val, ind, spec in eval_grid():
        if name in ('ops8', 'ops12', 'dig4', 'dig5', 'depth3', 'mixed_ood'):
            for _ in range(32):
                p = make_problem(prng, spec)
                p['grp'] = name
                probe_set.append(p)
    # 512 fresh problems per level (the first 13 levels of the v5 list match tools/level_eval.py)
    lrng = random.Random(4321)
    level_probs = []
    for lv in levels:
        ps = []
        while len(ps) < cfg['level_eval_n']:
            p = make_problem(lrng, lv)
            if p is not None:
                ps.append(p)
        level_probs.append(ps)

    budget = cfg['budget']
    strict = cfg['canonical_answers']
    last_ckpt = last_snap = last_probe = last_tr = last_lev = now()
    mid_done = a.mid <= 0
    status = dict(run=R, phase='rl', step=step, top=cur.top)
    ood_acc = None
    total_rl = max(1.0, a.rl_end - rl_start)
    rb = cfg['rollout_budget']
    by_rollouts = cfg['sched'] == 'rollouts' and rb > 0

    def progress():
        """fraction of the run that the schedules see: elapsed time (v5) or rollouts seen."""
        return rollouts / rb if by_rollouts else (now() - rl_start) / total_rl

    def lr_at(frac):
        if step < cfg['warmup_steps']:
            return cfg['lr'] * (step + 1) / cfg['warmup_steps']
        if frac > cfg['lr_decay_start']:
            return cfg['lr'] * (1 - 0.9 * min(1.0, (frac - cfg['lr_decay_start']) / (1 - cfg['lr_decay_start'])))
        return cfg['lr']

    def ev_eval(probs, **kw):
        return run_eval(model, probs, budget, cfg['max_ans'], min_scratch=cfg['min_scratch'], strict=strict, **kw)

    def do_probe(tag):
        nonlocal ood_acc
        t0 = now()
        ps = probe_set if not smoke else probe_set[::40]
        recs = ev_eval(ps, keep_text=False)
        groups = {}
        for p, r in zip(ps, recs):
            groups.setdefault(p['grp'], []).append(r)
        res = {k: summarize(v) for k, v in groups.items()}
        ood = [res[k]['acc'] for k in ('ops8', 'dig4', 'depth3') if k in res]
        ood_acc = sum(ood) / len(ood) if ood else None
        plog.w(dict(step=step, t=now() - rl_start, tag=tag, groups=res, ood_acc=ood_acc, secs=now() - t0))

    def do_transcripts(tag):
        trng = random.Random(step)
        probs = []
        for i in range(min(NL, cur.top + 3)):
            for _ in range(4):
                p = make_problem(trng, levels[i])
                p['lvl'] = i
                probs.append(p)
        recs = ev_eval(probs)
        for p, r in zip(probs, recs):
            r.update(lvl=p['lvl'], h=human(p['expr']), hs=human(r['s']))
        tlog.w(dict(step=step, t=now() - rl_start, tag=tag, recs=recs))

    def do_level_eval(tag):
        """512 greedy problems per level with strata, and every problem of every tracked level."""
        t0 = now()
        rows = []
        for i, ps in enumerate(level_probs):
            recs = ev_eval(ps, keep_text=False)
            rows.append(dict(level=i, name=levels[i]['name'], scratch=sum(r['sl'] for r in recs) / len(recs),
                             **strata(recs, ps, levels[i]['digits'] >= 2)))
        llog.w(dict(step=step, t=now() - rl_start, rollouts=rollouts, tokens=tokens, tag=tag, levels=rows,
                    secs=now() - t0))
        t0 = now()
        ex = []
        for i in range(NL):
            if fr.tracked(i):
                ps = fr.probs[i]
                recs = ev_eval(ps, keep_text=False)
                ex.append(dict(level=i, name=levels[i]['name'], n=len(ps), acc=sum(r['c'] for r in recs) / len(ps),
                               items=[[human(p['expr']), r['v'], r['p']] for p, r in zip(ps, recs)]))
        xlog.w(dict(step=step, t=now() - rl_start, rollouts=rollouts, tag=tag, levels=ex, secs=now() - t0))

    def confirm(li):
        recs = ev_eval(fr.probs[li], keep_text=False)
        return sum(r['c'] for r in recs) / len(recs)

    def full_eval(tag, n):
        budgets = [0] if budget == 0 else [budget, 2 * budget, 0]
        grid = eval_grid()
        erng = random.Random(777)
        problems = {name: [make_problem(erng, spec) for _ in range(n)] for name, *_r, spec in grid}
        summary = {}
        path = os.path.join(out, f'eval-{tag}-{R}.jsonl.gz')
        with gzip.open(path, 'wt') as f:
            for b in budgets:
                flat = [(name, p) for name, *_r, spec in grid for p in problems[name]]
                flat.sort(key=lambda x: len(x[1]['expr']))  # less padding per batch
                recs_all = run_eval(model, [p for _, p in flat], b, cfg['max_ans'], batch=2048,
                                    min_scratch=cfg['min_scratch'], strict=strict)
                by = {}
                for (name, _), r in zip(flat, recs_all):
                    by.setdefault(name, []).append(r)
                for name, axis, val, ind, spec in grid:
                    recs = by.get(name, [])
                    summary[f'{name}@{b}'] = dict(summarize(recs), cell=name, axis=axis, val=val, ind=ind, budget=b)
                    for r in recs:
                        r.update(cell=name, budget=b)
                        f.write(json.dumps(r, separators=(',', ':')) + '\n')
        atomic_json(os.path.join(out, f'eval-{tag}-{R}.json'), dict(step=step, t=now() - rl_start, summary=summary))
        return summary

    def save_ckpt():
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), cur=cur.state(), step=step,
                         rl_start=rl_start, py_rng=rng.getstate(), torch_rng=torch.get_rng_state(), cfg=cfg,
                         c_ans=c_ans, c_lvl=c_lvl, fr=fr.state(), rollouts=rollouts, tokens=tokens),
                    os.path.join(out, f'checkpoint-{R}.pt'))

    def write_status(extra):
        status.update(extra)
        status.update(step=step, top=cur.top, top_name=levels[cur.top]['name'], ood_acc=ood_acc,
                      ema=[round(x, 4) for x in cur.ema[:cur.top + 1]], rollouts=rollouts, updated=now())
        atomic_json(os.path.join(out, f'status-{R}.json'), status)

    def log_event(ev):
        ev = dict(step=step, t=now() - rl_start, rollouts=rollouts, **ev)
        clog.w(ev)
        if ev.get('kind') in ('open', 'mastered', 'probe', 'stall', 'stall-open') or ev.get('warn'):
            print(f'[{R}] step {step} {ev.get("kind")} L{ev.get("level")} {ev.get("name")} '
                  + ' '.join(f'{k}={ev[k]:.3f}' for k in ('coverage', 'greedy', 'pass_rate') if k in ev), flush=True)

    do_probe('init')
    model.train()
    rew_hist = []
    scope = cfg['ans_ent_scope']
    zv_lo, zv_hi = cfg['zv_b']
    while now() < a.rl_end and not (rb > 0 and rollouts >= rb):
        t0 = now()
        pools = None
        if cfg['sampler'] == 'variance':
            problems, items, pools = fr.sample(NP, rng)
        else:
            lvls = cur.sample(NP, rng)
            if cov_unlock:  # the probe-status level gets the probe share of prompts
                pl = [i for i in range(NL) if fr.status[i] == PROBE]
                if pl:
                    lvls = [pl[0] if rng.random() < cfg['fr_split'][2] else lv for lv in lvls]
            problems = []
            for lv in lvls:
                p = None
                while p is None:
                    p = make_problem(rng, levels[lv])
                p['lvl'] = lv
                problems.append(p)
            items = [fr.item_of(p['lvl'], p) for p in problems]
        # waste: prompts spent on problems the tracker already counts as solved (ph > 0.9 before this step)
        waste = sum(1 for i in items if i is not None and fr.visits[i] and fr.ph[i] > 0.9) / NP
        prompts = [encode(p['expr']) + [THINK] for p in problems for _ in range(G)]
        B = len(prompts)
        pos_off = [rng.randrange(cfg['pos_off_max']) for _ in range(NP) for _ in range(G)]
        dig_off = [rng.randrange(cfg['dig_off_max']) for _ in range(NP) for _ in range(G)]
        model.eval()
        ro = generate(model, prompts, budget, pos_off, dig_off, temperature=cfg['temperature'],
                      max_ans=cfg['max_ans'], min_scratch=cfg['min_scratch'], vec_prompt=cfg['vec_prompt'])
        model.train()
        t_gen = now() - t0
        gen = ro['gen'].tolist()
        sts = ro['states']
        rewards, scr_lens, ans_ok, truncs = [], [], [], []
        parsed = []
        for i, g in enumerate(gen):
            scr, ans, ended = parse_answer(g, strict)
            pv = problems[i // G]['value']
            rewards.append(1.0 if ans == pv else 0.0)
            scr_lens.append(len(scr))
            parsed.append((scr, ans))
        truncs = (sts == 5).any(1).float().tolist()
        rollouts += B
        tokens += int((sts != 4).sum())
        # per-group outcomes: the tracker, the signal metrics and the curriculum all read these
        hits = [int(sum(rewards[j * G:(j + 1) * G])) for j in range(NP)]
        tops = [Counter(a_ for _, a_ in parsed[j * G:(j + 1) * G]).most_common(1)[0][0] for j in range(NP)]
        for ev in fr.update(items, hits, tops, rollouts):
            log_event(ev)
        lvl_stats, lvl_g = {}, {}
        unlocks = []
        for j, p in enumerate(problems):
            rs = rewards[j * G:(j + 1) * G]
            d = lvl_stats.setdefault(p['lvl'], [0, 0.0, 0.0])
            d[0] += G
            d[1] += sum(rs)
            d[2] += sum(scr_lens[j * G:(j + 1) * G])
            q = hits[j] / G
            e = lvl_g.setdefault(p['lvl'], [0, 0.0, 0, 0, 0])  # groups, sum p(1-p), mixed, all-right, all-wrong
            e[0] += 1
            e[1] += q * (1 - q)
            e[2] += 0 < hits[j] < G
            e[3] += hits[j] == G
            e[4] += hits[j] == 0
        for lv, (n_, s_, sl_) in lvl_stats.items():
            ev = cur.update(lv, [s_ / n_] * n_, step, now() - rl_start)
            if ev:
                unlocks.append(ev)
                clog.w(ev)
                print(f'[{R}] step {step} unlocked L{ev["unlocked"]} {ev["name"]}', flush=True)
        if cov_unlock:
            for ev in fr.advance(rollouts, step, confirm):
                log_event(ev)
            cur.top = fr.top()
        else:
            fr.set_open(cur.top)
        # advantages (Dr. GRPO: r - group mean, no std). Zero-variance groups carry no policy gradient
        # unless zv_mode gives them a fixed advantage against the level's running pass rate.
        r_t = torch.tensor(rewards, device=dev).view(NP, G)
        hit_t = r_t.sum(1)
        adv = (r_t - r_t.mean(1, keepdim=True))
        keep_g = (r_t.max(1).values != r_t.min(1).values)
        zv_g = torch.zeros_like(keep_g)
        if cfg['zv_mode'] != 'off':
            b_t = torch.tensor([min(zv_hi, max(zv_lo, fr.rate[p['lvl']])) for p in problems], device=dev)
            zv_g = hit_t == 0
            adv = torch.where(zv_g[:, None], -b_t[:, None].expand(NP, G), adv)
            if cfg['zv_mode'] == 'both':
                right_g = hit_t == G
                adv = torch.where(right_g[:, None], (1 - b_t)[:, None].expand(NP, G), adv)
                zv_g = zv_g | right_g
        keep = keep_g[:, None].expand(NP, G).reshape(-1)
        zvr = zv_g[:, None].expand(NP, G).reshape(-1)
        pgr = keep | zvr  # rollouts that carry policy gradient
        adv = adv.reshape(-1)
        n_keep, n_zv = int(keep.sum()), int(zvr.sum())
        stats = dict(loss=0.0, pg=0.0, ent=0.0, clipfrac=0.0, kl=0.0, gnorm=0.0)
        t1 = now()
        frac = progress()
        lr = lr_at(frac)
        for g_ in opt.param_groups:
            g_['lr'] = lr
        ent_coef = cfg['ent_coef'] * max(0.0, 1 - frac / cfg['ent_decay_frac'])
        ans_target = cfg['ans_ent_target0'] + (cfg['ans_ent_target1'] - cfg['ans_ent_target0']) * min(1.0, frac)

        seq, pos, dpos, valid = ro['seq'], ro['pos'], ro['dpos'], ro['valid']
        states, P = ro['states'], ro['P']
        lmask_all = torch.zeros_like(states, dtype=torch.bool)
        for s_ in LEARN_STATES:
            lmask_all |= states == s_
        amask_all = (states >= 1) & (states <= 3)  # answer tokens
        smask_all = (states == 0) | (states == 7)  # scratch tokens
        pmask_all = lmask_all & pgr[:, None]  # tokens carrying policy gradient
        glen = (states != 4).sum(1)  # generated (non-pad) length per rollout

        def micro_batches(ids):
            """length-sorted micro-batches, each trimmed to its own longest rollout."""
            ids = ids[torch.argsort(glen[ids], descending=True)]
            lens = glen[ids].tolist()
            out_, i_ = [], 0
            while i_ < len(ids):
                Lg = max(1, lens[i_])
                m_ = max(8, cfg['tok_per_micro'] // (P + Lg))
                out_.append((ids[i_:i_ + m_], Lg))
                i_ += m_
            return out_

        def lp_for(ii, Lg, need_ent):
            E = P + Lg
            return seq_logprobs(model, seq[ii, :E], pos[ii, :E], dpos[ii, :E], valid[ii, :E],
                                states[ii, :Lg], P, need_entropy=need_ent)

        old = torch.zeros(states.shape, device=dev)
        # entropy-bonus coefficient per rollout
        cent = torch.full((B,), c_ans, device=dev)
        ent_lvl = {}
        if scope == 'off':
            cent.zero_()
        elif scope == 'level':
            # answer entropy of every rollout, per level; the floor only acts on levels below target that
            # are not yet passing, and never on items the tracker already counts as solved
            ent_all = torch.zeros(states.shape, device=dev)
            with torch.no_grad():
                for ii, Lg in micro_batches(torch.arange(B, device=dev)):
                    lp, en = lp_for(ii, Lg, True)
                    old[ii, :Lg] = lp
                    ent_all[ii, :Lg] = en
            e_roll = (ent_all * amask_all).sum(1).view(NP, G).sum(1).tolist()
            n_roll = amask_all.sum(1).view(NP, G).sum(1).tolist()
            acc_ = {}
            for j, p in enumerate(problems):
                d = acc_.setdefault(p['lvl'], [0.0, 0])
                d[0] += e_roll[j]
                d[1] += n_roll[j]
            gate = []
            for lv, (e_, n_) in acc_.items():
                ent_lvl[lv] = e_ / max(1, n_)
                c_lvl[lv] = float(min(cfg['ans_ent_cmax'], max(cfg['ans_ent_cmin'],
                                  c_lvl[lv] * math.exp(cfg['ans_ent_lr'] * (ans_target - ent_lvl[lv]) / ans_target))))
            low = {lv: ent_lvl[lv] < ans_target and fr.level_mean(lv) < 0.9 for lv in ent_lvl}
            for j, p in enumerate(problems):
                lv = p['lvl']
                on = low[lv] and not (items[j] is not None and fr.ph[items[j]] > 0.9)
                gate.append(c_lvl[lv] if on else 0.0)
            cent = torch.tensor(gate, device=dev)[:, None].expand(NP, G).reshape(-1)
        # rollouts trained on: every one with policy gradient, plus up to B/4 that only carry an entropy term
        has_ent = (cent > 0) | ((smask_all.any(1)) & (ent_coef > 0)) if scope != 'batch' else torch.ones_like(pgr)
        nonkeep = ((~pgr) & has_ent).nonzero()[:, 0]
        n_extra = min(len(nonkeep), B // 4)
        extra = nonkeep[torch.randperm(len(nonkeep), device=dev)[:n_extra]]
        ent_ans_m = ent_scr_m = None
        n_skip = n_mb = 0
        zv_gshare = None
        if n_keep + n_zv + n_extra > 0:
            idx = torch.cat([pgr.nonzero()[:, 0], extra])
            perm = idx[torch.randperm(len(idx), device=dev)]
            if scope != 'level':
                # old log-probs (same numerics as the update forward)
                with torch.no_grad():
                    for ii, Lg in micro_batches(perm):
                        lp, _ = lp_for(ii, Lg, False)
                        old[ii, :Lg] = lp
            mbs = perm.chunk(cfg['minibatches'])
            # policy-gradient weight of every token: one mean per term (mixed groups | zero-variance groups)
            # and, with loss_norm == 'segment', per segment (answer | scratch) inside each minibatch
            Wtok = torch.zeros(states.shape, device=dev)
            Wroll = torch.zeros(B, device=dev)  # zv_sat == 'answer': weight of each all-wrong rollout
            sat_answer = cfg['zv_sat'] == 'answer'
            negr = zvr & (adv < 0)
            for mb in mbs:
                n_ = int(negr[mb].sum())
                if n_:
                    Wroll[mb] = cfg['zv_weight'] / n_
                pm = pmask_all[mb]
                Wm = torch.zeros(pm.shape, device=dev)
                for is_zv in (False, True):
                    base = pm & (zvr[mb] == is_zv)[:, None]
                    coef = cfg['zv_weight'] if is_zv else 1.0
                    segs = [(amask_all[mb], 1.0), (smask_all[mb], cfg['scratch_weight'])] \
                        if cfg['loss_norm'] == 'segment' else [(None, 1.0)]
                    for seg, sw in segs:
                        m_ = base if seg is None else base & seg
                        n_ = int(m_.sum())
                        if n_:
                            Wm[m_] = coef * sw / n_
                Wtok[mb] = Wm

            def pg_loss(ii, Lg, lp, W, Wr):
                lm = pmask_all[ii, :Lg]
                lpo = old[ii, :Lg]
                ratio = torch.exp((lp - lpo).masked_fill(~lm, 0.0))
                A = adv[ii][:, None]
                pg = -torch.minimum(ratio * A, ratio.clamp(1 - cfg['clip_lo'], 1 + cfg['clip_hi']) * A)
                if sat_answer:
                    # all-wrong groups: -b*log(1-P), P = probability of the whole sampled answer. Only the whole
                    # answer is known to be wrong. The push scales with P, so a confident wrong answer is pushed
                    # hardest, and inside it the least certain token moves most. The plain form's push scales
                    # with (1-p) and vanishes there. Stop as the clip does: once P has fallen by clip_lo.
                    ng = negr[ii]
                    am = amask_all[ii, :Lg] & lm
                    la = lp.masked_fill(~am, 0.0).sum(1)
                    lao = lpo.masked_fill(~am, 0.0).sum(1)
                    sat = adv[ii] * torch.log1p(-la.exp().clamp(max=1 - 1e-6))
                    live = (la - lao).detach() >= math.log(1 - cfg['clip_lo'])
                    sat = torch.where(live, sat, sat.detach())
                    return (pg.masked_fill(ng[:, None], 0.0) * W).sum() + (sat * Wr * ng).sum(), ratio, lm, lpo
                if cfg['zv_sat']:  # 'token': the same form on each token separately
                    neg = (A < 0) & zvr[ii][:, None]
                    sat = A * torch.log1p(-lp.exp().clamp(max=1 - 1e-6))
                    live = ratio.detach() >= 1 - cfg['clip_lo']
                    pg = torch.where(neg, torch.where(live, sat, sat.detach()), pg)
                return (pg * W).sum(), ratio, lm, lpo

            def term_gnorm(mb, sel):
                """gradient norm of one term of the policy loss on one minibatch (measurement only)."""
                opt.zero_grad(set_to_none=True)
                for ii, Lg in micro_batches(mb):
                    lp, _ = lp_for(ii, Lg, False)
                    l_, *_ = pg_loss(ii, Lg, lp, Wtok[ii, :Lg] * (zvr[ii] == sel)[:, None], Wroll[ii] * sel)
                    l_.backward()
                return math.sqrt(sum(float((p_.grad ** 2).sum()) for p_ in model.parameters() if p_.grad is not None))

            n_upd = 0
            ea_sum = es_sum = 0.0
            ea_n = es_n = 0
            for mb in mbs:
                n_mb += 1
                npg = int(pmask_all[mb].sum())
                if cfg['skip_signal_free'] and npg == 0:
                    n_skip += 1  # nothing but the entropy term: no optimizer step (change 0)
                    continue
                if (zv_gshare is None and cfg['zv_mode'] != 'off' and step % cfg['gshare_every'] == 0
                        and bool((pmask_all[mb] & zvr[mb][:, None]).any()) and bool((pmask_all[mb] & keep[mb][:, None]).any())):
                    g_mix, g_zv = term_gnorm(mb, False), term_gnorm(mb, True)
                    zv_gshare = g_zv / max(1e-12, g_zv + g_mix)
                ntok = max(1, npg)
                nans = (amask_all[mb] & (cent[mb] > 0)[:, None]).sum().clamp(min=1)
                nscr = smask_all[mb].sum().clamp(min=1)
                opt.zero_grad(set_to_none=True)
                for ii, Lg in micro_batches(mb):
                    lp, ent = lp_for(ii, Lg, True)
                    am = amask_all[ii, :Lg]
                    sm = smask_all[ii, :Lg]
                    pgs, ratio, lm, lpo = pg_loss(ii, Lg, lp, Wtok[ii, :Lg], Wroll[ii])
                    ent_a = ent.masked_fill(~am, 0.0)
                    ent_s = ent.masked_fill(~sm, 0.0)
                    loss = pgs - (cent[ii][:, None] * ent_a).sum() / nans - ent_coef * ent_s.sum() / nscr
                    loss.backward()
                    with torch.no_grad():
                        stats['pg'] += float(pgs)
                        stats['ent'] += float((ent_a.sum() + ent_s.sum()) / (amask_all[mb].sum() + nscr).clamp(min=1))
                        ea_sum += float(ent_a.sum()); ea_n += int(am.sum())
                        es_sum += float(ent_s.sum()); es_n += int(sm.sum())
                        stats['clipfrac'] += float((((ratio - 1).abs() > cfg['clip_lo']) & lm).sum() / ntok)
                        stats['kl'] += float(((lpo - lp).masked_fill(~lm, 0.0)).sum() / ntok)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
                stats['gnorm'] += float(gn)
                opt.step()
                n_upd += 1
            for k_ in ('pg', 'ent', 'clipfrac', 'kl', 'gnorm'):
                stats[k_] /= max(1, n_upd)
            if ea_n:
                ent_ans_m = ea_sum / ea_n
            ent_scr_m = es_sum / max(1, es_n) if es_n else None
            if scope == 'batch' and ent_ans_m is not None:
                # adapt the floor coefficient towards the target answer entropy (log-space, clamped)
                c_ans = float(min(cfg['ans_ent_cmax'], max(cfg['ans_ent_cmin'],
                              c_ans * math.exp(cfg['ans_ent_lr'] * (ans_target - ent_ans_m) / ans_target))))
        t_train = now() - t1
        # scratch token histogram + probe on a subset (emergence evidence)
        sub = rng.sample(range(B), min(256, B))
        hist = [0] * V
        prs, prs_chance = [], []
        for i in sub:
            scr = parsed[i][0]
            for tk in scr:
                hist[tk] += 1
            inter = intermediates(problems[i // G]['tree'])
            ps = probe_score(scr, inter)
            if ps is not None:
                prs.append(ps)
                other = problems[rng.randrange(NP)]
                pc = probe_score(scr, intermediates(other['tree']))
                if pc is not None:
                    prs_chance.append(pc)
        mean_r = sum(rewards) / B
        rew_hist.append(mean_r)
        n_stuck, max_streak = fr.stuck()
        ret, n_once = fr.retention()
        g_n = [sum(1 for h in hits if lo_ <= h <= hi_) / NP for lo_, hi_ in ((1, G - 1), (G, G), (0, 0), (1, 4), (G - 4, G - 1))]
        rec = dict(step=step, t=round(now() - rl_start, 2), wall=now(), top=cur.top, reward=mean_r,
                   lr=lr, ent_coef=ent_coef, n_keep=n_keep, frac_keep=n_keep / B, n_extra=n_extra,
                   c_ans=c_ans, ans_target=ans_target, ent_ans=ent_ans_m, ent_scr=ent_scr_m,
                   scratch=sum(scr_lens) / B, scratch_max=max(scr_lens), empty=sum(1 for x in scr_lens if x == 0) / B,
                   trunc=sum(truncs) / B, gen_len=ro['gen'].shape[1], prompt_w=ro['P'],
                   t_gen=t_gen, t_train=t_train, rps=B / (now() - t0),
                   probe=(sum(prs) / len(prs)) if prs else None,
                   probe_chance=(sum(prs_chance) / len(prs_chance)) if prs_chance else None,
                   lvl={str(k): [v[0], v[1] / v[0], v[2] / v[0]] for k, v in lvl_stats.items()},
                   ema=[round(x, 4) for x in cur.ema[:cur.top + 1]],
                   mem=(torch.cuda.max_memory_allocated() / 2 ** 30) if dev == 'cuda' else 0,
                   # signal metrics (next-run brief): rollouts and tokens so far, within-group reward variance,
                   # group outcome shares, per-level versions, tracker state
                   rollouts=rollouts, tokens=tokens, prog=frac,
                   wgv=sum(h / G * (1 - h / G) for h in hits) / NP,
                   g_mixed=g_n[0], g_right=g_n[1], g_wrong=g_n[2], g_disc=g_n[3], g_polish=g_n[4],
                   lvlg={str(k): [v[0], round(v[1] / v[0], 5), v[2], v[3], v[4]] for k, v in lvl_g.items()},
                   n_zv=n_zv, zv_gshare=zv_gshare, mb=n_mb, mb_skip=n_skip,
                   stuck=n_stuck, streak_max=max_streak, ret=round(ret, 4), n_once=n_once, waste=waste,
                   solved=sum(1 for i in fr.once if fr.ph[i] >= 0.9),
                   cov=[round(fr.coverage(i), 4) for i in range(min(NL, cur.top + 2))],
                   **stats)
        if pools is not None:
            rec['pool'] = [pools.count(x) for x in 'frp']
        if scope == 'level':
            rec['ent_lvl'] = {str(k): round(v, 4) for k, v in ent_lvl.items()}
            rec['c_lvl'] = [round(x, 5) for x in c_lvl[:cur.top + 2]]
            rec['n_bonus'] = int((cent > 0).sum())
        if step % 10 == 0:
            rec['hist'] = hist
        mlog.w(rec)
        if step % cfg['sample_every'] == 0:
            ss = []
            for i in rng.sample(range(B), 16):
                p = problems[i // G]
                ss.append(dict(lvl=p['lvl'], e=p['expr'], h=human(p['expr']), v=p['value'], p=parsed[i][1],
                               r=rewards[i], s=scratch_str(parsed[i][0]), hs=human(scratch_str(parsed[i][0])),
                               grp_mean=float(r_t[i // G].mean())))
            slog.w(dict(step=step, t=rec['t'], samples=ss))
        if step % 25 == 0:
            print(f'[{R}] step {step} t={rec["t"]:.0f}s top=L{cur.top} r={mean_r:.3f} keep={rec["frac_keep"]:.2f} '
                  f'wgv={rec["wgv"]:.3f} mixed={g_n[0]:.2f} right={g_n[1]:.2f} wrong={g_n[2]:.2f} stuck={n_stuck} '
                  f'scr={rec["scratch"]:.1f} ent={stats["ent"]:.3f} gen={t_gen:.2f}s train={t_train:.2f}s', flush=True)
        step += 1
        tnow = now()
        write_status(dict(phase='rl', reward=sum(rew_hist[-20:]) / len(rew_hist[-20:]), think=rec['scratch'],
                          rps=rec['rps'], wgv=rec['wgv'], mixed=g_n[0], stuck=n_stuck, ret=ret, waste=waste,
                          solved=rec['solved'],
                          cov_top=fr.coverage(cur.top), prog=frac))
        if tnow - last_probe > cfg['probe_every']:
            do_probe('periodic')
            last_probe = now()
        if tnow - last_tr > cfg['transcript_every']:
            do_transcripts('periodic')
            last_tr = now()
        if tnow - last_lev > cfg['level_eval_every']:
            do_level_eval('periodic')
            last_lev = now()
        if tnow - last_ckpt > cfg['ckpt_every']:
            save_ckpt()
            last_ckpt = now()
        if tnow - last_snap > cfg['snap_every']:
            sd = {k: v.to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
            torch.save(dict(model=sd, step=step, t=tnow - rl_start, top=cur.top),
                       os.path.join(out, f'snap-{R}-{int(tnow - rl_start):06d}s.pt'))
            last_snap = now()
        if not mid_done and tnow > a.mid:
            write_status(dict(phase='mid-eval'))
            full_eval('mid', cfg['eval_n_mid'])
            mid_done = True

    # ---------------------------------------------------------------- wrap-up
    save_ckpt()
    torch.save(dict(model={k: v.to(torch.bfloat16).cpu() for k, v in model.state_dict().items()},
                    step=step, t=now() - rl_start, top=cur.top, cfg=cfg, rollouts=rollouts, run=R),
               os.path.join(out, f'final-{R}.pt'))
    write_status(dict(phase='final-eval', stop='rollout budget' if rb > 0 and rollouts >= rb else 'deadline'))
    do_probe('final')
    do_transcripts('final')
    do_level_eval('final')
    n = cfg['eval_n']
    # shrink the eval if time is short (keep the job inside its deadline)
    if a.end - now() < 600:
        n = max(32, n // 4)
    full_eval('final', n)
    write_status(dict(phase='done'))
    print(f'[{R}] done: steps={step} rollouts={rollouts} top=L{cur.top}', flush=True)


if __name__ == '__main__':
    main()
