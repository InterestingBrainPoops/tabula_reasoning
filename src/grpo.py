"""One run: GRPO from random init with an adaptive curriculum, logging everything.

python grpo.py --run l --out DIR --rl-end EPOCH --end EPOCH [--mid EPOCH] [--resume PATH] [--preflight]
"""
import argparse, gzip, json, math, os, random, sys, time
import torch
import arith
from arith import (LEVELS, eval_grid, make_problem, encode, THINK, ETHINK, parse_answer,
                   probe_score, human, intermediates, V, TOKENS)
from configs import RUNS, COMMON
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
    os.replace(tmp, path)


def atomic_save(obj, path):
    tmp = os.path.join(os.path.dirname(path), '.' + os.path.basename(path) + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Curriculum:
    def __init__(self, n, thresh, min_n, stall_n=None, stall_thresh=None):
        self.n, self.thresh, self.min_n = n, thresh, min_n
        self.stall_n, self.stall_thresh = stall_n, stall_thresh
        self.top = 0
        self.ema = [0.0] * n
        self.cnt = [0] * n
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
        normal = self.ema[lvl] >= self.thresh and self.cnt[lvl] >= self.min_n
        # failsafe: a long plateau at a decent pass rate unlocks anyway (flagged as forced)
        forced = (not normal and self.stall_n is not None and self.cnt[lvl] >= self.stall_n
                  and self.ema[lvl] >= self.stall_thresh)
        if lvl == self.top and self.top < self.n - 1 and (normal or forced):
            self.top += 1
            ev = dict(step=step, t=t, unlocked=self.top, name=LEVELS[self.top]['name'],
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


def run_eval(model, problems, budget, max_ans, batch=1024, keep_text=True, min_scratch=0):
    """greedy eval. returns per-problem records."""
    model.eval()
    recs = []
    for i in range(0, len(problems), batch):
        ch = problems[i:i + batch]
        prompts = [encode(p['expr']) + [THINK] for p in ch]
        out = generate(model, prompts, budget, [0] * len(ch), [0] * len(ch), greedy=True, max_ans=max_ans,
                       min_scratch=min(min_scratch, budget))
        gen = out['gen'].tolist()
        st = out['states'].tolist()
        for p, g, s in zip(ch, gen, st):
            scr, ans, ended = parse_answer(g)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rl-end', type=float, required=True)
    ap.add_argument('--end', type=float, required=True)
    ap.add_argument('--mid', type=float, default=0)
    ap.add_argument('--resume', default='')
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    cfg = dict(COMMON, **RUNS[a.run])
    if a.preflight:
        cfg.update(ckpt_every=240, snap_every=300, probe_every=180, transcript_every=240,
                   eval_n=48, eval_n_mid=16)
    out = a.out
    R = a.run
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if os.environ.get('ARITH_SMOKE'):
        cfg.update(prompts_per_step=8, group=4, budget=min(cfg['budget'], 12), eval_n=4, eval_n_mid=2,
                   probe_every=20, transcript_every=20, ckpt_every=15, snap_every=25, unlock_min=16)
    torch.backends.cuda.matmul.allow_tf32 = True
    seed = a.seed + sum(map(ord, R)) * 7919
    rng = random.Random(seed)
    torch.manual_seed(seed)

    model = GPT(cfg['d'], cfg['L'], cfg['H']).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], betas=(0.9, 0.95), weight_decay=cfg['wd'],
                            fused=(dev == 'cuda'))
    cur = Curriculum(len(LEVELS), cfg['unlock_thresh'], cfg['unlock_min'], cfg.get('stall_rollouts'),
                     cfg.get('stall_thresh'))
    c_ans = cfg['ans_ent_coef0']  # adaptive coefficient of the answer-token entropy floor
    step, t_start = 0, now()
    rl_start = t_start
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        cur.load(ck['cur'])
        step = ck['step']
        rl_start = ck.get('rl_start', t_start)
        c_ans = ck.get('c_ans', c_ans)
        rng.setstate(ck['py_rng'])
        torch.set_rng_state(ck['torch_rng'].cpu())
        print(f'[{R}] resumed from {a.resume} at step {step}, top level {cur.top}', flush=True)

    meta = dict(run=R, cfg=cfg, params=model.n_params(), levels=LEVELS, grid=[g[:4] for g in eval_grid()],
                vocab=TOKENS, torch=torch.__version__, start=t_start, rl_end=a.rl_end, end=a.end,
                resumed_from=a.resume or None, resume_step=step)
    atomic_json(os.path.join(out, f'meta-{R}.json'), meta)
    print(f'[{R}] params={model.n_params():,} cfg={cfg}', flush=True)

    mlog = JL(os.path.join(out, f'metrics-{R}.jsonl'))
    slog = JL(os.path.join(out, f'samples-{R}.jsonl.gz'), gz=True)
    clog = JL(os.path.join(out, f'curriculum-{R}.jsonl'))
    plog = JL(os.path.join(out, f'probe-{R}.jsonl'))
    tlog = JL(os.path.join(out, f'transcripts-{R}.jsonl.gz'), gz=True)

    # fixed probe set (same problems all training long, identical across runs)
    prng = random.Random(1234)
    probe_set = []
    for i, lv in enumerate(LEVELS):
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

    G, NP = cfg['group'], cfg['prompts_per_step']
    budget = cfg['budget']
    last_ckpt = last_snap = last_probe = last_tr = now()
    mid_done = a.mid <= 0
    status = dict(run=R, phase='rl', step=step, top=cur.top)
    ood_acc = None
    total_rl = max(1.0, a.rl_end - rl_start)

    def lr_at(t):
        frac = (t - rl_start) / total_rl
        if step < cfg['warmup_steps']:
            return cfg['lr'] * (step + 1) / cfg['warmup_steps']
        if frac > cfg['lr_decay_start']:
            return cfg['lr'] * (1 - 0.9 * (frac - cfg['lr_decay_start']) / (1 - cfg['lr_decay_start']))
        return cfg['lr']

    def do_probe(tag):
        nonlocal ood_acc
        t0 = now()
        recs = run_eval(model, probe_set if not os.environ.get('ARITH_SMOKE') else probe_set[::40], budget, cfg['max_ans'], keep_text=False, min_scratch=cfg['min_scratch'])
        groups = {}
        for p, r in zip(probe_set if not os.environ.get('ARITH_SMOKE') else probe_set[::40], recs):
            groups.setdefault(p['grp'], []).append(r)
        res = {k: summarize(v) for k, v in groups.items()}
        ood = [res[k]['acc'] for k in ('ops8', 'dig4', 'depth3') if k in res]
        ood_acc = sum(ood) / len(ood)
        plog.w(dict(step=step, t=now() - rl_start, tag=tag, groups=res, ood_acc=ood_acc, secs=now() - t0))

    def do_transcripts(tag):
        trng = random.Random(step)
        probs = []
        for i in range(min(len(LEVELS), cur.top + 3)):
            for _ in range(4):
                p = make_problem(trng, LEVELS[i])
                p['lvl'] = i
                probs.append(p)
        recs = run_eval(model, probs, budget, cfg['max_ans'], min_scratch=cfg['min_scratch'])
        for p, r in zip(probs, recs):
            r.update(lvl=p['lvl'], h=human(p['expr']), hs=human(r['s']))
        tlog.w(dict(step=step, t=now() - rl_start, tag=tag, recs=recs))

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
                                    min_scratch=cfg['min_scratch'])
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
                         c_ans=c_ans),
                    os.path.join(out, f'checkpoint-{R}.pt'))

    def write_status(extra):
        status.update(extra)
        status.update(step=step, top=cur.top, top_name=LEVELS[cur.top]['name'], ood_acc=ood_acc,
                      ema=[round(x, 4) for x in cur.ema[:cur.top + 1]], updated=now())
        atomic_json(os.path.join(out, f'status-{R}.json'), status)

    do_probe('init')
    model.train()
    rew_hist = []
    while now() < a.rl_end:
        t0 = now()
        lvls = cur.sample(NP, rng)
        problems = []
        for lv in lvls:
            p = None
            while p is None:
                p = make_problem(rng, LEVELS[lv])
            p['lvl'] = lv
            problems.append(p)
        prompts = [encode(p['expr']) + [THINK] for p in problems for _ in range(G)]
        B = len(prompts)
        pos_off = [rng.randrange(cfg['pos_off_max']) for _ in range(NP) for _ in range(G)]
        dig_off = [rng.randrange(cfg['dig_off_max']) for _ in range(NP) for _ in range(G)]
        model.eval()
        ro = generate(model, prompts, budget, pos_off, dig_off, temperature=cfg['temperature'],
                      max_ans=cfg['max_ans'], min_scratch=cfg['min_scratch'])
        model.train()
        t_gen = now() - t0
        gen = ro['gen'].tolist()
        sts = ro['states']
        rewards, scr_lens, ans_ok, truncs = [], [], [], []
        parsed = []
        for i, g in enumerate(gen):
            scr, ans, ended = parse_answer(g)
            pv = problems[i // G]['value']
            rewards.append(1.0 if ans == pv else 0.0)
            scr_lens.append(len(scr))
            parsed.append((scr, ans))
        truncs = (sts == 5).any(1).float().tolist()
        # curriculum + per-level stats
        lvl_stats = {}
        unlocks = []
        for j, p in enumerate(problems):
            rs = rewards[j * G:(j + 1) * G]
            d = lvl_stats.setdefault(p['lvl'], [0, 0.0, 0.0])
            d[0] += G
            d[1] += sum(rs)
            d[2] += sum(scr_lens[j * G:(j + 1) * G])
        for lv, (n_, s_, sl_) in lvl_stats.items():
            ev = cur.update(lv, [s_ / n_] * n_, step, now() - rl_start)
            if ev:
                unlocks.append(ev)
                clog.w(ev)
                print(f'[{R}] step {step} unlocked L{ev["unlocked"]} {ev["name"]}', flush=True)
        # advantages (Dr. GRPO: r - group mean, no std), drop zero-variance groups
        r_t = torch.tensor(rewards, device=dev).view(NP, G)
        adv = (r_t - r_t.mean(1, keepdim=True))
        keep_g = (r_t.max(1).values != r_t.min(1).values)
        keep = keep_g[:, None].expand(NP, G).reshape(-1)
        adv = adv.reshape(-1)
        n_keep = int(keep.sum())
        stats = dict(loss=0.0, pg=0.0, ent=0.0, clipfrac=0.0, kl=0.0, gnorm=0.0)
        t1 = now()
        lr = lr_at(now())
        for g_ in opt.param_groups:
            g_['lr'] = lr
        frac = (now() - rl_start) / total_rl
        ent_coef = cfg['ent_coef'] * max(0.0, 1 - frac / cfg['ent_decay_frac'])
        ans_target = cfg['ans_ent_target0'] + (cfg['ans_ent_target1'] - cfg['ans_ent_target0']) * min(1.0, frac)
        nonkeep = (~keep).nonzero()[:, 0]
        n_extra = min(len(nonkeep), B // 4)
        extra = nonkeep[torch.randperm(len(nonkeep), device=dev)[:n_extra]]
        ent_ans_m = ent_scr_m = None
        if n_keep + n_extra > 0:
            idx = torch.cat([keep.nonzero()[:, 0], extra])
            perm = idx[torch.randperm(len(idx), device=dev)]
            seq, pos, dpos, valid = ro['seq'], ro['pos'], ro['dpos'], ro['valid']
            states, P = ro['states'], ro['P']
            lmask_all = torch.zeros_like(states, dtype=torch.bool)
            for s_ in LEARN_STATES:
                lmask_all |= states == s_
            amask_all = (states >= 1) & (states <= 3)  # answer tokens
            smask_all = (states == 0) | (states == 7)  # scratch tokens
            pmask_all = lmask_all & keep[:, None]  # tokens carrying policy gradient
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

            # old log-probs (same numerics as the update forward)
            old = torch.zeros(states.shape, device=dev)
            with torch.no_grad():
                for ii, Lg in micro_batches(perm):
                    lp, _ = lp_for(ii, Lg, False)
                    old[ii, :Lg] = lp
            mbs = perm.chunk(cfg['minibatches'])
            n_upd = 0
            ea_sum = es_sum = 0.0
            ea_n = es_n = 0
            for mb in mbs:
                ntok = pmask_all[mb].sum().clamp(min=1)
                nans = amask_all[mb].sum().clamp(min=1)
                nscr = smask_all[mb].sum().clamp(min=1)
                opt.zero_grad(set_to_none=True)
                for ii, Lg in micro_batches(mb):
                    lp, ent = lp_for(ii, Lg, True)
                    lm = pmask_all[ii, :Lg]
                    am = amask_all[ii, :Lg]
                    sm = smask_all[ii, :Lg]
                    lpo = old[ii, :Lg]
                    ratio = torch.exp((lp - lpo).masked_fill(~lm, 0.0))
                    A = adv[ii][:, None]
                    pg1 = ratio * A
                    pg2 = ratio.clamp(1 - cfg['clip_lo'], 1 + cfg['clip_hi']) * A
                    pg = -torch.minimum(pg1, pg2)
                    ent_a = ent.masked_fill(~am, 0.0)
                    ent_s = ent.masked_fill(~sm, 0.0)
                    pg = pg.masked_fill(~lm, 0.0)
                    loss = pg.sum() / ntok - c_ans * ent_a.sum() / nans - ent_coef * ent_s.sum() / nscr
                    loss.backward()
                    with torch.no_grad():
                        stats['pg'] += float(pg.sum() / ntok)
                        stats['ent'] += float((ent_a.sum() + ent_s.sum()) / (nans + nscr))
                        ea_sum += float(ent_a.sum()); ea_n += int(am.sum())
                        es_sum += float(ent_s.sum()); es_n += int(sm.sum())
                        stats['clipfrac'] += float((((ratio - 1).abs() > cfg['clip_lo']) & lm).sum() / ntok)
                        stats['kl'] += float(((lpo - lp).masked_fill(~lm, 0.0)).sum() / ntok)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
                stats['gnorm'] += float(gn)
                opt.step()
                n_upd += 1
            for k_ in ('pg', 'ent', 'clipfrac', 'kl', 'gnorm'):
                stats[k_] /= n_upd
            ent_ans_m = ea_sum / max(1, ea_n)
            ent_scr_m = es_sum / max(1, es_n) if es_n else None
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
                   mem=(torch.cuda.max_memory_allocated() / 2 ** 30) if dev == 'cuda' else 0, **stats)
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
                  f'scr={rec["scratch"]:.1f} ent={stats["ent"]:.3f} gen={t_gen:.2f}s train={t_train:.2f}s', flush=True)
        step += 1
        tnow = now()
        write_status(dict(phase='rl', reward=sum(rew_hist[-20:]) / len(rew_hist[-20:]), think=rec['scratch'],
                          rps=rec['rps']))
        if tnow - last_probe > cfg['probe_every']:
            do_probe('periodic')
            last_probe = now()
        if tnow - last_tr > cfg['transcript_every']:
            do_transcripts('periodic')
            last_tr = now()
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
                    step=step, t=now() - rl_start, top=cur.top, cfg=cfg),
               os.path.join(out, f'final-{R}.pt'))
    write_status(dict(phase='final-eval'))
    do_probe('final')
    do_transcripts('final')
    n = cfg['eval_n']
    # shrink the eval if time is short (keep the job inside its deadline)
    if a.end - now() < 600:
        n = max(32, n // 4)
    full_eval('final', n)
    write_status(dict(phase='done'))
    print(f'[{R}] done: steps={step} top=L{cur.top}', flush=True)


if __name__ == '__main__':
    main()
