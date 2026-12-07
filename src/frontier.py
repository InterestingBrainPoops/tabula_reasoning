"""Per-problem / per-bucket success tracking, frontier sampling and coverage-based unlocking
(changes 2 and 4 of the next-run brief). Pure Python: no numpy in the job container.

Every level is either *tracked* (all its distinct problems enumerated, one item per problem) or *bucketed*
(one item per stratum: answer length, carry/borrow, sign, operand digit pattern). Each item keeps a success
estimate ph, updated from every group as hits / G.

The tracker always runs (it feeds the stuck-problem, coverage and entry metrics in every arm). It only
drives sampling when sampler == 'variance' and only drives unlocking when unlock == 'coverage'.
"""
import random
from collections import deque
from arith import enumerate_level, make_problem, bucket_key

LOCKED, PROBE, OPEN = 0, 1, 2


class Frontier:
    def __init__(self, levels, G, cfg, seed=0):
        self.levels, self.G, self.cfg = levels, G, cfg
        self.alpha = cfg['fr_alpha']
        self.eps = cfg['fr_eps']
        self.n = len(levels)
        self.ph, self.nom, self.visits, self.streak, self.last_top, self.lvl_of = [], [], [], [], [], []
        self.items = []        # per level: list of item ids
        self.index = []        # per level: {expr or bucket key -> item id}
        self.probs = []        # tracked levels: item-aligned problem list; bucketed: None
        self.res = []          # bucketed levels: {bucket key -> deque of fresh problems}
        self.key_of = {}       # item id -> bucket key (bucketed levels)
        self.late = []         # (level, bucket key) of strata found after init, in creation order
        self.once = set()      # tracked items that have ever been solved (ph >= 0.9): the retention check
        brng = random.Random(977 + seed)
        self._brng = brng
        for li, spec in enumerate(levels):
            ps = enumerate_level(spec, cfg['fr_track_max'])
            ids, idx = [], {}
            if ps is not None:
                for p in ps:
                    idx[p['expr']] = self._new(li, 1.0)
                    ids.append(idx[p['expr']])
                self.probs.append(ps)
                self.res.append(None)
            else:
                # discover the strata and their frequencies from the level's own generator
                cnt, res = {}, {}
                n0 = cfg['fr_bucket_init']
                for _ in range(n0):
                    p = make_problem(brng, spec)
                    if p is None:
                        continue
                    k = bucket_key(p)
                    cnt[k] = cnt.get(k, 0) + 1
                    q = res.setdefault(k, deque(maxlen=64))
                    q.append(p)
                tot = max(1, sum(cnt.values()))
                for k in sorted(cnt, key=lambda k: -cnt[k]):
                    idx[k] = self._new(li, cfg['fr_track_max'] * cnt[k] / tot)
                    self.key_of[idx[k]] = k
                    ids.append(idx[k])
                self.probs.append(None)
                self.res.append(res)
            self.items.append(ids)
            self.index.append(idx)
        self.status = [LOCKED] * self.n
        self.status[0] = OPEN
        self.mastered = [False] * self.n
        self.roll = [0] * self.n          # rollouts seen per level
        self.hit = [0] * self.n
        self.rate = [0.0] * self.n        # slow moving average of the sampled pass rate (baseline b)
        self.entry = [None] * self.n      # sampled pass rate over the first fr_entry_n rollouts
        self.best_cov = [0.0] * self.n
        self.gain_at = [0] * self.n       # global rollout count at the last coverage gain
        self.cov_at = [0] * self.n        # the same, but never reset by the stall alarm (stall-open rule)
        self.confirm_at = [-10 ** 9] * self.n

    def _new(self, li, nom):
        self.ph.append(0.5); self.nom.append(nom); self.visits.append(0); self.streak.append(0)
        self.last_top.append(None); self.lvl_of.append(li)
        return len(self.ph) - 1

    # ------------------------------------------------------------------ lookups
    def tracked(self, li):
        return self.probs[li] is not None

    def item_of(self, li, p):
        """item id of a problem (bucketed levels grow a new stratum when the generator finds one)."""
        if self.tracked(li):
            return self.index[li].get(p['expr'])
        k = bucket_key(p)
        i = self.index[li].get(k)
        if i is None:
            i = self._late(li, k)
        return i

    def _late(self, li, k):
        i = self.index[li][k] = self._new(li, 1.0)
        self.key_of[i] = k
        self.items[li].append(i)
        self.res[li][k] = deque(maxlen=64)
        self.late.append((li, k))
        return i

    def coverage(self, li):
        ids = self.items[li]
        thr = 0.9 if self.tracked(li) else 0.8
        tot = sum(self.nom[i] for i in ids)
        return sum(self.nom[i] for i in ids if self.visits[i] and self.ph[i] >= thr) / max(1e-9, tot)

    def level_mean(self, li):
        ids = self.items[li]
        tot = sum(self.nom[i] for i in ids)
        return sum(self.nom[i] * self.ph[i] for i in ids if self.visits[i]) / max(1e-9, tot)

    def retention(self):
        """share of tracked problems that were once solved (ph >= 0.9) and still are, and how many there are."""
        n = len(self.once)
        return (sum(1 for i in self.once if self.ph[i] >= 0.9) / n if n else 1.0), n

    def stuck(self):
        lim = self.cfg['fr_stuck_visits']
        st = [self.streak[i] for li in range(self.n) if self.tracked(li) for i in self.items[li]]
        return sum(1 for x in st if x > lim), max(st) if st else 0

    def top(self):
        return max(i for i in range(self.n) if self.status[i] == OPEN)

    def set_open(self, top):
        """ema-unlock mode: the Curriculum owns the frontier."""
        for i in range(self.n):
            self.status[i] = OPEN if i <= top else LOCKED

    # ------------------------------------------------------------------ sampling
    def _problem(self, i, rng):
        li = self.lvl_of[i]
        if self.tracked(li):
            p = dict(self.probs[li][i - self.items[li][0]])
        else:
            k, res, spec = self.key_of[i], self.res[li], self.levels[li]
            q = res[k]
            tries = 0
            while not q and tries < 3000:   # refill: every draw lands in its own stratum's queue
                x = make_problem(rng, spec)
                tries += 1
                if x is None:
                    continue
                kk = bucket_key(x)
                if kk not in res:
                    self.item_of(li, x)
                res[kk].append(x)
            p = q.popleft() if q else None
            while p is None:
                p = make_problem(rng, spec)
        p['lvl'] = li
        return p

    def sample(self, k, rng):
        """k prompts: frontier (by ph(1-ph)+eps), rehearsal (ph > 0.9) and probe (ph < 0.05) shares.
        In a probe-status level, problems not yet visited sit in the probe pool, so a new level cannot flood
        the frontier; once visited they are pooled by ph like any other. (In job fad2f673 every problem of a
        probe-status level stayed in the probe pool, and a 92%-solved level took most of the probe share.)
        Returns problems, item ids, pool labels."""
        fr_i, fr_w, re_i, re_w, pr_i, pr_w = [], [], [], [], [], []
        unsolved = self.cfg['fr_weight'] == 'unsolved'
        for li in range(self.n):
            st = self.status[li]
            if st == LOCKED:
                continue
            for i in self.items[li]:
                p, w = self.ph[i], self.nom[i]
                if unsolved:
                    # owner, 2026-12-07: all-wrong groups teach now, so favour unsolved problems, about (1 - ph).
                    # Only the unvisited problems of a probe-status level are held to the probe share.
                    if st == PROBE and not self.visits[i]:
                        pr_i.append(i); pr_w.append(w)
                    elif p > 0.9:
                        re_i.append(i); re_w.append(w)
                    else:
                        fr_i.append(i); fr_w.append(w * ((1 - p) + self.eps))
                elif p < 0.05 or (st == PROBE and not self.visits[i]):
                    pr_i.append(i); pr_w.append(w)
                elif p > 0.9:
                    re_i.append(i); re_w.append(w)
                else:
                    fr_i.append(i); fr_w.append(w * (p * (1 - p) + self.eps))
        share = dict(f=self.cfg['fr_split'][0] if fr_i else 0.0, r=self.cfg['fr_split'][1] if re_i else 0.0,
                     p=self.cfg['fr_split'][2] if pr_i else 0.0)
        tot = sum(share.values())
        nf = round(k * share['f'] / tot)
        nr = round(k * share['r'] / tot) if share['p'] else k - nf
        np_ = k - nf - nr
        out = []
        for lab, ids, ws, m in (('f', fr_i, fr_w, nf), ('r', re_i, re_w, nr), ('p', pr_i, pr_w, np_)):
            if m > 0:
                out += [(i, lab) for i in rng.choices(ids, weights=ws, k=m)]
        rng.shuffle(out)
        return [self._problem(i, rng) for i, _ in out], [i for i, _ in out], [lab for _, lab in out]

    # ------------------------------------------------------------------ updates
    def update(self, items, hits, tops, rollouts):
        """items[j]: item id or None; hits[j]: successes out of G; tops[j]: most common answer of the group."""
        G = self.G
        per = {}
        for i, h, top in zip(items, hits, tops):
            if i is None:
                continue
            a = max(self.alpha, 1.0 / (self.visits[i] + 1))  # running mean over the first visits, then EMA
            self.ph[i] += a * (h / G - self.ph[i])
            self.visits[i] += 1
            if self.ph[i] >= 0.9 and i not in self.key_of:
                self.once.add(i)
            if h == 0:
                self.streak[i] = self.streak[i] + 1 if top == self.last_top[i] else 1
                self.last_top[i] = top
            else:
                self.streak[i] = 0
                self.last_top[i] = None
            d = per.setdefault(self.lvl_of[i], [0, 0])
            d[0] += G
            d[1] += h
        ev = []
        for li, (n_, h_) in per.items():
            first = self.cfg['fr_entry_n']
            before = self.roll[li]
            self.roll[li] += n_
            self.hit[li] += h_
            r = h_ / n_
            self.rate[li] += (0.05 if before else 1.0) * (r - self.rate[li])
            if self.entry[li] is None and self.roll[li] >= first:
                self.entry[li] = self.hit[li] / self.roll[li]
                ev.append(dict(kind='entry', level=li, name=self.levels[li]['name'], rollouts_level=self.roll[li],
                               pass_rate=self.entry[li], warn=self.entry[li] < 0.02))
        return ev

    def advance(self, rollouts, step, confirm):
        """coverage-based unlocking. confirm(level) -> exhaustive greedy accuracy of a tracked level.
        Returns events: probe (next level enters the probe share), mastered + open, stall (alarm only)."""
        ev, c = [], self.cfg
        for li in range(self.n):
            if self.status[li] != OPEN or self.mastered[li]:
                continue
            cov = self.coverage(li)
            if cov > self.best_cov[li] + 1e-9:
                self.best_cov[li] = cov
                self.gain_at[li] = self.cov_at[li] = rollouts
            elif rollouts - self.gain_at[li] > c['fr_stall_rollouts']:
                self.gain_at[li] = rollouts
                ev.append(dict(kind='stall', level=li, name=self.levels[li]['name'], coverage=cov))
            nxt = li + 1 if li + 1 < self.n else None
            if c['fr_stall_open'] and nxt is not None and self.status[nxt] != OPEN                     and rollouts - self.cov_at[li] > c['fr_stall_open']:
                # owner, 2026-12-07: one hard rung must not cost an unattended night. The stalled level stays
                # open and is still trained; the next one opens alongside it.
                self.status[nxt] = OPEN
                self.gain_at[nxt] = self.cov_at[nxt] = rollouts
                ev.append(dict(kind='stall-open', level=nxt, unlocked=nxt, name=self.levels[nxt]['name'],
                               stalled=li, coverage=cov, forced=True))
            if nxt is not None and self.status[nxt] == LOCKED and cov >= c['fr_probe_cov']:
                self.status[nxt] = PROBE
                ev.append(dict(kind='probe', level=nxt, name=self.levels[nxt]['name'], coverage=cov))
            ok, extra = False, {}
            if self.tracked(li):
                if cov >= c['fr_master_cov'] and step - self.confirm_at[li] >= c['fr_confirm_every']:
                    self.confirm_at[li] = step
                    acc = confirm(li)
                    extra = dict(greedy=acc)
                    ok = acc >= c['fr_master_cov']
            else:
                big = [i for i in self.items[li] if self.nom[i] >= 0.002 * c['fr_track_max']]
                ok = (self.roll[li] >= c['fr_bucket_min_rollouts'] and self.level_mean(li) >= 0.9
                      and all(self.visits[i] and self.ph[i] >= 0.8 for i in big))
            if ok:
                self.mastered[li] = True
                ev.append(dict(kind='mastered', level=li, name=self.levels[li]['name'], coverage=cov,
                               rollouts_level=self.roll[li], **extra))
                if nxt is not None:
                    self.status[nxt] = OPEN
                    self.gain_at[nxt] = self.cov_at[nxt] = rollouts
                    ev.append(dict(kind='open', level=nxt, unlocked=nxt, name=self.levels[nxt]['name'],
                                   forced=False))
        return ev

    # ------------------------------------------------------------------ checkpointing
    def state(self):
        return dict(ph=self.ph, nom=self.nom, visits=self.visits, streak=self.streak, last_top=self.last_top,
                    late=self.late, once=sorted(self.once), status=self.status, mastered=self.mastered, roll=self.roll, hit=self.hit,
                    rate=self.rate, entry=self.entry, best_cov=self.best_cov, gain_at=self.gain_at,
                    cov_at=self.cov_at)

    def load(self, s):
        for li, k in s['late']:  # strata found after init, recreated in their original order
            if tuple(k) not in self.index[li]:
                self._late(li, tuple(k) if not isinstance(k, tuple) else k)
        self.once = set(s.get('once', []))
        self.cov_at = list(s.get('cov_at', s['gain_at']))
        if len(s['ph']) != len(self.ph):
            raise ValueError('frontier state does not match the level list')
        for k in ('ph', 'nom', 'visits', 'streak', 'last_top', 'status', 'mastered', 'roll', 'hit', 'rate',
                  'entry', 'best_cov', 'gain_at'):
            setattr(self, k, list(s[k]))
