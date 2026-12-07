"""Faster rollout decoder for the tiny GPT: same format state machine and outputs as model.generate,
but every decode step is static-shaped so it can be captured once and replayed as a CUDA graph.

Differences from model.generate:
  * no per-token host sync: liveness is checked every `check_every` steps
  * KV writes / mask updates use tensor indices (index_copy_), so the step index lives on the GPU
  * attention runs over a bucketed prefix (multiples of `bucket` positions) with an additive mask,
    one captured graph per bucket length
  * sampling uses the Gumbel-max trick (same distribution as multinomial, different random stream)
  * no row compaction (finished rows keep riding along as PAD; the graph shape cannot change)
"""
import torch
import torch.nn.functional as F
from arith import V, PAD, EOS, ETHINK, DIGIT0, NEG
from model import allowed_table, digit_runs


def _block_step(b, x, cos, sin, K, Vc, j_t, amask, Lb, attn='sdpa'):
    B, T, D = x.shape
    q, k, v = b.qkv(b.n1(x)).view(B, T, 3, b.h, b.hd).permute(2, 0, 3, 1, 4)
    q, k = _rope(q, cos, sin), _rope(k, cos, sin)
    K.index_copy_(2, j_t, k)
    Vc.index_copy_(2, j_t, v)
    if attn == 'sdpa':
        y = F.scaled_dot_product_attention(q, K[:, :, :Lb], Vc[:, :, :Lb], attn_mask=amask[:, :, :, :Lb])
    else:  # single-query attention as two batched matmuls (decode reads K and V once each)
        sc = torch.matmul(q, K[:, :, :Lb].transpose(-1, -2)) * (b.hd ** -0.5) + amask[:, :, :, :Lb]
        y = torch.matmul(torch.softmax(sc.float(), -1).to(q.dtype), Vc[:, :, :Lb])
    x = x + b.proj(y.transpose(1, 2).reshape(B, T, D))
    a, c = b.w12(b.n2(x)).chunk(2, -1)
    return x + b.w3(F.silu(a) * c)


def _rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class FastDecoder:
    def __init__(self, model, B, P, budget, max_ans=24, min_scratch=0, temperature=1.0, greedy=False,
                 bucket=64, use_graph=True, check_every=8, attn='sdpa', compact=False, min_rows=64, compile=False):
        self.m, self.B, self.P = model, B, P
        self.budget, self.max_ans, self.min_scratch = budget, max_ans, min_scratch
        self.temperature, self.greedy = temperature, greedy
        self.G = budget + max_ans + 2
        self.S = P + self.G
        self.bucket, self.use_graph, self.check_every, self.attn = bucket, use_graph, check_every, attn
        self.compact, self.min_rows = compact, min_rows
        self.noise = None
        # torch.compile fuses the state machine and the small per-layer ops; the CUDA graph is still ours.
        # Sampling noise is drawn eagerly (outside the compiled region) so graph replays get fresh randoms.
        self.core = torch.compile(self._step_rows, dynamic=False) if compile else self._step_rows
        self.nb = B  # rows currently decoded (a prefix of the buffers)
        dev = next(model.parameters()).device
        self.dev = dev
        dt = torch.bfloat16
        hd = model.d // model.H
        S, G = self.S, self.G
        self.kv = [(torch.zeros(B, model.H, S, hd, device=dev, dtype=dt),
                    torch.zeros(B, model.H, S, hd, device=dev, dtype=dt)) for _ in range(model.L)]
        z = lambda *s, dtype=torch.long: torch.zeros(*s, device=dev, dtype=dtype)
        self.seq, self.pos, self.dpos = z(B, S), z(B, S), z(B, S)
        self.valid = z(B, S, dtype=torch.bool)
        self.amask = torch.full((B, 1, 1, S), float('-inf'), device=dev, dtype=dt)
        self.states = torch.full((B, G), 4, device=dev, dtype=torch.long)
        self.state, self.sc, self.ad, self.run = z(B), z(B), z(B), z(B)
        self.pos_base, self.dig_off = z(B), z(B)  # pos_off + prompt length, dig offset
        self.logits = torch.zeros(B, V, device=dev)
        self.j_t = torch.zeros(1, device=dev, dtype=torch.long)  # absolute column of the token being produced
        self.allowed = allowed_table(dev)
        self.is_dig = torch.zeros(V, dtype=torch.bool, device=dev)
        self.is_dig[DIGIT0:DIGIT0 + 10] = True
        self.zero_bf = torch.zeros(B, 1, device=dev, dtype=dt)
        self.graphs = {}
        self.perm = torch.arange(B, device=dev)  # buffer row -> original row
        self.pool = torch.cuda.graph_pool_handle() if use_graph else None  # one memory pool for all bucket graphs

    # ---------------------------------------------------------------- one static decode step
    @torch.no_grad()
    def _step(self, Lb):
        nb = self.nb
        if nb != self.B:  # decode only the first nb rows: swap in prefix views, run, restore
            full = {k: getattr(self, k) for k in self._ROWS}
            fkv = self.kv
            for k, t in full.items():
                setattr(self, k, t[:nb])
            self.kv = [(K[:nb], Vc[:nb]) for K, Vc in fkv]
            try:
                return self._step_noise(Lb)
            finally:
                for k, t in full.items():
                    setattr(self, k, t)
                self.kv = fkv
        return self._step_noise(Lb)

    def _step_noise(self, Lb):
        if not self.greedy:
            self.noise = torch.rand(self.state.shape[0], V, device=self.dev).clamp_(1e-20, 1.0)
        return self.core(Lb)

    _ROWS = ('seq', 'pos', 'dpos', 'valid', 'amask', 'states', 'state', 'sc', 'ad', 'run', 'pos_base', 'dig_off',
             'logits', 'zero_bf', 'perm')

    def _step_rows(self, Lb):
        m = self.m
        st = self.state.clone()
        st = torch.where((st == 0) & (self.sc >= self.budget), torch.full_like(st, 5), st)
        if self.min_scratch > 0:
            st = torch.where((st == 0) & (self.sc < self.min_scratch), torch.full_like(st, 7), st)
        st = torch.where((st == 3) & (self.ad >= self.max_ans), torch.full_like(st, 6), st)
        lg = self.logits.masked_fill(~self.allowed[st], float('-inf'))
        if self.greedy:
            tok = lg.argmax(-1)
        else:
            tok = (lg / self.temperature - torch.log(-torch.log(self.noise))).argmax(-1)
        done_before = self.state == 4
        tok = torch.where(done_before, torch.full_like(tok, PAD), tok)
        s_t = self.j_t - self.P
        self.states.index_copy_(1, s_t, st[:, None])
        dig = self.is_dig[tok]
        ns = self.state.clone()
        ns = torch.where((st == 0) & (tok == ETHINK), torch.ones_like(ns), ns)
        ns = torch.where(st == 5, torch.ones_like(ns), ns)
        self.sc.add_((((st == 0) | (st == 7)) & (tok != ETHINK)).long())
        ns = torch.where((st == 1) & (tok == NEG), torch.full_like(ns, 2), ns)
        ns = torch.where(((st == 1) | (st == 2)) & dig, torch.full_like(ns, 3), ns)
        self.ad.add_((dig & (st >= 1) & (st <= 3)).long())
        ns = torch.where(((st == 3) | (st == 6)) & (tok == EOS), torch.full_like(ns, 4), ns)
        self.state.copy_(ns)
        self.run.copy_(torch.where(dig, self.run + 1, torch.zeros_like(self.run)))
        p_new = self.pos_base + s_t
        dp_new = torch.where(dig, self.run + self.dig_off, torch.zeros_like(self.run))
        self.seq.index_copy_(1, self.j_t, tok[:, None])
        self.pos.index_copy_(1, self.j_t, p_new[:, None])
        self.dpos.index_copy_(1, self.j_t, dp_new[:, None])
        self.valid.index_copy_(1, self.j_t, (~done_before)[:, None])
        self.amask.index_copy_(3, self.j_t, self.zero_bf[:, None, None, :])
        # forward the new token
        with torch.autocast(self.dev.type, dtype=torch.bfloat16):
            ang = p_new.float()[:, None, None, None] * m.inv_freq  # B,1,1,hd/2
            cos, sin = ang.cos().to(torch.bfloat16), ang.sin().to(torch.bfloat16)
            x = m.tok(tok[:, None]) + m.dpos(dp_new[:, None].clamp(max=m.dpos.num_embeddings - 1))
            for i, b in enumerate(m.blocks):
                K, Vc = self.kv[i]
                x = _block_step(b, x, cos, sin, K, Vc, self.j_t, self.amask, Lb, self.attn)
            self.logits.copy_(m.head(m.nf(x))[:, -1].float())
        self.j_t.add_(1)

    def _run_step(self, Lb):
        if not self.use_graph:
            return self._step(Lb)
        key = (self.nb, Lb)
        g = self.graphs.get(key)
        if g is None:
            # warm up on a side stream, then capture (state is saved/restored around the warm-up)
            snap = [t.clone() for t in self._mutables()]
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._step(Lb)
            torch.cuda.current_stream().wait_stream(s)
            for t, v in zip(self._mutables(), snap):
                t.copy_(v)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                self._step(Lb)
            for t, v in zip(self._mutables(), snap):
                t.copy_(v)
            self.graphs[key] = g
        g.replay()

    def _mutables(self):
        # KV is left out on purpose: warm-up only writes future columns, which stay masked (amask is
        # restored) and are overwritten before they are ever read. Saves a full copy of the KV cache.
        return [self.seq, self.pos, self.dpos, self.valid, self.amask, self.states, self.state, self.sc,
                self.ad, self.run, self.logits, self.j_t]

    @torch.no_grad()
    def _compact(self):
        """move live rows to the front and shrink nb to the next power of two that holds them."""
        nb = self.nb
        alive = self.state[:nb] != 4
        n = int(alive.sum())
        new = max(self.min_rows, 1 << max(0, (n - 1).bit_length()))
        if new >= nb:
            return
        order = torch.argsort((~alive).to(torch.int8), stable=True)  # live rows first
        for k in self._ROWS:
            if k == 'zero_bf':
                continue
            t = getattr(self, k)
            t[:nb] = t[:nb][order]
        for K, Vc in self.kv:
            K[:nb] = K[:nb][order]
            Vc[:nb] = Vc[:nb][order]
        self.nb = new

    # ---------------------------------------------------------------- full rollout
    @torch.no_grad()
    def generate(self, prompts, pos_off, dig_off):
        B, P, S, G = self.B, self.P, self.S, self.G
        assert len(prompts) == B and max(len(p) for p in prompts) <= P
        dev = self.dev
        # vectorized prompt build: one tensor() call per field instead of per-row slicing
        pads = [P - len(p) for p in prompts]
        pad_t = torch.tensor(pads)
        seq = torch.full((B, S), PAD, dtype=torch.long)
        seq[:, :P] = torch.tensor([[PAD] * d + list(p) for d, p in zip(pads, prompts)])
        ar = torch.arange(P)[None]
        valid = torch.zeros((B, S), dtype=torch.bool)
        valid[:, :P] = ar >= pad_t[:, None]
        pos = torch.zeros((B, S), dtype=torch.long)
        pos[:, :P] = ((ar - pad_t[:, None]) + torch.as_tensor(pos_off, dtype=torch.long)[:, None]) * valid[:, :P]
        dpos = torch.zeros((B, S), dtype=torch.long)
        dpos[:, :P] = torch.tensor([[0] * d + list(digit_runs(p, int(o))) for d, p, o in zip(pads, prompts, dig_off)])
        plen = torch.tensor([len(p) for p in prompts])
        self.seq.copy_(seq)
        self.pos.copy_(pos)
        self.dpos.copy_(dpos)
        self.valid.copy_(valid)
        self.amask.fill_(float('-inf'))
        self.amask[:, 0, 0, :P].masked_fill_(self.valid[:, :P], 0.0)
        self.states.fill_(4)
        for t in (self.state, self.sc, self.ad, self.run):
            t.zero_()
        self.nb = B
        self.perm.copy_(torch.arange(B, device=dev))
        self.pos_base.copy_(torch.as_tensor(pos_off, device=dev) + plen.to(dev))
        self.dig_off.copy_(torch.as_tensor(dig_off, device=dev))
        m = self.m
        eye = torch.eye(P, dtype=torch.bool, device=dev)
        causal = torch.ones(P, P, dtype=torch.bool, device=dev).tril()
        msk = (causal[None] & self.valid[:, None, :P]) | eye[None]
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            self.logits.copy_(m(self.seq[:, :P], self.pos[:, :P], self.dpos[:, :P], msk[:, None], self.kv, 0)[:, -1].float())
        self.j_t.fill_(P)
        for s in range(G):
            j = P + s
            Lb = min(S, ((j + 1 + self.bucket - 1) // self.bucket) * self.bucket)
            self._run_step(Lb)
            if (s + 1) % self.check_every == 0:
                n_alive = int((self.state[:self.nb] != 4).sum())
                if n_alive == 0:
                    break
                if self.compact and n_alive <= self.nb // 2 and self.nb > self.min_rows:
                    self._compact()
        if self.compact:  # undo the row permutation
            inv = torch.empty_like(self.perm)
            inv[self.perm] = torch.arange(B, device=dev)
            for k in ('seq', 'pos', 'dpos', 'valid', 'states'):
                t = getattr(self, k)
                t.copy_(t[inv])
            self.perm.copy_(torch.arange(B, device=dev))
        alive_cols = (self.states != 4).any(0).nonzero()
        used = int(alive_cols.max()) + 1 if len(alive_cols) else 0
        S2 = P + used
        return dict(seq=self.seq[:, :S2].clone(), pos=self.pos[:, :S2].clone(), dpos=self.dpos[:, :S2].clone(),
                    valid=self.valid[:, :S2].clone(), states=self.states[:, :used].clone(), P=P,
                    gen=self.seq[:, P:S2].clone())
