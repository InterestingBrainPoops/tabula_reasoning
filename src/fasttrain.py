"""CUDA-graph-captured GRPO training update for the tiny GPT (benchmark prototype; not used by the live run).

Each micro-batch is padded to a fixed shape (rows mb, columns E = P + gen length rounded up to `ebucket`),
so forward + backward can be captured once per shape and replayed. Gradients accumulate in place into
pre-existing .grad tensors across replays; clipping and the optimizer step stay eager.
Loss = the same simplified policy-gradient + entropy objective as tools/bench.py:train_step, computed with the
right-padded (is_causal, flash-eligible) log-prob path.
"""
import torch
import torch.nn.functional as F
from model import allowed_table, rope, LEARN_STATES
from arith import PAD


def logprobs_rightpad(m, allowed_tab, seq, pos, dpos, valid, states, P):
    B, S = seq.shape
    shift = (~valid[:, :P]).sum(1)
    idx = (torch.arange(S, device=seq.device)[None] + shift[:, None]).clamp(max=S - 1)
    rs, rp, rd = seq.gather(1, idx), pos.gather(1, idx), dpos.gather(1, idx)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        ang = rp[:, :-1].float()[..., None] * m.inv_freq
        cos, sin = ang.cos()[:, None].to(torch.bfloat16), ang.sin()[:, None].to(torch.bfloat16)
        x = m.tok(rs[:, :-1]) + m.dpos(rd[:, :-1].clamp(max=m.dpos.num_embeddings - 1))
        for b in m.blocks:
            Bq, T, D = x.shape
            q, k, v = b.qkv(b.n1(x)).view(Bq, T, 3, b.h, b.hd).permute(2, 0, 3, 1, 4)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + b.proj(y.transpose(1, 2).reshape(Bq, T, D))
            a, c = b.w12(b.n2(x)).chunk(2, -1)
            x = x + b.w3(F.silu(a) * c)
        logits = m.head(m.nf(x))
    G = S - P
    gi = (P - 1 - shift)[:, None] + torch.arange(G, device=seq.device)[None]
    lg = logits.gather(1, gi.clamp(max=S - 2)[..., None].expand(-1, -1, logits.shape[-1])).float()
    allowed = allowed_tab[states]
    lg = lg.masked_fill(~allowed, float('-inf'))
    lsm = torch.log_softmax(lg, -1)
    logp = lsm.gather(-1, seq[:, P:][..., None])[..., 0]
    ent = -(lsm.exp() * lsm.masked_fill(~allowed, 0.0)).sum(-1)
    return logp, ent


def mb_loss(m, allowed_tab, seq, pos, dpos, valid, states, adv, lm, ntok_inv, P, ent_coef):
    lp, ent = logprobs_rightpad(m, allowed_tab, seq, pos, dpos, valid, states, P)
    ratio = torch.exp((lp - lp.detach()).masked_fill(~lm, 0))
    pg = -(ratio * adv[:, None]).masked_fill(~lm, 0).sum()
    return (pg - ent_coef * ent.masked_fill(~lm, 0).sum()) * ntok_inv


def eager_train_step(model, opt, ro, adv, tok_per_micro=49152, ent_coef=0.003):
    """reference: same loss, same micro-batching as tools/bench.py:train_step, no padding to buckets."""
    seq, pos, dpos, valid, states, P = ro['seq'], ro['pos'], ro['dpos'], ro['valid'], ro['states'], ro['P']
    tab = allowed_table(seq.device)
    lm = torch.zeros_like(states, dtype=torch.bool)
    for s_ in LEARN_STATES:
        lm |= states == s_
    glen = (states != 4).sum(1)
    order = torch.argsort(glen, descending=True)
    lens = glen[order].tolist()
    ntok_inv = 1.0 / lm.sum().clamp(min=1)
    opt.zero_grad(set_to_none=False)
    i, B = 0, seq.shape[0]
    while i < B:
        Lg = max(1, lens[i])
        mb = max(8, tok_per_micro // (P + Lg))
        ii = order[i:i + mb]
        E = P + Lg
        mb_loss(model, tab, seq[ii, :E], pos[ii, :E], dpos[ii, :E], valid[ii, :E], states[ii, :Lg], adv[ii],
                lm[ii, :Lg], ntok_inv, P, ent_coef).backward()
        i += mb
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()


class GraphedTrainer:
    def __init__(self, model, opt, tok_per_micro=49152, ebucket=8, ent_coef=0.003, row_bucket=128):
        self.m, self.opt = model, opt
        self.rb = row_bucket
        self.cap, self.eb, self.ent_coef = tok_per_micro, ebucket, ent_coef
        self.dev = next(model.parameters()).device
        self.tab = allowed_table(self.dev)  # cached: no host->device copy inside capture
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.params = [p for p in model.parameters() if p.requires_grad]
        for p in self.params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)

    def _static(self, mb, E, P):
        z = lambda *s, dt=torch.long: torch.zeros(*s, device=self.dev, dtype=dt)
        G = E - P
        st = dict(seq=torch.full((mb, E), PAD, device=self.dev, dtype=torch.long), pos=z(mb, E), dpos=z(mb, E),
                  valid=z(mb, E, dt=torch.bool), states=torch.full((mb, G), 4, device=self.dev, dtype=torch.long),
                  adv=z(mb, dt=torch.float32), lm=z(mb, G, dt=torch.bool), ntok_inv=z((), dt=torch.float32))
        st['valid'][:, P - 1] = True  # never an all-masked row
        return st

    def _run(self, st, P):
        return mb_loss(self.m, self.tab, st['seq'], st['pos'], st['dpos'], st['valid'], st['states'], st['adv'],
                       st['lm'], st['ntok_inv'], P, self.ent_coef)

    def _capture(self, key, P):
        mb, E = key
        st = self._static(mb, E, P)
        saved = [p.grad.clone() for p in self.params]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._run(st, P).backward()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            self._run(st, P).backward()
        for p, v in zip(self.params, saved):
            p.grad.copy_(v)
        self.graphs[key] = (g, st)
        return g, st

    def step(self, ro, adv):
        seq, pos, dpos, valid, states, P = ro['seq'], ro['pos'], ro['dpos'], ro['valid'], ro['states'], ro['P']
        B, S = seq.shape
        lm = torch.zeros_like(states, dtype=torch.bool)
        for s_ in LEARN_STATES:
            lm |= states == s_
        glen = (states != 4).sum(1)
        order = torch.argsort(glen, descending=True)
        lens = glen[order].tolist()
        ntok_inv = 1.0 / lm.sum().clamp(min=1)
        for p in self.params:
            p.grad.zero_()
        i = 0
        while i < B:
            Lg = max(1, lens[i])
            E = P + ((Lg + self.eb - 1) // self.eb) * self.eb
            mb = max(8, self.cap // E)
            rows = min(mb, B - i)  # rows actually used; pad up to a multiple of rb, not to the full cap
            mbp = min(mb, ((rows + self.rb - 1) // self.rb) * self.rb)
            key = (mbp, E)
            g, st = self.graphs.get(key) or self._capture(key, P)
            ii = order[i:i + mb]
            k = len(ii)
            w = min(E, S)  # columns available in the rollout tensors
            st['seq'].fill_(PAD); st['pos'].zero_(); st['dpos'].zero_(); st['valid'].zero_()
            st['valid'][:, P - 1] = True
            st['states'].fill_(4); st['lm'].zero_(); st['adv'].zero_()
            st['seq'][:k, :w] = seq[ii, :w]
            st['pos'][:k, :w] = pos[ii, :w]
            st['dpos'][:k, :w] = dpos[ii, :w]
            st['valid'][:k, :w] = valid[ii, :w]
            st['states'][:k, :w - P] = states[ii, :w - P]
            st['lm'][:k, :w - P] = lm[ii, :w - P]
            st['adv'][:k] = adv[ii]
            st['ntok_inv'].copy_(ntok_inv)
            g.replay()
            i += mb
        torch.nn.utils.clip_grad_norm_(self.m.parameters(), 1.0)
        self.opt.step()
