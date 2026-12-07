"""Tiny GPT with RoPE (+random offset), Abacus digit-position embeddings, static-KV batched
sampler with a format-only constraint mask (scratch -> </think> -> number -> <eos>)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from arith import V, PAD, EOS, THINK, ETHINK, DIGIT0, NEG

MAX_DPOS = 64

# format states: 0 scratch, 1 answer-start, 2 after '~', 3 in-digits, 4 done(pad),
# 5 forced </think> (budget hit), 6 forced <eos> (answer too long),
# 7 scratch that may not end yet (below min_scratch)
_ALLOWED = torch.zeros(8, V, dtype=torch.bool)
_ALLOWED[0, :] = True
_ALLOWED[0, [PAD, EOS, THINK]] = False
_ALLOWED[1, NEG] = True
_ALLOWED[1, DIGIT0:DIGIT0 + 10] = True
_ALLOWED[2, DIGIT0:DIGIT0 + 10] = True
_ALLOWED[3, DIGIT0:DIGIT0 + 10] = True
_ALLOWED[3, EOS] = True
_ALLOWED[4, PAD] = True
_ALLOWED[5, ETHINK] = True
_ALLOWED[6, EOS] = True
_ALLOWED[7] = _ALLOWED[0]
_ALLOWED[7, ETHINK] = False
LEARN_STATES = (0, 1, 2, 3, 7)  # states with a real choice


def allowed_table(device):
    return _ALLOWED.to(device)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.hd = h, d // h
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        hid = int(8 * d / 3 / 32 + 0.999) * 32
        self.w12 = nn.Linear(d, 2 * hid, bias=False)
        self.w3 = nn.Linear(hid, d, bias=False)

    def forward(self, x, cos, sin, mask, kv=None, start=0):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        if kv is not None:
            K, Vc = kv
            K[:, :, start:start + T] = k
            Vc[:, :, start:start + T] = v
            k, v = K[:, :, :start + T], Vc[:, :, :start + T]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        a, b = self.w12(self.n2(x)).chunk(2, -1)
        return x + self.w3(F.silu(a) * b)


def rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class GPT(nn.Module):
    def __init__(self, d, L, H):
        super().__init__()
        self.d, self.L, self.H = d, L, H
        self.tok = nn.Embedding(V, d)
        self.dpos = nn.Embedding(MAX_DPOS, d)
        self.blocks = nn.ModuleList(Block(d, H) for _ in range(L))
        self.nf = nn.RMSNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        hd = d // H
        self.register_buffer('inv_freq', 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd)), persistent=False)
        for n, p in self.named_parameters():
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * L) if n.endswith(('proj.weight', 'w3.weight')) else 0.02
                nn.init.normal_(p, 0, std)
        nn.init.zeros_(self.dpos.weight)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, tok, pos, dpos, mask, kv=None, start=0):
        ang = pos.float()[..., None] * self.inv_freq  # B,T,hd/2
        cos, sin = ang.cos()[:, None], ang.sin()[:, None]  # B,1,T,hd/2
        x = self.tok(tok) + self.dpos(dpos.clamp(max=MAX_DPOS - 1))
        for i, b in enumerate(self.blocks):
            x = b(x, cos.to(x.dtype), sin.to(x.dtype), mask, None if kv is None else kv[i], start)
        return self.head(self.nf(x))


def digit_runs(ids, dig_off):
    """Abacus index: position of each digit inside its number (1=units, LSB-first), 0 otherwise."""
    out, run = [], 0
    for t in ids:
        if DIGIT0 <= t < DIGIT0 + 10:
            run += 1
            out.append(run + dig_off)
        else:
            run = 0
            out.append(0)
    return out


@torch.no_grad()
def generate(model, prompts, budget, pos_off, dig_off, temperature=1.0, greedy=False,
             max_ans=24, device=None, min_scratch=0, compact=True, vec_prompt=False):
    """prompts: list of token lists (ending with <think>). Returns dict of CPU/GPU tensors:
    seq [B,S] (left-padded prompt + generated), states [B,G] for generated tokens,
    pos/dpos [B,S], valid [B,S], P (prompt width), gen [B,G]."""
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    dtyp = device.type
    B = len(prompts)
    P = max(len(p) for p in prompts)
    G = budget + max_ans + 2
    S = P + G
    dt = torch.bfloat16
    seq = torch.full((B, S), PAD, dtype=torch.long)
    pos = torch.zeros((B, S), dtype=torch.long)
    dpos = torch.zeros((B, S), dtype=torch.long)
    valid = torch.zeros((B, S), dtype=torch.bool)
    plen = torch.tensor([len(p) for p in prompts])
    if vec_prompt:  # one tensor() call per field; same tensors as the per-row loop below
        pads = [P - len(p) for p in prompts]
        pad_t = torch.tensor(pads)[:, None]
        ar = torch.arange(P)[None]
        seq[:, :P] = torch.tensor([[PAD] * d + list(p) for d, p in zip(pads, prompts)])
        valid[:, :P] = ar >= pad_t
        pos[:, :P] = ((ar - pad_t) + torch.as_tensor(pos_off, dtype=torch.long)[:, None]) * valid[:, :P]
        dpos[:, :P] = torch.tensor([[0] * d + digit_runs(p, int(o)) for d, p, o in zip(pads, prompts, dig_off)])
    else:
        for i, p in enumerate(prompts):
            pad = P - len(p)
            seq[i, pad:P] = torch.tensor(p)
            pos[i, pad:P] = torch.arange(len(p)) + int(pos_off[i])
            dpos[i, pad:P] = torch.tensor(digit_runs(p, int(dig_off[i])))
            valid[i, pad:P] = True
    seq, pos, dpos, valid = seq.to(device), pos.to(device), dpos.to(device), valid.to(device)
    pos_off_t = torch.as_tensor(pos_off, device=device)
    dig_off_t = torch.as_tensor(dig_off, device=device)
    plen_t = plen.to(device)
    hd = model.d // model.H
    kv = [(torch.empty(B, model.H, S, hd, device=device, dtype=dt),
           torch.empty(B, model.H, S, hd, device=device, dtype=dt)) for _ in range(model.L)]
    eye = torch.eye(P, dtype=torch.bool, device=device)
    causal = torch.ones(P, P, dtype=torch.bool, device=device).tril()
    m = (causal[None] & valid[:, None, :P]) | eye[None]
    allowed = allowed_table(device)
    with torch.autocast(dtyp, dtype=dt):
        logits = model(seq[:, :P], pos[:, :P], dpos[:, :P], m[:, None], kv, 0)[:, -1].float()
    state = torch.zeros(B, dtype=torch.long, device=device)
    sc = torch.zeros(B, dtype=torch.long, device=device)
    ad = torch.zeros(B, dtype=torch.long, device=device)
    run = torch.zeros(B, dtype=torch.long, device=device)
    states = torch.full((B, G), 4, dtype=torch.long, device=device)
    is_dig = torch.zeros(V, dtype=torch.bool, device=device)
    is_dig[DIGIT0:DIGIT0 + 10] = True
    used = 0
    rows = torch.arange(B, device=device)  # active row -> original row (finished rows are compacted away)
    for s in range(G):
        st = state.clone()
        st = torch.where((st == 0) & (sc >= budget), torch.full_like(st, 5), st)
        if min_scratch > 0:
            st = torch.where((st == 0) & (sc < min_scratch), torch.full_like(st, 7), st)
        st = torch.where((st == 3) & (ad >= max_ans), torch.full_like(st, 6), st)
        lg = logits.masked_fill(~allowed[st], float('-inf'))
        if greedy:
            tok = lg.argmax(-1)
        else:
            probs = torch.softmax(lg / temperature, -1)
            tok = torch.multinomial(probs, 1)[:, 0]
        done_before = state == 4
        tok = torch.where(done_before, torch.full_like(tok, PAD), tok)
        states[rows, s] = st
        dig = is_dig[tok]
        # transitions
        ns = state.clone()
        ns = torch.where((st == 0) & (tok == ETHINK), torch.ones_like(ns), ns)
        ns = torch.where(st == 5, torch.ones_like(ns), ns)
        sc = sc + (((st == 0) | (st == 7)) & (tok != ETHINK)).long()
        ns = torch.where((st == 1) & (tok == NEG), torch.full_like(ns, 2), ns)
        ns = torch.where(((st == 1) | (st == 2)) & dig, torch.full_like(ns, 3), ns)
        ad = ad + (dig & (st >= 1) & (st <= 3)).long()
        ns = torch.where(((st == 3) | (st == 6)) & (tok == EOS), torch.full_like(ns, 4), ns)
        state = ns
        run = torch.where(dig, run + 1, torch.zeros_like(run))
        j = P + s
        seq[rows, j] = tok
        pos[rows, j] = pos_off_t + plen_t + s
        dpos[rows, j] = torch.where(dig, run + dig_off_t, torch.zeros_like(run))
        valid[rows, j] = ~done_before
        used = s + 1
        alive = state != 4
        n_alive = int(alive.sum())
        if n_alive == 0:
            break
        if compact and n_alive <= 0.6 * len(rows):
            # decode is KV-bandwidth bound: drop finished rows so the long tail is cheap
            keep = alive.nonzero()[:, 0]
            rows, state, sc, ad, run = rows[keep], state[keep], sc[keep], ad[keep], run[keep]
            pos_off_t, dig_off_t, plen_t = pos_off_t[keep], dig_off_t[keep], plen_t[keep]
            kv = [(K[keep], Vc[keep]) for K, Vc in kv]
        km = valid[rows, :j + 1]
        km[:, j] = True
        with torch.autocast(dtyp, dtype=dt):
            logits = model(seq[rows, j:j + 1], pos[rows, j:j + 1], dpos[rows, j:j + 1],
                           km[:, None, None, :], kv, j)[:, -1].float()
    S2 = P + used
    return dict(seq=seq[:, :S2], pos=pos[:, :S2], dpos=dpos[:, :S2], valid=valid[:, :S2],
                states=states[:, :used], P=P, gen=seq[:, P:S2])


def seq_logprobs(model, seq, pos, dpos, valid, states, P, need_entropy=False):
    """log-probs (under the same format mask) of generated tokens. returns logp [B,G], ent [B,G]."""
    B, S = seq.shape
    dev = seq.device
    causal = torch.ones(S - 1, S - 1, dtype=torch.bool, device=dev).tril()
    eye = torch.eye(S - 1, dtype=torch.bool, device=dev)
    m = (causal[None] & valid[:, None, :S - 1]) | eye[None]
    with torch.autocast(dev.type, dtype=torch.bfloat16):
        logits = model(seq[:, :-1], pos[:, :-1], dpos[:, :-1], m[:, None])
    lg = logits[:, P - 1:].float()  # predicts tokens P..S-1
    allowed = allowed_table(dev)[states]
    lg = lg.masked_fill(~allowed, float('-inf'))
    lsm = torch.log_softmax(lg, -1)
    tgt = seq[:, P:]
    logp = lsm.gather(-1, tgt[..., None])[..., 0]
    ent = None
    if need_entropy:
        p = lsm.exp()
        ent = -(p * lsm.masked_fill(~allowed, 0.0)).sum(-1)
    return logp, ent
