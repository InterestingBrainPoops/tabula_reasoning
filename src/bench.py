"""Speed benchmark for the l model (10.6M): rollout generation and the GRPO training forward/backward.

usage: python tools/bench.py [--quick] [--model l] [--out bench.json]

Generation is measured with a forced scratch length T (min_scratch = budget = T), so every rollout
emits exactly T scratch tokens plus a short answer: tokens/s is then comparable across variants.
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import torch
import torch.nn.functional as F
from arith import LEVELS, make_problem, encode, THINK
from configs import RUNS
from model import GPT, generate, seq_logprobs, LEARN_STATES
from fastgen import FastDecoder


def sync():
    torch.cuda.synchronize()


def timeit(fn, reps=3, warm=1):
    for _ in range(warm):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return min(ts), out


def make_prompts(B, seed=0, level=8):
    rng = random.Random(seed)
    probs = [make_problem(rng, LEVELS[level]) for _ in range(max(1, B // 16))]
    prompts = [encode(p['expr']) + [THINK] for p in probs for _ in range(16)][:B]
    pos_off = [rng.randrange(128) for _ in range(B)]
    dig_off = [rng.randrange(24) for _ in range(B)]
    return prompts, pos_off, dig_off


def seq_logprobs_rightpad(model, seq, pos, dpos, valid, states, P, need_entropy=False):
    """same result as seq_logprobs, but sequences are shifted to start at column 0 (right padding),
    so attention needs only a causal mask and SDPA can pick the flash kernel."""
    B, S = seq.shape
    shift = (~valid[:, :P]).sum(1)  # left pad per row
    idx = (torch.arange(S, device=seq.device)[None] + shift[:, None]).clamp(max=S - 1)
    rs, rp, rd = seq.gather(1, idx), pos.gather(1, idx), dpos.gather(1, idx)
    m = model
    with torch.autocast('cuda', dtype=torch.bfloat16):
        ang = rp[:, :-1].float()[..., None] * m.inv_freq
        cos, sin = ang.cos()[:, None].to(torch.bfloat16), ang.sin()[:, None].to(torch.bfloat16)
        x = m.tok(rs[:, :-1]) + m.dpos(rd[:, :-1].clamp(max=m.dpos.num_embeddings - 1))
        for b in m.blocks:
            Bq, T, D = x.shape
            q, k, v = b.qkv(b.n1(x)).view(Bq, T, 3, b.h, b.hd).permute(2, 0, 3, 1, 4)
            from model import rope
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + b.proj(y.transpose(1, 2).reshape(Bq, T, D))
            a, c = b.w12(b.n2(x)).chunk(2, -1)
            x = x + b.w3(F.silu(a) * c)
        logits = m.head(m.nf(x))
    # logits[:, t] predicts rs[:, t+1]; generated token at original column P+g sits at P+g-shift
    G = S - P
    gi = (P - 1 - shift)[:, None] + torch.arange(G, device=seq.device)[None]
    lg = logits.gather(1, gi.clamp(max=S - 2)[..., None].expand(-1, -1, logits.shape[-1])).float()
    from model import allowed_table
    allowed = allowed_table(seq.device)[states]
    lg = lg.masked_fill(~allowed, float('-inf'))
    lsm = torch.log_softmax(lg, -1)
    logp = lsm.gather(-1, seq[:, P:][..., None])[..., 0]
    ent = None
    if need_entropy:
        p = lsm.exp()
        ent = -(p * lsm.masked_fill(~allowed, 0.0)).sum(-1)
    return logp, ent


def train_step(model, opt, ro, tok_per_micro=49152, fn=seq_logprobs):
    """one GRPO-style update over all rollouts (fake advantages), length-sorted micro-batches."""
    seq, pos, dpos, valid, states, P = ro['seq'], ro['pos'], ro['dpos'], ro['valid'], ro['states'], ro['P']
    B = seq.shape[0]
    lm = torch.zeros_like(states, dtype=torch.bool)
    for s_ in LEARN_STATES:
        lm |= states == s_
    adv = torch.randn(B, device=seq.device)
    glen = (states != 4).sum(1)
    order = torch.argsort(glen, descending=True)
    lens = glen[order].tolist()
    ntok = lm.sum().clamp(min=1)
    opt.zero_grad(set_to_none=True)
    i = 0
    while i < B:
        Lg = max(1, lens[i])
        mb = max(8, tok_per_micro // (P + Lg))
        ii = order[i:i + mb]
        E = P + Lg
        lp, ent = fn(model, seq[ii, :E], pos[ii, :E], dpos[ii, :E], valid[ii, :E], states[ii, :Lg], P, need_entropy=True)
        m_ = lm[ii, :Lg]
        ratio = torch.exp((lp - lp.detach()).masked_fill(~m_, 0))
        loss = (-(ratio * adv[ii][:, None]).masked_fill(~m_, 0).sum() - 0.003 * ent.masked_fill(~m_, 0).sum()) / ntok
        loss.backward()
        i += mb
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='l')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default='bench.json')
    ap.add_argument('--Bs', default='2048')
    ap.add_argument('--Ts', default='16,64,256')
    a = ap.parse_args()
    dev = 'cuda'
    cfg = RUNS[a.model]
    torch.manual_seed(0)
    model = GPT(cfg['d'], cfg['L'], cfg['H']).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    info = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, params=model.n_params(), model=a.model)
    print(json.dumps(info), flush=True)
    res = []

    # ---- correctness: greedy outputs of the fast decoder vs the reference
    pr, po, do = make_prompts(64, seed=1)
    P = max(len(p) for p in pr)
    ref = generate(model, pr, 24, po, do, greedy=True, min_scratch=24)
    fd = FastDecoder(model, 64, P, 24, min_scratch=24, greedy=True, use_graph=True)
    got = fd.generate(pr, po, do)
    n = min(ref['gen'].shape[1], got['gen'].shape[1])
    match = (ref['gen'][:, :n] == got['gen'][:, :n]).all(1).float().mean().item()
    print(f'CORRECTNESS greedy rows identical: {match:.3f} (ref len {ref["gen"].shape[1]}, fast len {got["gen"].shape[1]})', flush=True)
    res.append(dict(kind='correctness', identical_rows=match))

    Bs = [int(x) for x in a.Bs.split(',')]
    Ts = [int(x) for x in a.Ts.split(',')]
    if a.quick:
        Ts = Ts[:2]
    for B in Bs:
        pr, po, do = make_prompts(B)
        P = max(len(p) for p in pr)
        for T in Ts:
            ntoks = B * (T + 3)
            row = dict(B=B, T=T, P=P)
            t, ro = timeit(lambda: generate(model, pr, T, po, do, min_scratch=T, compact=True), reps=2)
            row['gen_baseline_s'] = t
            for g in (False, True):
                fd = FastDecoder(model, B, P, T, min_scratch=T, use_graph=g)
                t, ro2 = timeit(lambda: fd.generate(pr, po, do), reps=3)
                row['gen_fast_graph_s' if g else 'gen_fast_eager_s'] = t
                del fd
            row['gen_tok_per_s_baseline'] = ntoks / row['gen_baseline_s']
            row['gen_tok_per_s_graph'] = ntoks / row['gen_fast_graph_s']
            # training update over the rollouts (reference vs right-padded flash path)
            t, _ = timeit(lambda: train_step(model, opt, ro), reps=2)
            row['train_baseline_s'] = t
            t, _ = timeit(lambda: train_step(model, opt, ro, fn=seq_logprobs_rightpad), reps=2)
            row['train_rightpad_s'] = t
            row['mem_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            res.append(row)
            torch.cuda.empty_cache()
    # right-pad numerics check against the reference logprobs
    pr, po, do = make_prompts(256, seed=3)
    ro = generate(model, pr, 32, po, do, min_scratch=8)
    with torch.no_grad():
        a1, _ = seq_logprobs(model, ro['seq'], ro['pos'], ro['dpos'], ro['valid'], ro['states'], ro['P'])
        a2, _ = seq_logprobs_rightpad(model, ro['seq'], ro['pos'], ro['dpos'], ro['valid'], ro['states'], ro['P'])
        mk = ro['states'] != 4
        diff = (a1 - a2).abs()[mk].max().item()
    print(f'RIGHTPAD max |dlogp| on generated tokens: {diff:.4f}', flush=True)
    res.append(dict(kind='rightpad_check', max_abs_dlogp=diff))
    json.dump(dict(info=info, results=res), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
