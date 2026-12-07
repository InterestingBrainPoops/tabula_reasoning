"""Phase 0 supervised control (diagnostic only; never initialises an RL run).

Trains one model with cross-entropy on prompt -> answer for v5 levels 0-8 plus bridge levels B1-B6, to test
whether the representation can learn two-digit answers at all, and what random digit offsets cost.

python sup_control.py --out DIR [--size s] [--dig-off-max 24] [--minutes 10] [--seed 0]
Writes DIR/supcontrol-<size>-off<N>.json: greedy accuracy per level over time and the first step at which
every level reached 99%.
"""
import argparse, json, os, random, time
import torch
from arith import (LEVELS_V5, enum_problems, make_problem, encode, num_str, THINK, ETHINK, EOS, PAD, NEG,
                   DIGIT0, enumerate_level)
from configs import run_cfg, LR_ALL
from model import GPT, digit_runs, seq_logprobs
from grpo import run_eval


def specs():
    out = [dict(lv) for lv in LEVELS_V5[:9]]
    for k, nm in (('b1', 'B1 copy 2-digit'), ('b2', 'B2 2-digit identity'), ('b3', 'B3 tens plus units'),
                  ('b4', 'B4 2d+-1d no carry'), ('b5', 'B5 2d+-1d carry/borrow'), ('b6', 'B6 2d+-2d no carry')):
        out.append(dict(ops=(1, 1), digits=2, opset='+-', name=nm, enum=k))
    return out


def batch(probs, pos_off, dig_off, dev):
    """teacher-forced sequences in the layout model.generate produces at scratch budget 0:
    left-padded prompt, then </think> (forced, state 5), the answer (states 1-3) and <eos>."""
    prm = [encode(p['expr']) + [THINK] for p in probs]
    ans = [[ETHINK] + encode(num_str(p['value'])) + [EOS] for p in probs]
    P, Gn = max(map(len, prm)), max(map(len, ans))
    B = len(probs)
    seq = torch.full((B, P + Gn), PAD, dtype=torch.long)
    pos = torch.zeros((B, P + Gn), dtype=torch.long)
    dpos = torch.zeros((B, P + Gn), dtype=torch.long)
    valid = torch.zeros((B, P + Gn), dtype=torch.bool)
    states = torch.full((B, Gn), 4, dtype=torch.long)
    for i, (p, a) in enumerate(zip(prm, ans)):
        pad = P - len(p)
        full = p + a
        n = len(full)
        seq[i, pad:pad + n] = torch.tensor(full)
        pos[i, pad:pad + n] = torch.arange(n) + pos_off[i]
        valid[i, pad:pad + n] = True
        dpos[i, pad:P] = torch.tensor(digit_runs(p, dig_off[i]))
        dpos[i, P:P + len(a)] = torch.tensor(digit_runs(a, dig_off[i]))
        st = [5]
        for t in a[1:]:
            prev = st[-1]
            st.append(1 if prev == 5 else 2 if (prev == 1 and a[len(st) - 1] == NEG) else 3)
        states[i, :len(a)] = torch.tensor(st)
    return seq.to(dev), pos.to(dev), dpos.to(dev), valid.to(dev), states.to(dev), P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--size', default='s')
    ap.add_argument('--dig-off-max', type=int, default=24)
    ap.add_argument('--minutes', type=float, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--eval-every', type=int, default=100)
    a = ap.parse_args()
    cfg = run_cfg(a.size, 'F0')
    dev = 'cuda'
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    m = GPT(cfg['d'], cfg['L'], cfg['H']).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR_ALL, betas=(0.9, 0.95), weight_decay=cfg['wd'], fused=True)
    sp = specs()
    erng = random.Random(4321)
    ev = []
    for s in sp:  # every problem of a small level, else 512 fresh ones
        ps = enumerate_level(s, 600)
        ev.append(ps if ps is not None else [make_problem(erng, s) for _ in range(512)])
    hist, first99, step, t0 = [], None, 0, time.time()

    def evaluate():
        return [sum(r['c'] for r in run_eval(m, ps, 0, cfg['max_ans'], keep_text=False)) / len(ps) for ps in ev]

    while time.time() - t0 < a.minutes * 60:
        probs = [p for p in (make_problem(rng, rng.choice(sp)) for _ in range(a.batch)) if p is not None]
        seq, pos, dpos, valid, states, P = batch(probs, [rng.randrange(cfg['pos_off_max']) for _ in probs],
                                                 [rng.randrange(a.dig_off_max) for _ in probs], dev)
        for g in opt.param_groups:
            g['lr'] = LR_ALL * min(1.0, (step + 1) / cfg['warmup_steps'])
        lp, _ = seq_logprobs(m, seq, pos, dpos, valid, states, P)
        am = (states >= 1) & (states <= 3)
        loss = -(lp.masked_fill(~am, 0.0)).sum() / am.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), cfg['grad_clip'])
        opt.step()
        step += 1
        if step % a.eval_every == 0:
            acc = evaluate()
            hist.append(dict(step=step, t=time.time() - t0, loss=float(loss), acc=[round(x, 4) for x in acc]))
            if first99 is None and min(acc) >= 0.99:
                first99 = step
            print(f'step {step} t={time.time() - t0:.0f}s loss={float(loss):.4f} min_acc={min(acc):.3f} '
                  f'mean_acc={sum(acc) / len(acc):.3f}', flush=True)
    acc = evaluate()
    res = dict(size=a.size, dig_off_max=a.dig_off_max, seed=a.seed, steps=step, minutes=a.minutes, batch=a.batch,
               first_step_all_99=first99, final={s['name']: round(x, 4) for s, x in zip(sp, acc)},
               gate0_pass=min(acc) >= 0.99, history=hist, device=torch.cuda.get_device_name(0))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f'supcontrol-{a.size}-off{a.dig_off_max}.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print('FINAL', json.dumps({k: v for k, v in res.items() if k != 'history'}), flush=True)


if __name__ == '__main__':
    main()
