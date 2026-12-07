"""Benchmark: torch.compile'd decode step (inside our CUDA graphs) and the CUDA-graph-captured training step,
for the l and xs models.  python3 bench_compile.py [--no-compile] [--small]
Writes bench-compile.json to GROTTO_OUTPUT_DIR (or cwd)."""
import json, os, shutil, subprocess, sys, time

OUT = os.environ.get('GROTTO_OUTPUT_DIR', '.')
MF = os.environ.get('GROTTO_METRICS_FILE')
T0 = time.time()


def metric(stage, progress):
    if MF:
        with open(MF + '.tmp', 'w') as f:
            json.dump(dict(progress=progress, stage=stage, scalars={}), f)
        os.replace(MF + '.tmp', MF)


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


metric('install', 0.01)
try:
    import torch  # noqa
except ImportError:
    tgt = '/tmp/tp'
    log('installing torch (cu128) + ziglang into', tgt)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', '--target', tgt, 'torch', 'numpy',
                           'ziglang', '--index-url', 'https://download.pytorch.org/whl/cu128',
                           '--extra-index-url', 'https://pypi.org/simple'])
    sys.path.insert(0, tgt)
    os.environ['PYTHONPATH'] = tgt + os.pathsep + os.environ.get('PYTHONPATH', '')
# Triton needs a C compiler for its launcher stubs; the shared container has none -> zig cc
if os.name != 'nt' and not (shutil.which('gcc') or shutil.which('cc') or os.environ.get('CC')):
    w = '/tmp/zcc'
    with open(w, 'w') as f:
        f.write('#!/bin/sh\nexec "%s" -m ziglang cc "$@"\n' % sys.executable)
    os.chmod(w, 0o755)
    os.environ['CC'] = w
    log('CC ->', w)
import copy, statistics
import torch
import torch._dynamo
torch._dynamo.config.cache_size_limit = 256
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, generate, seq_logprobs, allowed_table
from fastgen import FastDecoder
from fasttrain import GraphedTrainer, eager_train_step
from configs import RUNS
from bench import make_prompts

NO_COMPILE = '--no-compile' in sys.argv
SMALL = '--small' in sys.argv
res = dict(info=dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__), decode=[], train=[], checks={})
log(res['info'])


def dump():
    with open(os.path.join(OUT, 'bench-compile.json'), 'w') as f:
        json.dump(res, f, indent=1)


def t1(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t, out


def med(fn, n=5):
    return statistics.median([t1(fn)[0] for _ in range(n)])


def greedy_ok(m, ro, P):
    with torch.no_grad():
        lp, _ = seq_logprobs(m, ro['seq'], ro['pos'], ro['dpos'], ro['valid'], ro['states'], ro['P'])
        S = ro['seq'].shape[1]
        causal = torch.ones(S - 1, S - 1, dtype=torch.bool, device='cuda').tril()
        eye = torch.eye(S - 1, dtype=torch.bool, device='cuda')
        msk = (causal[None] & ro['valid'][:, None, :S - 1]) | eye[None]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = m(ro['seq'][:, :-1], ro['pos'][:, :-1], ro['dpos'][:, :-1], msk[:, None])[:, P - 1:].float()
        lg = lg.masked_fill(~allowed_table('cuda')[ro['states']], float('-inf'))
        mx = torch.log_softmax(lg, -1).max(-1).values
        return ((mx - lp) < 0.02)[ro['states'] != 4].float().mean().item()


PLAN = {'l': dict(decode=[(512, 128), (2048, 128)], train=[(2048, 128), (2048, 32)]),
        'xs': dict(decode=[(2048, 2), (2048, 8)], train=[(2048, 2), (2048, 8)])}
if SMALL:
    PLAN = {'xs': dict(decode=[(512, 8)], train=[(512, 8)]), 'l': dict(decode=[(256, 32)], train=[(512, 32)])}
nstage = sum(len(v['decode']) + len(v['train']) for v in PLAN.values())
k = 0
for R, plan in PLAN.items():
    c = RUNS[R]
    torch.manual_seed(0)
    m = GPT(c['d'], c['L'], c['H']).cuda()
    # ---------------- decode: graph (eager kernels) vs graph (torch.compile kernels)
    if not NO_COMPILE:
        try:
            pr, po, do = make_prompts(64, seed=1)
            P = max(map(len, pr))
            tc = time.time()
            fdc = FastDecoder(m, 64, P, 24, min_scratch=24, greedy=True, bucket=8, attn='manual', compile=True)
            res['checks'][f'{R}_greedy_compiled'] = greedy_ok(m, fdc.generate(pr, po, do), P)
            fds = FastDecoder(m, 64, P, 24, min_scratch=24, bucket=8, attn='manual', compile=True)
            g1, g2 = fds.generate(pr, po, do)['gen'], fds.generate(pr, po, do)['gen']
            res['checks'][f'{R}_sampled_rows_differ_between_calls'] = (g1 != g2).any(1).float().mean().item()
            log(R, 'compile checks', {kk: v for kk, v in res['checks'].items() if kk.startswith(R)}, f'{time.time() - tc:.0f}s')
        except Exception as e:
            log(R, 'COMPILE FAILED', type(e).__name__, str(e)[:400])
            res['checks'][f'{R}_compile_error'] = type(e).__name__ + ': ' + str(e)[:400]
            NO_COMPILE = True
        dump()
    for B, T in plan['decode']:
        metric(f'{R} decode B{B} T{T}', k / nstage); k += 1
        pr, po, do = make_prompts(B)
        P = max(map(len, pr))
        row = dict(model=R, B=B, T=T)
        row['baseline_s'] = med(lambda: generate(m, pr, T, po, do, min_scratch=T), 3)
        fd = FastDecoder(m, B, P, T, min_scratch=T, bucket=8, attn='manual')
        fd.generate(pr, po, do)
        row['graph_s'] = med(lambda: fd.generate(pr, po, do))
        fd = None
        torch.cuda.empty_cache()
        if not NO_COMPILE:
            try:
                tc = time.time()
                fd = FastDecoder(m, B, P, T, min_scratch=T, bucket=8, attn='manual', compile=True)
                fd.generate(pr, po, do)
                row['compile_warmup_s'] = time.time() - tc
                row['graph_compiled_s'] = med(lambda: fd.generate(pr, po, do))
                row['compiled_vs_graph_x'] = row['graph_s'] / row['graph_compiled_s']
                row['compiled_vs_baseline_x'] = row['baseline_s'] / row['graph_compiled_s']
            except Exception as e:
                row['compile_error'] = type(e).__name__ + ': ' + str(e)[:300]
            fd = None
            torch.cuda.empty_cache()
        row['graph_vs_baseline_x'] = row['baseline_s'] / row['graph_s']
        log('DECODE', json.dumps({kk: round(v, 4) if isinstance(v, float) else v for kk, v in row.items()}))
        res['decode'].append(row)
        dump()
    # ---------------- training: eager micro-batches (flash path) vs graph-captured micro-batches
    for B, T in plan['train']:
        metric(f'{R} train B{B} T{T}', k / nstage); k += 1
        pr, po, do = make_prompts(B, seed=7)
        ro = generate(m, pr, T, po, do, min_scratch=max(1, T // 2))  # varied lengths in [T/2, T]
        adv = torch.randn(B, device='cuda')
        row = dict(model=R, B=B, T=T, gen_len_mean=(ro['states'] != 4).sum(1).float().mean().item())
        # gradient check with lr=0 (params unchanged), grads left in .grad
        mc = copy.deepcopy(m)
        o0 = torch.optim.AdamW(mc.parameters(), lr=0.0, weight_decay=0.0)
        eager_train_step(mc, o0, ro, adv)
        ge = [p.grad.detach().clone() for p in mc.parameters()]
        gt = GraphedTrainer(mc, o0)
        gt.step(ro, adv)
        gg = [p.grad.detach().clone() for p in mc.parameters()]
        num = sum(((a - b).float() ** 2).sum() for a, b in zip(ge, gg)).sqrt()
        den = sum((a.float() ** 2).sum() for a in ge).sqrt()
        row['grad_rel_err'] = (num / den).item()
        row['n_graphs'] = len(gt.graphs)
        del gt, mc, o0
        torch.cuda.empty_cache()
        # timing with a real optimizer
        mt = copy.deepcopy(m)
        opt = torch.optim.AdamW(mt.parameters(), lr=1e-5)
        eager_train_step(mt, opt, ro, adv)
        row['train_eager_s'] = med(lambda: eager_train_step(mt, opt, ro, adv))
        gt = GraphedTrainer(mt, opt)
        tc = time.time()
        gt.step(ro, adv)
        row['capture_s'] = time.time() - tc
        row['train_graphed_s'] = med(lambda: gt.step(ro, adv))
        row['graphed_vs_eager_x'] = row['train_eager_s'] / row['train_graphed_s']
        row['mem_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
        torch.cuda.reset_peak_memory_stats()
        log('TRAIN', json.dumps({kk: round(v, 4) if isinstance(v, float) else v for kk, v in row.items()}))
        res['train'].append(row)
        del gt, mt, opt
        torch.cuda.empty_cache()
        dump()
    del m
    torch.cuda.empty_cache()
metric('done', 1.0)
dump()
log('done')
