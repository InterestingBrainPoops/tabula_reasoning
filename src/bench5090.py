"""Speed benchmark for the l model on a CUDA box that has no torch preinstalled (Grotto shared 5090).
Installs torch into /tmp if needed, then times decode variants and the training update with interleaved
repeats (median), and writes bench-5090.json to GROTTO_OUTPUT_DIR.  Run: python3 bench5090.py [--quick]"""
import json, os, subprocess, sys, time

OUT = os.environ.get('GROTTO_OUTPUT_DIR', '.')
MF = os.environ.get('GROTTO_METRICS_FILE')
T0 = time.time()


def metric(stage, progress, **sc):
    if not MF:
        return
    tmp = MF + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(dict(progress=progress, stage=stage, scalars=sc), f)
    os.replace(tmp, MF)


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


metric('install torch', 0.01)
try:
    import torch  # noqa
except ImportError:
    tgt = '/tmp/tp'
    log('installing torch (cu128) into', tgt)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', '--target', tgt, 'torch', 'numpy',
                           '--index-url', 'https://download.pytorch.org/whl/cu128',
                           '--extra-index-url', 'https://pypi.org/simple'])
    sys.path.insert(0, tgt)
import statistics
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, generate, seq_logprobs, allowed_table
from fastgen import FastDecoder
from configs import RUNS
from bench import make_prompts, train_step, seq_logprobs_rightpad

QUICK = '--quick' in sys.argv
log('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0),
    'mem GiB', round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1))
MODEL = sys.argv[sys.argv.index('--model') + 1] if '--model' in sys.argv else 'l'
c = RUNS[MODEL]
torch.manual_seed(0)
m = GPT(c['d'], c['L'], c['H']).cuda()
opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
res = dict(info=dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, params=m.n_params(), model=MODEL), rows=[], checks={})


def t1(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t, out


def dump():
    with open(os.path.join(OUT, f'bench-5090-{MODEL}.json'), 'w') as f:
        json.dump(res, f, indent=1)


# ---- correctness: greedy tokens must be the argmax under a full forward of the reference model
def greedy_check(ro, P):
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


pr, po, do = make_prompts(64, seed=1)
P = max(map(len, pr))
res['checks']['greedy_ref'] = greedy_check(generate(m, pr, 24, po, do, greedy=True, min_scratch=24), P)
for attn in ('sdpa', 'manual'):
    res['checks'][f'greedy_fast_{attn}'] = greedy_check(
        FastDecoder(m, 64, P, 24, min_scratch=24, greedy=True, attn=attn, bucket=8).generate(pr, po, do), P)
log('checks', res['checks'])

VARIANTS = [('sdpa_b64', dict(bucket=64, attn='sdpa')), ('sdpa_b16', dict(bucket=16, attn='sdpa')),
            ('manual_b16', dict(bucket=16, attn='manual')), ('manual_b8', dict(bucket=8, attn='manual')),
            ('manual_b8_eager', dict(bucket=8, attn='manual', use_graph=False))]
GRID = [(512, 128), (2048, 32), (2048, 128), (2048, 256), (4096, 128), (8192, 32), (8192, 128)]
if QUICK:
    GRID = [(2048, 32), (2048, 128)]
if '--skip-grid' in sys.argv:
    GRID = []
if '--grid' in sys.argv:
    GRID = [tuple(int(v) for v in x.split('x')) for x in sys.argv[sys.argv.index('--grid') + 1].split(',')]
for gi, (B, T) in enumerate(GRID):
    metric(f'B{B} T{T}', 0.05 + 0.9 * gi / len(GRID))
    try:
        pr, po, do = make_prompts(B)
        P = max(map(len, pr))
        # variants run one after another (3 reps each, median), one decoder resident at a time
        med, ro = {}, None
        ts = []
        for rep in range(3):
            dt, ro = t1(lambda: generate(m, pr, T, po, do, min_scratch=T))
            ts.append(dt)
        med['baseline'] = statistics.median(ts)
        for name, kw in VARIANTS:
            try:
                fd = FastDecoder(m, B, P, T, min_scratch=T, **kw)
                fd.generate(pr, po, do)
                med[name] = statistics.median([t1(lambda: fd.generate(pr, po, do))[0] for _ in range(3)])
            except Exception as e:
                log('variant fail', name, B, T, type(e).__name__, str(e)[:120])
            fd = None
            torch.cuda.empty_cache()
        ntok = B * (T + 3)
        row = dict(B=B, T=T, tokens=ntok, baseline_s=med['baseline'], baseline_tok_s=ntok / med['baseline'])
        for k, v in med.items():
            if k != 'baseline':
                row[k + '_s'] = v
                row[k + '_x'] = med['baseline'] / v
        best = min((v, k) for k, v in med.items())
        row['best'] = best[1]
        row['best_tok_s'] = ntok / best[0]
        torch.cuda.empty_cache()
        tb, tr = [], []
        for rep in range(3):
            tb.append(t1(lambda: train_step(m, opt, ro))[0])
            tr.append(t1(lambda: train_step(m, opt, ro, fn=seq_logprobs_rightpad))[0])
        row['train_base_s'] = statistics.median(tb)
        row['train_rightpad_s'] = statistics.median(tr)
        row['step_base_s'] = med['baseline'] + row['train_base_s']
        row['step_best_s'] = best[0] + min(row['train_base_s'], row['train_rightpad_s'])
        row['step_speedup'] = row['step_base_s'] / row['step_best_s']
        row['mem_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
        torch.cuda.reset_peak_memory_stats()
        log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))
        res['rows'].append(row)
    except Exception as e:  # OOM (graph capture can raise AcceleratorError instead)
        log("FAIL at", B, T, type(e).__name__, str(e)[:160])
        res["rows"].append(dict(B=B, T=T, error=type(e).__name__ + ": " + str(e)[:160]))
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    dump()
# ---- natural (sampled) lengths with a long tail, budget 256: where compaction matters
if '--tail' in sys.argv:
    res['tail'] = []
    TB = int(sys.argv[sys.argv.index('--tail-budget') + 1]) if '--tail-budget' in sys.argv else 256
    for B in (2048, 4096):
        metric(f'tail B{B}', 0.95)
        try:
            pr, po, do = make_prompts(B, seed=6)
            P = max(map(len, pr))
            row = dict(B=B, budget=TB)
            ts = []
            for _ in range(3):
                dt, ro = t1(lambda: generate(m, pr, TB, po, do))
                ts.append(dt)
            gl = (ro['states'] != 4).sum(1).float()
            row.update(len_mean=gl.mean().item(), len_p90=gl.quantile(0.9).item(), len_max=gl.max().item(),
                       baseline_s=statistics.median(ts))
            for name, kw in [('graph_b16', dict(bucket=16, attn='manual')),
                             ('graph_b16_compact', dict(bucket=16, attn='manual', compact=True)),
                             ('graph_b64_sdpa_compact', dict(bucket=64, attn='sdpa', compact=True))]:
                fd = FastDecoder(m, B, P, TB, **kw)
                fd.generate(pr, po, do)
                row[name + '_s'] = statistics.median([t1(lambda: fd.generate(pr, po, do))[0] for _ in range(3)])
                row[name + '_x'] = row['baseline_s'] / row[name + '_s']
                fd = None
                torch.cuda.empty_cache()
            log('TAIL', json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}))
            res['tail'].append(row)
        except Exception as e:
            log('tail fail', B, type(e).__name__, str(e)[:160])
        dump()
if '--skip-grid' in sys.argv:
    pass
metric('done', 1.0)
dump()
log('done')
