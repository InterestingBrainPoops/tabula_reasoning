"""Orchestrator: env report, spawn the runs concurrently, merge metrics for the Grotto job page,
enforce the deadline, assemble report.json + results.tar.gz.

python run_sweep.py --deadline 2026-12-06T15:45:00Z [--runs xs,s,m,l,nt] [--preflight] [--resume-dir DIR]
A run is a size (v5 config, as in job a230c6d5) or ARM:SIZE:SEED, e.g. --runs B:s:0,B:s:1,A:m:0
(arms in configs.ARMS). --rollout-budget N stops every run after N rollouts as well as at the deadline.
"""
import argparse, datetime as dt, glob, json, os, shutil, subprocess, sys, tarfile, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))


def ensure_torch():
    """the shared CUDA container on the RTX 5090 has no torch: install it once into /tmp (the Sparks have it)."""
    try:
        import torch  # noqa
        return
    except ImportError:
        pass
    tgt = os.path.join(tempfile.gettempdir(), 'tp')
    print('installing torch into', tgt, flush=True)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', '--target', tgt, 'torch',
                           'numpy', '--index-url', 'https://download.pytorch.org/whl/cu128',
                           '--extra-index-url', 'https://pypi.org/simple'])
    sys.path.insert(0, tgt)
    os.environ['PYTHONPATH'] = tgt + os.pathsep + os.environ.get('PYTHONPATH', '')


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat()


def env_report(out):
    r = dict(python=sys.version, argv=sys.argv, cwd=os.getcwd(), nproc=os.cpu_count(),
             env={k: v for k, v in os.environ.items() if k.startswith('GROTTO') or k in ('HOME', 'TMPDIR')})
    try:
        import torch
        r.update(torch=torch.__version__, cuda=torch.version.cuda)
        if torch.cuda.is_available():
            r.update(dev=torch.cuda.get_device_name(0), cap=torch.cuda.get_device_capability(0),
                     mem=torch.cuda.mem_get_info())
        try:
            import triton
            r['triton'] = triton.__version__
        except Exception as e:
            r['triton'] = repr(e)
        if not torch.cuda.is_available():
            raise RuntimeError('no cuda (local smoke)')
        a = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(50):
            a @ a
        torch.cuda.synchronize(); r['bf16_tflops_4096'] = 50 * 2 * 4096 ** 3 / (time.time() - t) / 1e12
        x = torch.randn(64, 64, device='cuda'); torch.cuda.synchronize(); t = time.time()
        for _ in range(2000):
            x = x + 1
        torch.cuda.synchronize(); r['launch_us'] = (time.time() - t) / 2000 * 1e6
    except Exception as e:
        r['torch_err'] = repr(e)
    with open(os.path.join(out, 'env.json'), 'w') as f:
        json.dump(r, f, indent=1, default=str)
    print('ENV', json.dumps(r, default=str)[:1500], flush=True)
    return r


def write_metrics(path, obj):
    if not path:
        return
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def read_status(out, r):
    try:
        with open(os.path.join(out, f'status-{r}.json')) as f:
            return json.load(f)
    except Exception:
        return {}


def print_level_evals(work, runs, seen):
    """print each run's newest per-level greedy eval to the job log, so accuracy measured directly can be read
    while the job runs (the files themselves only leave the job in results.tar.gz at the end)."""
    for r in runs:
        pth = os.path.join(work, f'leveleval-{r}.jsonl')
        try:
            size = os.path.getsize(pth)
            if size == seen.get(r):
                continue
            with open(pth, 'rb') as f:
                f.seek(max(0, size - 400000))
                last = f.read().decode('utf-8', 'replace').strip().splitlines()[-1]
            d = json.loads(last)
            seen[r] = size
            print(f'LEVELEVAL {r} tag={d.get("tag")} step={d.get("step")} ro={(d.get("rollouts") or 0) / 1e6:.2f}M n={d["levels"][0]["n"]} | '
                  + ' '.join(f'{q["level"]}:{q["acc"]:.2f}' for q in d['levels']), flush=True)
        except Exception:
            pass


def pack(work, out):
    """everything except weights -> out/results.tar.gz (atomic). Grotto caps output file count and total size,
    so per-run files live in `work` and only this bundle + selected weights are exported."""
    tmp = os.path.join(work, '.results.tmp')
    with tarfile.open(tmp, 'w:gz') as tf:
        for pth in sorted(glob.glob(os.path.join(work, '*'))):
            b = os.path.basename(pth)
            if b.endswith('.pt') or b.startswith('.') or os.path.isdir(pth):
                continue
            try:
                tf.add(pth, arcname=b)
            except Exception as e:
                print('pack skip', b, repr(e), flush=True)
    part = os.path.join(out, '.results.part')
    shutil.copyfile(tmp, part)
    os.replace(part, os.path.join(out, 'results.tar.gz'))
    return os.path.getsize(os.path.join(out, 'results.tar.gz'))


def export_weights(work, out, runs, budget=220 * 2 ** 20, finals_only=False):
    """copy bf16 final weights, then mid-run snapshots, while total output stays under budget."""
    def used():
        return sum(os.path.getsize(p) for p in glob.glob(os.path.join(out, '*')) if os.path.isfile(p))
    cands = [os.path.join(work, f'final-{r}.pt') for r in runs]
    snaps = {r: [] if finals_only else sorted(glob.glob(os.path.join(work, f'snap-{r}-*.pt'))) for r in runs}
    for r in runs:  # the middle snapshot of every run first
        if snaps[r]:
            cands.append(snaps[r][len(snaps[r]) // 2])
    rest = [p for r in runs for p in snaps[r] if p not in cands]
    cands += sorted(rest, key=os.path.getsize)  # then as many others as fit, small runs first
    copied, skipped = [], []
    for p in cands:
        if not os.path.exists(p):
            continue
        if used() + os.path.getsize(p) > budget:
            skipped.append(os.path.basename(p))
            continue
        shutil.copyfile(p, os.path.join(out, os.path.basename(p)))
        copied.append(os.path.basename(p))
    print('EXPORT copied', copied, 'skipped', skipped, 'total MiB', round(used() / 2 ** 20, 1), flush=True)
    return dict(copied=copied, skipped=skipped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deadline', default='')
    ap.add_argument('--runs', default='xs,s,m,l,nt')
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--preflight-minutes', type=float, default=12)
    ap.add_argument('--resume-dir', default='')
    ap.add_argument('--rollout-budget', type=int, default=0)
    ap.add_argument('--set', default='', help='config overrides for every run, as JSON')
    ap.add_argument('--export-mib', type=int, default=220, help='size budget of exported weights')
    a = ap.parse_args()
    out = os.environ.get('GROTTO_OUTPUT_DIR', os.path.join(HERE, 'out'))
    os.makedirs(out, exist_ok=True)
    work = os.environ.get('ARITH_WORK') or os.path.join(tempfile.gettempdir(), 'arith_work')
    os.makedirs(work, exist_ok=True)
    mfile = os.environ.get('GROTTO_METRICS_FILE')
    sys.path.insert(0, HERE)
    from configs import run_tag
    specs = {}  # tag -> (size, arm, seed, variant)
    for r in a.runs.split(','):
        q = r.split(':')
        sp = (q[1], q[0], int(q[2]) if len(q) > 2 else 0, q[3] if len(q) > 3 else None) if len(q) > 1 \
            else (q[0], None, 0, None)
        specs[run_tag(*sp)] = sp
    runs = list(specs)
    start = time.time()
    write_metrics(mfile, dict(progress=0, stage='env', finished=0, resolved=0, total=len(runs)))
    ensure_torch()
    start = time.time()  # the clock of the run starts after any install
    env = env_report(work)
    env['work'] = work
    if a.preflight:
        deadline = start + a.preflight_minutes * 60
        eval_reserve = 150
    else:
        deadline = dt.datetime.fromisoformat(a.deadline.replace('Z', '+00:00')).timestamp()
        eval_reserve = 25 * 60
    rl_end = deadline - eval_reserve
    mid = start + (rl_end - start) / 2
    try:
        import buildinfo
        commit = buildinfo.COMMIT
    except Exception:
        commit = os.environ.get('ARITH_COMMIT')
    plan = dict(start=iso(start), deadline=iso(deadline), rl_end=iso(rl_end), mid=iso(mid), runs=runs,
                specs={k: list(v) for k, v in specs.items()}, rollout_budget=a.rollout_budget, set=a.set,
                commit=commit, preflight=a.preflight, hours_rl=(rl_end - start) / 3600)
    print('PLAN', json.dumps(plan), flush=True)
    with open(os.path.join(work, 'plan.json'), 'w') as f:
        json.dump(plan, f, indent=1)
    # Two threads per run: with 13 runs and the default (one OpenMP thread per core, 20 cores) two runs died at
    # start with "libgomp: Thread creation failed: Resource temporarily unavailable" (job 79d59185).
    envv = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONUNBUFFERED='1',
                OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    procs, cmds, born, retried = {}, {}, {}, set()
    for r in runs:
        size, arm, seed, var = specs[r]
        cmd = [sys.executable, os.path.join(HERE, 'grpo.py'), '--run', size, '--out', work,
               '--rl-end', str(rl_end), '--end', str(deadline), '--mid', str(mid)]
        if arm:
            cmd += ['--arm', arm, '--seed', str(seed)]
        if var:
            cmd += ['--var', var]
        if a.rollout_budget:
            cmd += ['--rollout-budget', str(a.rollout_budget)]
        if a.set:
            cmd += ['--set', a.set]
        if a.preflight:
            cmd.append('--preflight')
        if a.resume_dir:
            ck = os.path.join(a.resume_dir, f'checkpoint-{r}.pt')
            if os.path.exists(ck):
                cmd += ['--resume', ck]
        lf = open(os.path.join(work, f'log-{r}.txt'), 'a', buffering=1)
        procs[r] = (subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=envv, cwd=HERE), lf)
        cmds[r], born[r] = cmd, time.time()
        print(f'spawned {r}: {" ".join(cmd)}', flush=True)
        time.sleep(1.0)
    last_print = 0
    last_pack = time.time()
    pack_every = 120 if a.preflight else 1800
    killed = []
    util = []  # GPU utilisation samples (phase 0 timing)
    seen_le = {}
    while True:
        print_level_evals(work, runs, seen_le)
        try:
            u = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=10).stdout.split()
            util.append(float(u[0]))
        except Exception:
            pass
        for r, (p, lf) in list(procs.items()):  # a run that dies at start-up is started once more
            if p.poll() not in (None, 0) and time.time() - born[r] < 300 and r not in retried:
                retried.add(r)
                print(f'RESPAWN {r}: exit code {p.poll()} after {time.time() - born[r]:.0f}s', flush=True)
                procs[r] = (subprocess.Popen(cmds[r], stdout=lf, stderr=subprocess.STDOUT, env=envv, cwd=HERE), lf)
        alive = [r for r, (p, _) in procs.items() if p.poll() is None]
        st = {r: read_status(work, r) for r in runs}
        t = time.time()
        sc = {}
        nm = {r: r.replace('-', '_') for r in runs}
        for r in runs:
            sc[f'{nm[r]}_level'] = st[r].get('top', 0)
        if any(specs[r][1] for r in runs):  # arm runs: the health metric is within-group reward variance
            for r in runs[:7]:
                sc[f'{nm[r]}_wgv'] = round(st[r].get('wgv', 0.0) or 0.0, 4)
        else:
            for r in runs:
                sc[f'{r}_reward'] = round(st[r].get('reward', 0.0) or 0.0, 4)
        think_runs = [r for r in ('l', 'lk', 'm', 's', 'xs') if r in runs]
        for r in think_runs:
            if len(sc) >= 14:
                break
            sc[f'{r}_think'] = round(st[r].get('think', 0.0) or 0.0, 2)
        if st.get('l', {}).get('ood_acc') is not None:
            sc['l_ood_acc'] = round(st['l']['ood_acc'], 4)
        sc['rollouts_per_s'] = round(sum((st[r].get('rps') or 0) for r in runs), 1)
        sc = dict(list(sc.items())[:16])
        done = len(runs) - len(alive)
        phases = ','.join(f'{r}:{st[r].get("phase", "?")}' for r in runs)
        write_metrics(mfile, dict(progress=round(min(99.0, 100 * (t - start) / (deadline - start)), 2),
                                  stage=phases[:120], finished=done, resolved=done, total=len(runs), scalars=sc))
        if t - last_print > (60 if a.preflight else 300):
            print(f'[{iso(t)}] ' + ' | '.join(
                f'{r} {st[r].get("phase", "?")} s{st[r].get("step", 0)} L{st[r].get("top", 0)} '
                f'r={st[r].get("reward", 0) or 0:.2f} th={st[r].get("think", 0) or 0:.0f} '
                f'wgv={st[r].get("wgv", 0) or 0:.3f} mix={st[r].get("mixed", 0) or 0:.2f} '
                f'cov={st[r].get("cov_top", 0) or 0:.2f} stuck={st[r].get("stuck", 0)} '
                f'ro={(st[r].get("rollouts", 0) or 0) / 1e6:.2f}M' for r in runs), flush=True)
            last_print = t
        if t - last_pack > pack_every:
            try:
                print('packed results.tar.gz bytes', pack(work, out), flush=True)
            except Exception as e:
                print('pack failed', repr(e), flush=True)
            last_pack = time.time()
        if not alive:
            break
        if t > deadline + 300:
            for r in alive:
                procs[r][0].terminate()
                killed.append(r)
            time.sleep(20)
            for r in alive:
                if procs[r][0].poll() is None:
                    procs[r][0].kill()
            break
        time.sleep(15)
    print_level_evals(work, runs, seen_le)
    rc = {r: p.poll() for r, (p, _) in procs.items()}
    print('exit codes', rc, 'killed', killed, flush=True)

    # preflight: verify checkpoint resume reproduces step & curriculum
    resume_check = None
    r0 = runs[0]
    if a.preflight and os.path.exists(os.path.join(work, f'checkpoint-{r0}.pt')):
        import torch
        ck = torch.load(os.path.join(work, f'checkpoint-{r0}.pt'), map_location='cpu', weights_only=False)
        rd = os.path.join(work, 'resume_test')
        os.makedirs(rd, exist_ok=True)
        t0 = time.time()
        size, arm, seed, var = specs[r0]
        cmd = [sys.executable, os.path.join(HERE, 'grpo.py'), '--run', size, '--out', rd, '--rl-end',
               str(t0 + 45), '--end', str(t0 + 120), '--preflight', '--resume', os.path.join(work, f'checkpoint-{r0}.pt')]
        if arm:
            cmd += ['--arm', arm, '--seed', str(seed)]
        if var:
            cmd += ['--var', var]
        if a.set:
            cmd += ['--set', a.set]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE, env=envv)
        s2 = read_status(rd, r0)
        resume_check = dict(saved_step=ck['step'], saved_top=ck['cur']['top'], new_step=s2.get('step'),
                            new_top=s2.get('top'), rc=p.returncode, tail=p.stdout[-1500:] + p.stderr[-1500:])
        print('RESUME_CHECK', json.dumps(resume_check), flush=True)

    # report
    rep = dict(plan=plan, env=env, exit_codes=rc, killed=killed, respawned=sorted(retried),
               resume_check=resume_check, runs={},
               gpu_util=dict(n=len(util), mean=sum(util) / len(util), max=max(util)) if util else None)
    for r in runs:
        d = dict(status=read_status(work, r))
        for tag in ('mid', 'final'):
            pth = os.path.join(work, f'eval-{tag}-{r}.json')
            if os.path.exists(pth):
                with open(pth) as f:
                    d[f'eval_{tag}'] = json.load(f)
        pth = os.path.join(work, f'meta-{r}.json')
        if os.path.exists(pth):
            with open(pth) as f:
                d['meta'] = json.load(f)
        rep['runs'][r] = d
    with open(os.path.join(work, 'report.json'), 'w') as f:
        json.dump(rep, f, indent=1, default=str)
    for b in ('report.json', 'env.json', 'plan.json'):
        shutil.copyfile(os.path.join(work, b), os.path.join(out, b))
    print('packed results.tar.gz bytes', pack(work, out), flush=True)
    rep['export'] = export_weights(work, out, runs, budget=a.export_mib * 2 ** 20, finals_only=a.preflight)
    with open(os.path.join(out, 'report.json'), 'w') as f:
        json.dump(rep, f, indent=1, default=str)
    write_metrics(mfile, dict(progress=100, stage='done', finished=len(runs), resolved=len(runs), total=len(runs),
                              scalars=sc))
    print('REPORT written; bad exits:', {r: c for r, c in rc.items() if c != 0}, flush=True)
    sys.exit(0 if all(c == 0 for c in rc.values()) else 1)


if __name__ == '__main__':
    main()
