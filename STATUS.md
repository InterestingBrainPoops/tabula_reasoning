# STATUS: arith RLVR sweep

See CLAUDE.md for the required final deliverable (an interactive results website) and the Grotto facts.

## Timeline (all times PST, 2026-12-05/06)
- 20:33: plan approved. Hard stop is 08:00 PST = 2026-12-06T16:00Z.
- 20:40: owner allocation `605eb567-39cc-41d8-801e-59595b0426b9` on otachi (13 h).
- 20:41: env probe job `a9ef045c`: Python 3.12.3, torch 2.15.0a0 nv26.10, CUDA 13.4, GB10. Exit 0.
- 20:47: bundle v1 uploaded. File IDs:
  - part00 `9e238439-4cb4-4e9d-9993-b70828097b3c`
  - part01 `48222aae-6caa-4c36-bd66-6fef7b55e1b3`
  - part02 `75640cb2-58a7-4ee4-85d4-cb3ce9a21e08`
- 20:48: preflight job `e5f58835-53cd-4b2b-80f1-9fef74e83ae4` (14 min, all 5 runs). Exit 0, all runs reached L1.
  - Resume check failed: `torch.set_rng_state` needs a CPU ByteTensor. Fixed with `.cpu()`.
  - Generation was the bottleneck (l: 17 s gen + 6 s train per step). The mean scratch was ~1-20 tokens but the max was ~256, so every batch decoded ~280 steps over all rows.
    - Fixed by compacting finished rows out of the decode batch (decode is KV-bandwidth bound). Verified identical greedy output.
    - Fixed training cost with length-sorted micro-batches, each trimmed to its own longest rollout.
  - Grotto output limits found: object storage caps the job's total output at about 256 MiB (later .pt files were rejected), and there is also a file-count limit.
    - Fix: per-run files now live in a work dir (`/tmp/arith_work`).
    - `run_sweep` packs `results.tar.gz` into the output every 30 min and at the end.
    - It exports bf16 `final-R.pt` plus mid snapshots under a 220 MiB budget. Checkpoints are not exported.
  - Download path verified. `file_transfer.py` doesn't run on Windows (O_NOFOLLOW / getuid), so:
    - Download: curl GET `{baseUrl}/parts/0` with an `Authorization` header read from a file.
    - Upload: `files_create`, then a patched helper copy (scratchpad `ft/file_transfer_win.py`, called via `ft/up.py`).
- 21:24: bundle v4 inputs, uploaded via files_create:
  - part00 `3736f0be-6491-4a6c-8020-5ca56c0f0e35`
  - part01 `997f3545-fb7d-4845-9934-7ec0e9177aad`
  - part02 `df5dd8a1-a40c-4426-a153-708e0afd1137`
- 21:44: **main job `37880045-9655-45ea-9f3b-c444bbcef44a`**
  - args: `--deadline 2026-12-06T15:40:00Z --runs xs,s,m,l,nt,lk`
  - timeout 36799 s, so it is killed at about 15:58Z. The allocation ends at 1796578433 (about 16:13Z).

## Job command
Unpack one-liner, then run `run_sweep.py`. The args are in `tools/` notes and in the preflight job record.
```
python3 -c "import base64,glob,io,os,sys,tarfile,tempfile,runpy;i=os.environ.get('GROTTO_INPUT_DIR','/input');d=tempfile.mkdtemp();tarfile.open(fileobj=io.BytesIO(base64.b64decode(b''.join(open(f,'rb').read() for f in sorted(glob.glob(i+'/bundle.part*'))))),mode='r:gz').extractall(d);sys.path.insert(0,d);sys.argv=[d+'/run_sweep.py']+sys.argv[1:];runpy.run_path(d+'/run_sweep.py',run_name='__main__')" --deadline 2026-12-06T15:45:00Z
```

## Outputs (per run R in xs,s,m,l,nt,lk; per-run files are inside results.tar.gz; GROTTO_OUTPUT_DIR holds results.tar.gz, report/env/plan.json, final-R.pt (bf16 dict: model, step, t, top, cfg), and some snap-R-*.pt)
- `metrics-R.jsonl`: one line per step.
- `samples-R.jsonl.gz`: 16 rollouts every 20 steps.
- `curriculum-R.jsonl`: unlock events.
- `probe-R.jsonl`: greedy accuracy on the fixed probe set every 15 min.
- `transcripts-R.jsonl.gz`: greedy transcripts by level every 20 min.
- `eval-{mid,final}-R.json(.jsonl.gz)`: the eval grid at budgets train / 2× / 0, every problem recorded.
- `snap-R-*.pt`: hourly bf16 weights.
- `final-R.pt`, `checkpoint-R.pt`
- `env.json`, `plan.json`, `report.json`
- `results.tar.gz`: everything except the weights.

## Grotto storage (user warned the quota is running low)
- 05:50Z: deleted all 16 preflight .pt files (checkpoint/final/snap, ~260 MB) and the bundle v1–v3 inputs. Kept the preflight's small artifacts. Its results.tar.gz was already downloaded to the scratchpad (`pf/`).
- The main job exports results.tar.gz plus at most 220 MiB of bf16 weights. After downloading them, delete the .pt files, and the rest of the job's files once the site is published.
- Grotto charts: metrics_history has a point every 15 s. The bold line is Grotto's smoothing, which is why level shows non-integer values such as 0.92. The first point is all zeros because it is written before the runs report.

## v4 run stalled, relaunched as v5 (user pre-approved curriculum easing on a stall; "do what you need to do")
- Job 37880045 (bundle v4), 05:46–06:09Z: all 6 runs stuck at L1 ('a+b 1d') for about 20 min.
  - xs, s and nt were flat at r≈0.45–0.5 for 3–5k steps.
  - l's scratch went 66 → 1 token; m's scratch rose to about 156 while its reward fell.
  - Preflight metrics show the cause: frac_keep fell to 0 within about 200 steps. The answers became deterministic, so every GRPO group was all right or all wrong and gave no signal. The entropy bonus (0.003, decaying) was too weak, and dropped groups got no entropy gradient at all.
  - Stopped at 06:09Z. Its outputs (if any) were not needed.
- Bundle v5 changes:
  1. Adaptive answer-token entropy floor. The target is 0.25 → 0.08 nats, the coefficient adapts in log space within [1e-3, 0.5], and it applies to the kept rollouts plus 25% of B from zero-variance groups, whose advantage is 0, so they only carry the entropy term. The scratch entropy bonus stays as before.
  2. Eased curriculum, 21 levels: added 'a+b 1d no carry' (bound 9), 'a-b 1d', 'a*b 1d', 'a+-b 2d small' (bound 99) and '3 terms 1d +-'.
  3. unlock_thresh 0.8 → 0.75. Stall failsafe: after 3M rollouts at the top level with ema ≥ 0.55, the next level unlocks with `forced=True` in curriculum-R.jsonl.
  - New metrics fields: n_extra, c_ans, ans_target, ent_ans, ent_scr.
  - Inputs: part00 `a3a1cade-0099-4f00-bc5c-6a20f52a81d8`, part01 `a1daa979-fda5-4ca4-910e-07675100fdf2`, part02 `2fb6fec2-59fb-46db-add9-6f738e096b3e`, part03 `91e5d6b1-6d21-4e8a-8e53-b37a0bab0bf5`.
- **Main job is now `a230c6d5-f75c-4d2c-b476-07deabb9bc9b`** (deadline 15:40Z, timeout 35250 s). The user won't message again during the run: monitor, intervene if needed, then build the site.
- 07:50Z check: xs L4 s9.4k | s L5 s7.0k | m L7 s6.5k (L5 plateau ~3.6k steps broke at ~07:31, jumped L6+L7) | l L2 s2.1k (scratch back to ~31) | nt L3 s6.9k | lk L2 s0.5k (scratch ~116).
  No intervention: per step, l's L2 plateau (~1.5k steps) is shorter than plateaus that resolved on their own (m L5 ~3.6k, nt L2 ~3.2k). Thinking runs are slow per wall-clock because decode dominates; see the chat analysis.
  Grotto history plots so far: scratchpad/plot_*.py, using joblog_v5.txt for step anchors.

## Website (built ahead of time, tested on preflight data)
- `site/index.html` is a plain multi-file page. It reads `site/data/{summary,curves,hists,probes,errors}.json`, loads `transcripts-R.json` per run when needed, and gets the headline, lede and methods text from `site/story.js` (window.HEADLINE / LEDE / STORY). It has an x-axis switch (hours or steps) and run chips.
- `tools/extract.py RESULTS_DIR site/data --grotto grotto_history.json --label main` regenerates all the data files.
- Render check: `uv run --no-project --with playwright python <scratchpad>/secs.py site <out> 1280 light top,size,...` (headless Edge via channel='msedge').
- END-OF-RUN STEPS:
  1. Wait for job a230c6d5 to finish.
  2. Save `metrics_history`, writing the JSON to a file.
  3. List the artifacts. Download results.tar.gz and the weights (files_transfer, then curl with the auth header from a file), each into its own new folder.
  4. Extract into `site/data`, rewrite story.js, run the render check, then publish_files (index.html, story.js, data/*) with title "Arithmetic from scratch", icon chart.
  5. Delete the .pt outputs on Grotto, then return allocation 605eb567.

## Side quest: l-model speed work (2026-12-06, from 08:45Z)
- Code:
  - `src/fastgen.py`: FastDecoder with CUDA graphs, optional power-of-two compaction, and 'manual' or 'sdpa' attention.
  - `tools/bench.py` (also copied to `src/bench.py` for bundling) and `src/bench5090.py` (installs torch itself).
  - Not used by the live run.
- 5090 allocations: ff9be88b and 4d44ff63 have **both been returned**. Bench jobs: 73e07ac8, 557116ac, d3489f84, 5240a96f. Performance work is closed for this run.
- Results and details: see LOG.md entries from 08:45Z on.

## 2026-12-06 ~17:50Z: main job done; website in progress
- Job a230c6d5 completed, exit 0 (9.13 h).
- Downloaded and verified into `results/main/`: results.tar.gz, final-*.pt, hist_final.json. Unpacked copy in scratchpad `main_x/`.
- `site/data/` regenerated from the main results. `site/data/leveleval.json` comes from `tools/level_eval.py` (local per-level greedy eval of the final weights).
- `site/story.js` holds the final narrative. The index.html changes are the per-level chart and table, hero cards showing "solves L0–Lk", and a control section driven by levels.
- Remaining:
  - final render check, then publish_files (title "Arithmetic from scratch", icon chart)
  - delete the .pt files on Grotto (30 files: final-* and snap-*)
  - return allocation 605eb567
- 2026-12-06 ~18:10Z: **DONE.**
  - Site published: https://claude.ai/artifact/EMsd7MEahzWG5jpQ9F7fmt (slug 6c30e010-…, version 1796578115-df04, private).
  - Grotto .pt files deleted; otachi allocation returned.
  - Local copies are in `results/main/`.

## Next run (brief of 2026-12-06): implementation state
- Branch `next-run-signal-fix`. Brief: `Arithmetic from scratch next-run handoff brief.md`. Details in LOG.md from 2026-12-07 02:40Z.
- Code done: changes 0–6 behind flags (`src/configs.py` ARMS A/B/C/D/F0), tracker and sampler (`src/frontier.py`), bridge levels (`src/arith.py`), metrics and hourly level / exhaustive evals (`src/grpo.py`), arm and seed plumbing (`src/run_sweep.py`).
- Tools: `tools/gate1.py` (Gate 1), `tools/runstats.py` (post-hoc summary), `tools/offset_eval.py`, `src/sup_control.py`.
- Run a run locally: `ARITH_WORK=<dir> GROTTO_OUTPUT_DIR=<dir> python src/run_sweep.py --preflight --preflight-minutes 14 --runs B:s:0 --rollout-budget 60000000`.
- Bundle for a job: `BUNDLE_PART=200000 python tools/bundle.py` gives one part (benchmarks excluded) and writes the commit into `src/buildinfo.py`.
- Hardware seen 2026-12-07 02:50Z, all free and available: otachi and knifehead (GB10, jobs up to 86,400 s via grotto-hub-vllm/run) and the RTX 5090 (jobs capped at 7,200 s, 64 MiB output). A 9-hour arm cannot run on the 5090 in one job, so phase 2 is planned on the two Sparks.
- Phase 0 so far: digit-offset eval done (`results/phase0/offset_eval.json`): accuracy of the a230c6d5 s and m weights is identical at every offset 0–23 on levels 0–6.
- Not done yet: Gate 1 pass, supervised control, change-0 check (arm F0), Spark timing, overnight launch, results page update.
