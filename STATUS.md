# STATUS

Short current-state handoff. Details and history are in `LOG.md`; working rules and Grotto facts are in `CLAUDE.md`.

Last updated: 2026-12-07 07:25Z.

## Now: phase 2 of run 2 is running on otachi
- **Job 1** `f3404393-0e27-4181-8161-f3e3d513af41`: A:s:0, A:m:0, B:s:0–2, B:m:0–2. Started about 07:09Z, all eight runs training at the 5-minute check. Stops at 60M rollouts per run or 2026-12-08 03:30Z. Expect 13–17 hours (B-s about 0.076M rollouts a minute, B-m about 0.06M).
- **Job 2** `4414424d-e606-4e2a-8782-0817fc68cb61`, queued behind job 1: C:s:0–1, C:m:0–1, D:nt:0. Stops at 60M rollouts per run or 2026-12-08 18:00Z.
- Code: commit 789bc3e (bundle file `354030e8-0add-4b15-a7f3-1427670bda23`). Allocation `c5732654-341a-44e5-90e4-f7c15a8d8553` on otachi runs to 2026-12-08 19:02Z.
- Do not poll. When a job ends: list artifacts, download `results.tar.gz` (scratchpad `ft/dl.py`), verify the hash, run `tools/runstats.py`, delete the `.pt` outputs from Grotto after downloading the final weights.

## Launch configuration ("both25")
- Arms B, C, D: strict answers; per-token saturation-aware push on all-wrong groups; all-right groups reinforced; sampling weight (1 − p̂) with shares 60% unsolved / 25% rehearsal / 15% probe; coverage unlocks; stall-open after 5M rollouts without a coverage gain; per-level entropy floor; add-first level order (B and D `bridge_add`, C `v5_add`).
- Arm A: v5 algorithm and level list with strict answers, 5e-4, no scratchpad.
- All arms: one learning rate 5e-4, no scratchpad, 60M-rollout budget.

## What the preflights established (LOG 03:10Z–06:50Z, 2026-12-07)
- The push as first specified (advantage −b) vanishes on confident wrong answers. The saturation-aware form works; raising the weight on the old form only adds noise.
- The whole-answer form of the push fails: the model escapes into 24-digit answers whose probability, and so gradient, is near zero.
- Change 0 alone deadlocks (96% of minibatches skipped). It is only safe next to a working push.
- Strict answers are fine. Padded answers had inflated every earlier entropy number.
- The launch family learns two-digit answers from scratch: B1 mastered with a 0.0% entry pass rate; in preflight 4 one `both25` seed had B1–B6 at 94–99% greedy within 4.4M rollouts. One-digit multiplication reached 85–98% coverage in 2.9M rollouts (run 1: 73–76% after 96M).
- Old levels wobble (greedy 65–100%) while new ones are learned. `both25` kept 97% and 94% greedy accuracy on mastered levels in its two seeds; the plain push kept 94% and 89%.
- The tracker's retention (`ret`) lags and uses a stricter threshold than greedy. Judge retention by the exhaustive greedy eval on mastered levels.
- Gate 0 passed: supervised control 99.8–100% on every level; digit offsets cost 2× the updates and do not change accuracy.

## Caveats for the analysis
- Arm A's schedules follow the clock (about a 20-hour horizon) but A stops on the rollout budget after about 7 hours, so its learning rate never decays. Arm B's schedules follow rollouts.
- `both25` was chosen on two seeds at about 4M rollouts with large seed-to-seed spread.
- Checkpoints are not exported from the job; a crash loses weights but not metrics or evals.
- Arm A is not a strict rerun of run 1 (5e-4, no scratchpad, strict answers).

## After the jobs
1. Analyse against the brief's success criteria: levels 0–6 at 99% exhaustive greedy in every seed; two-digit + and − with real two-digit operands at 90% greedy in at least two of three seeds; rollouts to master each level with the spread across seeds.
2. Extend `tools/extract.py` and the results page as listed in the brief ("Results page updates"), keeping run 1's data keys; republish.
3. Clean up Grotto and return the allocation.
4. Phase 3 scratchpad pilot starts only if phase 2 meets its success criteria.

## Repo
- `main` holds everything up to the launch (merge commit `c76c9d9`). Work continues on `next-run-signal-fix`. The GitHub CLI is not installed here, so merges are done locally.

## Run 1 (done)
- Job a230c6d5, results in `results/main/`. Results page: https://claude.ai/artifact/EMsd7MEahzWG5jpQ9F7fmt (narrative corrected 2026-12-07).

## Paths
- Scratchpad: `C:\Users\donut\AppData\Local\Temp\claude\s\928851040440\scratchpad` (`bench/.venv` torch venv, `ft/` transfer helpers, `pf1_x`–`pf4_x` unpacked preflights, `pfB*_work` local runs, `secs.py` render check). It can be cleared by a reboot.
