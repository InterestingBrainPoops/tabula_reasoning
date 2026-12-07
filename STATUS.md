# STATUS

Short current-state handoff. Details and history are in `LOG.md`; working rules and Grotto facts are in `CLAUDE.md`. The old run-1 timeline that used to live here is in `LOG.md` and in git (`git show c277d1a:STATUS.md`).

Last updated: 2026-12-07 03:10Z.

## Run 1: done
- Job a230c6d5 (v5), 9.07 h of RL on otachi, exit 0. Data: `results/main/` (results.tar.gz, final weights, Grotto history, level eval).
- Results page published and corrected on 2026-12-07: https://claude.ai/artifact/EMsd7MEahzWG5jpQ9F7fmt (version `1796612184-4018`, private).
- Reading: the runs were starved of learning signal (under 1% of rollouts in mixed groups). Level 7 accuracy is the one-digit share of that level. No model used its scratchpad.
- Grotto: run-1 weights deleted, otachi allocation returned. No allocation is held right now.

## Run 2: in progress
Plan: `Arithmetic from scratch next-run handoff brief.md`. Branch `next-run-signal-fix` (not pushed).

**Done**
- Brief checked against the logs and weights; it holds (LOG 02:52Z).
- Code: changes 0–6 behind flags, arms A / B / C / D / F0, tracker and frontier sampler, bridge levels B1–B6, signal metrics, hourly level and exhaustive evals, arm / seed / rollout-budget plumbing.
- Tools: `tools/gate1.py`, `tools/runstats.py`, `tools/offset_eval.py`, `src/sup_control.py`.
- Phase 0 step 4: accuracy does not vary with digit offset (`results/phase0/offset_eval.json`).
- Results page narrative corrected and republished.

**Gate 1: not passed**
- Local preflight of B:s:0 failed every check (`results/phase1/`, LOG 03:10Z). Level 1 stopped at 84% coverage with up to 58 stuck problems; mixed share 0.9%.
- Cause: softmax saturation. The zero-variance push is proportional to (1 − p), so it vanishes on confidently wrong answers. Adam's memory of large mixed-group steps shrinks it further.
- Also found: models pad correct answers with extra zeros, which inflates measured answer entropy (LOG 03:10Z). Not changed; needs the owner's call.

**In progress**
- Supervised control (phase 0 step 3) running locally: `results/phase0/supcontrol-off{24,1}.log`.
- Preflight variants for the RTX 5090, side by side: larger `zv_weight`, and a saturation-aware zero-variance push. Not launched yet.

**Next, in order**
1. Add the preflight variants and torch install-on-start to `run_sweep.py`; launch on the 5090; confirm it starts.
2. Read the results with `tools/gate1.py`; repeat until Gate 1 passes.
3. Phase 0 step 1 (arm F0, 10 minutes) and a timing job on one Spark (one run alone, then seven together) to set the rollout budget.
4. Phase 2 overnight on otachi and knifehead: A ×2, B ×6, C ×4, D ×1 (13 runs, about 9 hours). Check the start, then leave it.
5. Download, extend `tools/extract.py` and the page as listed in the brief, republish, clean up Grotto.
6. Phase 3 scratchpad pilot, only if phase 2 meets its success criteria.

## Owner decisions, 2026-12-07 (03:25Z message)
- Padded answers are rejected in every arm, control included (`canonical_answers`). Entropy numbers before this are contaminated, finding 14 of the brief included.
- Change 1 uses the saturation-aware push, applied to the whole answer (`zv_sat='answer'`), even if a larger weight on the old form also passes.
- Gate 1 gains a retention check: problems once solved must stay solved.
- Arm A is therefore not a strict rerun of run 1 (5e-4, no scratchpad, strict answers).

## Paths
- Scratchpad: `C:\Users\donut\AppData\Local\Temp\claude\s\928851040440\scratchpad` (`bench/.venv` torch venv, `ft/` transfer helpers, `main_x/` unpacked run-1 results, `pfB_work/` local preflight, `secs.py` render check). It can be cleared by a reboot.
