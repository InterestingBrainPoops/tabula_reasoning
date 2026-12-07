# Arithmetic from scratch: next-run handoff brief

Dec 6, 2026 · @Het

## Purpose

The next training run must fix the learning signal before anything else: in run a230c6d5, about 1% of rollouts carried a gradient. This brief tells a coding agent what to verify, what to change, what to log, and how to gate the run.

- **Project.** Train small decoder-only transformers on integer arithmetic from random weights, using reinforcement learning only and a binary exact-match reward.
- **Question.** Under what conditions does a model learn arithmetic, and later a useful scratchpad, from outcome reward alone?
- **Evidence base.** The results page [Arithmetic from scratch](https://claude.ai/artifact/EMsd7MEahzWG5jpQ9F7fmt), the training code in [tabula\_reasoning](https://github.com/InterestingBrainPoops/tabula_reasoning) at commit c277d1a, and the per-step logs in `results.tar.gz` from run a230c6d5.
- **In scope.** The RL loop, prompt sampling, curriculum, logging, evaluation and the run plan.
- **Out of scope.** Model architecture, tokenisation and the reward definition.
- **Job mechanics.** Bundling, launching and downloading on Grotto are described in the repo's `CLAUDE.md` and `STATUS.md`.

Deliverables:

1. The code changes in "Changes, in priority order", each behind a config flag.
2. The metrics and evaluations in "Metrics to add".
3. A preflight script that enforces Gate 1.
4. The overnight run launched as in "Run plan", then the results page updated.

## What run a230c6d5 showed

The run was starved of learning signal, and its curriculum wall at level 7 was an exploration problem, not a carry problem.

**Setup.** Six runs shared one DGX Spark for 9.07 hours of RL: xs (0.6M parameters), s (1.8M), m (3.9M), l (10.6M), nt (10.6M, no scratchpad) and lk (10.6M, at least 32 scratch tokens). Each step sampled 128 prompts with 16 rollouts each. The advantage was reward minus the group mean, and groups with identical rewards were dropped. Levels unlocked at a 0.75 moving-average pass rate, or by force after 3M rollouts at 0.55 or above.

| # | Finding | Evidence |
| --- | --- | --- |
| 1 | Almost no groups carried signal | Median `frac_keep`: xs 0.27%, s 0.81%, m 0.71%, nt 0.39%. In the second half, 0.3 to 0.9 informative groups per step out of 128. |
| 2 | Rollouts went to solved or hopeless prompts | Sampled training rollouts: 50–64% in all-right groups, 35–50% in all-wrong groups, 0.2–1.6% in mixed groups (xs, s, m, nt). |
| 3 | The mixed groups were mostly polish | Of 56 sampled rollouts from mixed groups, 38 came from groups with 12–15 hits and 5 from groups with 1–4 hits. |
| 4 | Signal was under 1% of the possible maximum | Mean within-group reward variance: 0.0003 (xs), 0.0024 (s), 0.0011 (m), 0.0009 (nt). The maximum is 0.25. |
| 5 | The entropy floor mostly idled | Batch-mean answer entropy sat above target in 61–92% of logged bins, so the coefficient stayed at its 0.001 floor in 36–88% of bins. |
| 6 | Confident errors were never corrected | nt answered 6 to "copy 3" from step 10,660 through the late greedy snapshots, with group mean 0 each time. It had passed level 0 at step 8 on a 0.815 average. |
| 7 | Accuracy tracks answer length | Late greedy snapshots, levels 0–7, runs xs, s, m: one-token answers 98–100%, two-token answers 18–69%, three-token answers 0 of 26. |
| 8 | Level 7 scores are the one-digit share | About 30% of level-7 problems have two one-digit operands; s and m solve all of those. With any two-digit operand, 0–5% were right (38–44 problems per run). 55–86% of those answers had too few digits, e.g. 70+0 → 7 and 19−0 → 9. |
| 9 | Multiplication was still improving | Sampled pass rate at level 5 rose from 0.55 to 0.74 (s) and 0.62 to 0.76 (m) between hour 2.3 and hour 9. One-digit products were 100% right, two-digit products 54–59%. Most wrong answers were other multiples of an operand, e.g. 7×7 → 42. |
| 10 | Scratchpads cost time and added nothing | Accuracy was the same at scratch budgets 0, 256 and 512. l made 4,278 updates and lk 1,441, against 34,296 for nt. A step took about 13 s (l) and 28 s (lk), against 1 s (nt). |
| 11 | The emergence probe could not fire | It looks for intermediate results, and one-operation problems have none. No run trained past one-operation levels. |
| 12 | Comparisons across sizes are confounded | Learning rate fell with size (1e-3, 7e-4, 5e-4, 4e-4), there was one seed per run, and all runs shared a GPU. |

**Reading.** Answers are written least-significant digit first, so each answer digit depends only on digits already emitted. Two-digit sums therefore do not need a deeper forward pass. The models failed because a multi-token answer is almost never hit by chance, and an all-wrong group teaches nothing under the current advantage.

### Found in the code and the per-step logs

Three mechanisms in `src/grpo.py` made the starvation worse: steps with no signal still updated the model, unlocks fired on noise, and sampling was weighted per level only.

| # | Finding | Evidence |
| --- | --- | --- |
| 13 | Many optimizer steps had no signal at all | Share of steps with zero mixed groups: xs 70%, nt 61%, m 43%, s 39%, l 35%, lk 15%. `opt.step()` still ran on the entropy term alone. Median gradient norm on those steps was 0.001 to 0.005, against 0.75 to 1.28 with signal (0.08 for lk). |
| 14 | Signal-free steps raised answer entropy against the controller | Across consecutive signal-free steps, answer entropy rose 0.0004 nats per step in xs (z = 2.8) and 0.0002 in nt (z = 2.1). Over signal-free stretches of 16 or more steps it rose 0.025 in xs (256 stretches, z = 6.5) and 0.020 in nt (150 stretches, z = 4.0). The coefficient sat at its floor in 87–89% of those steps. s and m show no clear effect. The likely cause is Adam rescaling a tiny entropy-only gradient to a full-size step. |
| 15 | Unlocks fired on sampling noise | The level average moves by up to half per step, so it is roughly a two-step mean. nt unlocked level 5 "naturally" at an average of 0.772, while its level-4 pass rate was 0.52 over the 200 steps before and 0.54 over the 500 after. The two steps before the unlock drew 0.77 and 0.88. xs unlocked level 7 at 0.764 on a real 0.56. Forced unlocks at 0.55–0.58 had real pass rates of 0.35 to 0.56. |
| 16 | Sampling is variance-weighted, but only per level | `Curriculum.weights()` gives a level 0.2 + 4p(1 − p), or 0.05 above 0.97, and at least 1.0 for the top level. A level at 0.74 still spends about three quarters of its rollouts on solved problems. |
| 17 | Digit offsets vary inside a group | `dig_off` (0–23) and `pos_off` are drawn per rollout, not per prompt. Digit-position embeddings start at zero and are indexed by position plus offset. Evaluation always uses offset 0. The rotary offset has no mathematical effect. What the digit offset costs when learning two-digit numbers is unknown. |
| 18 | Schedules follow the clock | Learning-rate decay, scratch-entropy decay and the entropy target use elapsed time, so runs at different speeds get different schedules per rollout. |
| 19 | Seeds are not plumbed | `grpo.py` accepts `--seed`, but `run_sweep.py` never passes it, and output files are named by run only. |

## Constraints

The reward stays binary and exact-match. These rules define the experiment and need the owner's approval to relax.

- Reward is 1 for an exactly correct final answer and 0 otherwise. No partial credit, length penalty or format reward.
- No pretrained weights and no externally supplied examples in any RL arm.
- Diagnostics may measure partial progress, such as first-digit accuracy, but must never feed the loss.
- Every change below sits behind its own config flag, default off, so arms can ablate it.
- The v5 configuration stays reproducible as the control arm.
- Decoding stays constrained only to the episode format.
- Every run records its seed, git commit and full config.

## Code review

The assumptions made from the logs hold in commit c277d1a, with one difference between training and evaluation and one item still unmeasured.

| Assumption | Status | Where |
| --- | --- | --- |
| `frac_keep` is the share of rollouts in mixed groups, which equals the share of groups | Holds | `grpo.py`: `n_keep / B` |
| Advantage is reward minus group mean with no scaling; zero-variance groups carry no policy gradient; 512 of them per step carry the entropy term only | Holds | `grpo.py`: `adv`, `keep_g`, `n_extra` |
| The policy loss is one mean over all policy-gradient tokens, scratch and answer together | Holds | `grpo.py`: `pg.sum() / ntok` |
| The entropy controller follows mean answer entropy over the trained rollouts | Holds | `grpo.py`: `c_ans` update |
| The level average uses sampled rewards | Holds, with a step size of up to 0.5 (finding 15) | `grpo.py`: `Curriculum.update` |
| `digits: 2` means up to two digits | Holds; each operand's digit count is uniform from 1 to `digits` | `arith.py`: `rand_num` |
| Nothing but the policy decides answer length | Holds; the format mask allows `<eos>` after any answer digit | `model.py`: `_ALLOWED` |
| Evaluation matches training offsets | Differs; evaluation fixes both offsets at 0, training draws them per rollout | `grpo.py`: `run_eval` |
| Step time for one run alone on each machine | Not measured for `grpo.py`; `LOG.md` has RTX 5090 benchmarks of the fast decoder only | `LOG.md`, 09:04Z to 09:32Z |

The log-probabilities used in training apply the same format mask as generation, so the constrained decoding does not bias the gradient. The model has no dropout, so the switch between `eval()` and `train()` changes nothing.

`src/fastgen.py` and `src/fasttrain.py` are benchmarked but not wired into `grpo.py`.

## Changes, in priority order

Change 0 is a set of fixes that every new arm needs. Changes 1–5 together form the "signal fix" arm, and change 6 applies to scratchpad runs only. All values are starting points to tune in preflight.

### 0. Fixes for every new arm

These remove known faults before any arm is compared.

- **Skip signal-free updates.** When a minibatch has no policy-gradient tokens, do not call `opt.step()`. Today the entropy term alone drives that update (findings 13 and 14). Log how many batches are skipped.
- **Key schedules to rollouts.** Learning-rate warmup and decay, scratch-entropy decay and the entropy target should depend on rollouts seen, not elapsed time. Set the horizon from the shared rollout budget.
- **Plumb seeds and arms.** Pass `--seed` from `run_sweep.py`, give each arm its own entry in `configs.py`, and put arm and seed in every output filename.
- **Vectorise prompt building in `model.generate`.** `LOG.md` records the vectorised build as bit-identical, and the per-row Python loop as 74 ms of a 137 ms decode for xs.
- **Decide on the fast decoder once.** Use `FastDecoder` in every arm or in none.

### 1. Use zero-variance groups (`zv_mode`)

An all-wrong group gives no gradient today, so a confidently wrong answer is never corrected.

- Options: off, neg\_only, both. Start with neg\_only.
- All-wrong group: every sample gets advantage `-b`. Here `b` is the running pass rate of the problem's level, clipped to 0.1–0.5.
- All-right group (mode both only): every sample gets `+(1 - b)`.
- Mixed groups keep reward minus group mean.
- Give this term its own token normaliser and weight: loss = mixed-group term + `zv_weight` × zero-variance term, with `zv_weight = 0.25`. Under one shared mean it would outweigh the mixed groups by about 40 to 1.
- In `grpo.py` this means extending `pmask_all` beyond `keep` and splitting `ntok`.
- The PPO clip bounds the push: one update can lower a sampled answer's probability by about 20% at most.
- In expectation this term is zero. Its practical effect is to move probability off the sampled wrong answers. Log its share of the gradient norm, and lower `zv_weight` if it exceeds half.
- Published precedent: RL-ZVP (reference 1).
- Acceptance: no tracked problem stays all-wrong with the same most-common answer for more than 50 consecutive visits.

### 2. Sample problems at the frontier (`sampler: variance`)

About 60% of rollouts went to problems the model had already mastered.

- Keep a success estimate p̂ per problem for levels with up to 5,000 distinct problems. Update it from each group as hits / 16 with a moving average (`alpha = 0.3`).
- For larger levels, keep p̂ per bucket: level, answer length, carry or borrow, sign of result, operand digit pattern.
- Sampling weight: `p̂ * (1 - p̂) + eps`, with `eps = 0.02`.
- Split each step: 75% frontier (by weight), 10% rehearsal (uniform over items with p̂ above 0.9), 15% probe (uniform over items with p̂ below 0.05, including newly eligible levels).
- New items start at p̂ = 0.5 so they are sampled early.
- This replaces the level-only weights in `Curriculum.weights()` (finding 16).
- Acceptance: the all-right share of rollouts falls below 25%.

### 3. Bridge the answer-length gap (curriculum)

No run solved problems with a real two-digit operand. Insert these levels between the current level 6 (`a+-*b 1d`) and level 7 (`a+-b 2d small`).

| New level | Problems | Example |
| --- | --- | --- |
| B1 copy two-digit | A single number from 10 to 99 | 47 → 47 |
| B2 two-digit identity | x+0, 0+x and x−0, x from 10 to 99 | 70+0 → 70 |
| B3 tens plus units | 10k+d and d+10k, k and d from 1 to 9 | 20+3 → 23 |
| B4 two-digit ± one-digit, no carry or borrow | Result from 0 to 99 | 42+5, 47−5 |
| B5 two-digit ± one-digit, with carry or borrow | Result from 0 to 99 | 47+5, 42−5 |
| B6 two-digit ± two-digit, no carry or borrow | Result from 0 to 99 | 42+35, 47−25 |

- At any level with two or more digits, require at least one operand with the full digit count. `rand_num` draws each operand's digit count uniformly from 1 to `digits`, so about 30% of level 7 is one-digit problems and its pass rate is inflated. The existing `exact` flag forces every operand, so this needs a new spec option.
- B2 to B6 need constrained generators for carry, borrow and result range. Enumerate the small levels outright.
- Entry test: measure the sampled pass rate over the first 2,000 rollouts on a new level. The target is 5% or more, where 56% of groups of 16 are mixed. Below 2%, log a warning and add a finer step.
- Apply the same pattern later for three-digit numbers and negative two-digit results.

### 4. Unlock on coverage (`unlock: coverage`)

Unlocks fired on noise (finding 15). The level average is roughly a two-step mean, so both the 0.75 rule and the 0.55 failsafe triggered on lucky draws.

- Never unlock from the fast level average. Use the per-problem and per-bucket p̂ from change 2.
- Tracked-per-problem levels: mastered when at least 95% of distinct problems have p̂ of 0.9 or more, confirmed by an exhaustive greedy pass.
- Bucketed levels: mastered when every bucket is at 0.8 or more and the level mean is at 0.9 or more, over at least 20,000 rollouts.
- The next level becomes eligible, and enters the probe share, when the current level reaches 80% coverage.
- Remove the forced unlock (`stall_rollouts`, `stall_thresh`). Replace it with a stall alarm: no coverage gain in 2M rollouts logs a warning and does not advance.

### 5. Entropy floor per level (`ans_ent_scope: level`)

The batch-mean floor is satisfied by diffuse wrong answers while individual prompts stay stuck.

- Compute answer-token entropy per level. Apply the bonus only to rollouts from levels whose own entropy is below target and whose pass rate is below 0.9.
- Never apply the bonus to items with p̂ above 0.9. It creates mixed groups that only undo the added noise.
- If change 1 keeps stuck problems at zero in preflight, also test with the floor off.

### 6. Separate loss normalisers for scratch and answer (`loss_norm: segment`)

With one token mean, up to 256 scratch tokens dilute one to three answer tokens.

- Policy loss = mean over answer tokens + `scratch_weight` × mean over scratch tokens, with `scratch_weight = 1.0`.
- This has no effect on runs without a scratchpad.

### 7. Success replay: not in this run

The owner has ruled out success replay for now, so do not build it. It stays a candidate for a later, separate arm (reference 4).

### Not levers

- **Group size.** At a fixed rollout budget, larger groups do not add signal. Keep `group = 16`.
- **Filtering to mixed groups.** Generating extra prompts and training only on mixed groups (DAPO's dynamic sampling, reference 2) is worth adding once the raw mixed share passes 20%. At 1% it would need 100 times the generation.

## Metrics to add

The primary health metric is mean within-group reward variance, not `frac_keep`. It measures how much of the batch sits at the learning frontier.

For a problem with per-sample success rate p and group size G, a group is mixed with probability:

```latex
P(\text{mixed}) = 1 - p^{G} - (1-p)^{G}
```

The signal per rollout scales with the reward variance, which peaks at 0.25 when p = 0.5:

```latex
\operatorname{Var}(r) = p\,(1-p) \le 0.25
```

With G = 16, 56% of groups are mixed at p = 0.05, 81% at p = 0.10 and 97% at p = 0.20. A mixed share near 100% is not the goal: noise alone can produce it, and rehearsal and probing are never mixed.

### Training metrics

Log each of these per step, overall and per level. Targets apply while any eligible level is unmastered.

| Metric | Definition | Target | Alarm |
| --- | --- | --- | --- |
| Within-group variance | Mean over groups of p̂(1 − p̂), with p̂ = hits / 16 | 0.05 to 0.10 | Below 0.0125 for 10 minutes |
| Mixed share | Groups with 1 to 15 hits | 30% to 60% | Below 10% |
| All-right share | Groups with 16 hits | Below 25% | Above 50% |
| All-wrong share | Groups with 0 hits | Below 35% | Above 60% |
| Discovery groups | Groups with 1 to 4 hits | Reported | None |
| Polish groups | Groups with 12 to 15 hits | A minority of mixed groups | A majority for 30 minutes |
| Stuck problems | Tracked problems all-wrong with the same top answer for over 50 consecutive visits | 0 | 1 or more |
| Level coverage | Share of a level's distinct problems with p̂ of 0.9 or more | Reported | No gain in 2M rollouts |
| Level entry pass rate | Sampled pass rate over the first 2,000 rollouts on a level | 5% or more | Below 2% |
| Zero-variance gradient share | Share of gradient norm from change 1 | Below 50% | Above 50% |
| Signal-free batches | Share of rollout batches with no policy-gradient tokens, whose update is skipped | Below 5% | Above 25% |

Also log cumulative rollouts and tokens generated, so curves can be plotted against either.

For reference, run a230c6d5 had within-group variance of 0.0003 to 0.0024 and a mixed share of 0.2% to 1.6%.

### Evaluation additions

- **Exhaustive greedy evaluation** on every tracked-per-problem level, storing correctness per problem. This gives full 10×10 fact tables per operator.
- **Stratified evaluation** on multi-digit levels: by operand digit pattern, carry or borrow, sign of result and answer length.
- **Accuracy by answer length**, counted in tokens including the sign.
- **Diagnostics only:** units-digit accuracy and the share of answers with the correct number of digits.
- Keep the existing 512-problem level evaluation for comparison with a230c6d5.

## Run plan

Run in three phases, and do not start a phase until the previous gate passes. No arm in phases 0–2 uses a scratchpad.

**Hardware.** Two DGX Sparks (GB10, 128 GB each) and one RTX 5090. In a230c6d5, six runs shared one Spark at 1.9 to 15.9 GiB peak memory per process, and xs took about 0.6 s per step. `LOG.md` records xs alone on the 5090 at 0.14 to 0.19 s per step with the current decoder and about 0.03 s with the fast path. Phase 0 timing decides where each arm runs, and each arm stays on one machine.

### Phase 0: checks (RTX 5090, about 1 hour)

1. Apply change 0. Confirm on a 10-minute run of the v5 config that answer entropy no longer rises during signal-free stretches.
2. Time one run alone on each machine: steps per minute, GPU utilisation, and the split between generation and update. Set the number of runs per device from this.
3. Run a supervised control twice, with `dig_off_max` at 24 and at 1. Use the s architecture and train with cross-entropy on prompt → answer for levels 0–8 plus B1–B6, for 10 minutes each.
4. Evaluate the a230c6d5 final weights for s and m on levels 0–6 at every digit offset from 0 to 23.

**Gate 0.** The supervised control reaches 99% greedy accuracy on every level it trained on. If it fails on two-digit levels, stop: the wall is representation, not RL, so check digit-position offsets and `<eos>` handling. If the control with 24 offsets needs more than three times the updates of the control with 1, or accuracy in step 4 varies by offset, set `dig_off_max = 1` in every arm and record that length-generalisation tests are deferred. Never initialise an RL run from a control model.

### Phase 1: preflight (RTX 5090, 30 minutes per attempt)

Run s with changes 0–5 on. Measure from minute 5 onward.

**Gate 1.** All of these hold:

- Within-group variance is 0.05 or more.
- Mixed share is 20% or more.
- Levels 0–2 reach 100% coverage.
- There are no stuck problems.
- The entry pass rate on B1 is 5% or more.

If the gate fails, tune `zv_weight`, `eps`, the sampling split or the entropy scope and retry. Do not launch the overnight run on a failed gate.

### Phase 2: overnight run (about 9 hours)

| Arm | Config | Sizes | Seeds | Runs |
| --- | --- | --- | --- | --- |
| A, control | v5 algorithm and curriculum as run | s, m | 1 | 2 |
| B, signal fix | Changes 0–5 | s, m | 3 | 6 |
| C, no bridging levels | Changes 0–2, 4 and 5, with the v5 level list | s, m | 2 | 4 |
| D, size reference | Changes 0–5 | nt (10.6M, no scratchpad) | 1 | 1 |

- Arm C separates two explanations for the level-7 wall. If it clears level 7 without the bridging levels, the wall was signal, not curriculum.
- Every arm uses one learning rate, 5e-4, with the v5 warmup and decay shape. This run has no rate sweep.
- xs is not run.
- Arm A keeps v5 behaviour, including clock-based schedules and signal-free updates. Only the plumbing parts of change 0 apply to it.
- Stop each run on a shared rollout budget as well as the wall-clock deadline, and report both.
- Checkpoint every 30 minutes, as in v5.

**Success criteria** (arm B against arm A):

- Levels 0–6, all one-digit, reach 99% on the exhaustive greedy evaluation in every seed.
- Two-digit addition and subtraction with real two-digit operands reaches 90% greedy accuracy in at least two of three seeds.
- Rollouts needed to master each level are reported with the spread across seeds.

Report the signal metrics alongside either outcome, so a failure can be traced to a cause.

## Scratchpad pilot (phase 3)

The pilot starts automatically once phase 2 meets its success criteria. It re-tests the scratchpad from a model that already knows the facts, on problems one pass cannot solve.

- **Starting point.** A phase 2 arm B checkpoint, not random weights. The comparison is the same checkpoint continued without a scratchpad.
- **Where to train.** First find the no-scratchpad ceiling: the first level where arm B plateaus below 50%. Likely candidates are three or more terms and two-digit × one-digit. The pilot trains at and above that level.
- **Budget.** 32 scratch tokens, growing with level. In a230c6d5 the 256-token budget cut updates by 8 to 25 times.
- **Loss.** Use `loss_norm: segment` (change 6).
- **No minimum scratch length.** The lk run filled its budget with one repeated digit.

Measures:

- Accuracy at scratch budget 0, the training budget and twice the training budget.
- Intervention tests: swap scratchpads between problems, shuffle scratch tokens, and truncate at half. A scratchpad the model relies on loses accuracy under all three.
- Decodability: a linear probe from scratch-token states to operands and intermediate results.
- The existing verbatim-intermediate probe, on multi-step problems only.

A null result remains likely. Published cases where step-by-step output emerges under outcome reward rely on a pretrained prior, intermediate supervision, or a task mix rich in easy instances (references 7–10). Report the conditions tried, not just pass or fail.

A later arm may add a small share of worked scratchpad demonstrations before RL, to measure how much supervision is needed. The owner accepts this in principle, but it is not scheduled, so do not build it yet.

## Results page updates

The page's narrative should match the evidence: the wall was signal starvation and exploration, not carries.

- **`story.js`.** Rewrite the headline, lede and "What this suggests". Remove the claim that two-digit carries "must happen inside one forward pass". State that level-7 accuracy is roughly the one-digit share of that level.
- **Algorithm description.** GRPO with a DAPO-style token-level loss and decoupled clip bounds, and an advantage without standard-deviation scaling as in Dr. GRPO (references 2 and 3).
- **Unlock labels.** Stop presenting "natural" and "forced" unlocks as different in kind, since both fired on a two-step average (finding 15). Show each level's pass rate over the 200 steps before its unlock.
- **Hero cards.** Add within-group variance, mixed share and the share of signal-free steps per run.
- **New figures.** 10×10 fact tables per operator and run; accuracy by answer length; multi-digit levels split by operand pattern; the rollout split (all-right, mixed, all-wrong) over time.
- **X axis.** Add rollouts and tokens generated as options beside hours and steps.
- **Emergence probe.** Note that it is undefined on one-operation problems.
- **Caveats.** Add that learning rate differed by model size in a230c6d5.
- **`LOG.md`.** Mark the 11:54Z "one forward pass" hypothesis as superseded by findings 7, 8 and 15.
- **Data files.** Extend `summary.json` and `curves.json` with the new metrics, and keep existing keys so the a230c6d5 page still renders.

## Decisions

The owner settled these five points on 2026-12-06.

- **Success replay.** Not in this run. Do not build it.
- **Learning rate.** One rate for every size and arm. No sweep in this run.
- **xs.** Dropped from this run.
- **Scratchpad pilot.** Starts automatically once phase 2 meets its success criteria.
- **Worked demonstrations.** Acceptable in a later, separately labelled arm. Not scheduled.

## References

Background reading for the changes above. The one-line notes come from abstracts and search results, not full reads of each paper.

1. [No Prompt Left Behind (RL-ZVP)](https://arxiv.org/abs/2509.21880v2), Le et al., 2025. Learning signal from prompts whose rollouts all get the same reward.
2. [DAPO](https://arxiv.org/html/2503.14476v1), Yu et al., 2025. Decoupled clip bounds, dynamic sampling and token-level loss.
3. [Understanding R1-Zero-Like Training (Dr. GRPO)](https://arxiv.org/abs/2503.20783), Liu et al., 2025. Length and standard-deviation normalisation biases in GRPO.
4. [Memory Augmented Policy Optimization (MAPO)](https://arxiv.org/abs/1807.02322v5), Liang et al., 2018. A buffer of high-reward trajectories for sparse-reward policy gradient.
5. [Teacher-Student Curriculum Learning](https://arxiv.org/abs/1707.00183v2), Matiisen et al., 2017. Task sampling by learning-curve slope, tested on decimal addition.
6. [Teaching Arithmetic to Small Transformers](https://arxiv.org/abs/2307.03381v1), Lee et al., 2023. Reversed output and scratchpad formats under supervised training.
7. [Let's Think Dot by Dot](https://arxiv.org/abs/2404.15758v1), Pfau et al., 2024. Filler tokens and the supervision needed to use them.
8. [Transformers Provably Solve Parity Efficiently with Chain of Thought](https://arxiv.org/abs/2410.08633v3), Kim and Suzuki, 2024. Parity with and without intermediate supervision.
9. [Outcome-Based RL Provably Leads Transformers to Reason, but Only With the Right Data](https://arxiv.org/abs/2601.15158v3), Ran-Milo et al., 2026. Conditions under which outcome reward produces step-by-step output.
10. [How Reinforcement Learning After Next-Token Prediction Facilitates Learning](https://arxiv.org/abs/2510.11495v1), Tsilivis et al., 2025. A small share of worked demonstrations followed by RL, on parity.
11. [On the Emergence of Implicit Curriculum in RLVR Learning Dynamics](https://www.arxiv.org/pdf/2602.14872), 2026. Difficulty gaps and plateaus under outcome reward.
12. [Learning Simple Algorithms from Examples](https://arxiv.org/abs/1511.07275v1), Zaremba et al., 2016. Sparse-reward RL on copying, addition and multiplication.
