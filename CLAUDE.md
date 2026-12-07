# reasoning_attempt: arithmetic from scratch with outcome reward only

Small decoder-only transformers are trained on integer arithmetic from random weights with reinforcement learning only: binary exact-match reward, no pretrained base, no supervised fine-tuning, no example traces. The question is under what conditions a model learns arithmetic, and later a useful scratchpad, from outcome reward alone.

Read `STATUS.md` first for the current state, then the latest entries of `LOG.md`.

## Where the project is
- **Run 1 (done):** job a230c6d5, 2026-12-06, six runs for 9 hours on one DGX Spark ("v5"). Results page: https://claude.ai/artifact/EMsd7MEahzWG5jpQ9F7fmt (slug `6c30e010-7928-4312-8fd3-9ae44bc88193`, private). Data in `results/main/`.
- **Run 2 (in progress):** the plan is `Arithmetic from scratch next-run handoff brief.md` (owner, 2026-12-06). It fixes the learning signal first, then runs four arms overnight behind gates. Work is on branch `next-run-signal-fix`.

## Rules that define the experiment (owner approval needed to relax)
- Reward is 1 for an exactly correct final answer, 0 otherwise. No partial credit, length penalty or format reward.
- From run 2 on, an answer counts only if it is the canonical digits: no padding zeros (`3`,`0` reads as 03) and no negative zero (`canonical_answers`, owner decision 2026-12-07, every arm). Run 1 accepted padded answers and cannot be re-scored.
- No pretrained weights and no externally supplied examples in any RL arm. The supervised control is a diagnostic and never initialises an RL run.
- Diagnostics may measure partial progress but never feed the loss.
- Every change sits behind its own config flag, default off. The v5 configuration stays reproducible.
- Decoding is constrained only to the episode format.
- Every run records its seed, git commit and full config.
- Change 1 uses the saturation-aware push per token (`zv_sat='token'`: minimise −b·log(1 − p) for each answer token of a group that got everything wrong). It is a direct loss on answers the batch proved wrong, not a policy-gradient estimate; the owner accepted it on 2026-12-07. The whole-answer form (`'answer'`) was tried and failed: long diffuse answers have near-zero probability, so the push vanishes.
- Arms B, C and D also reinforce solved answers (`zv_mode='both'`: all-right groups get +(1 − b)) with a 25% rehearsal share, chosen by the owner on 2026-12-07 after preflight 4 ("both25").
- New arms use the add-first level order (bridge and two-digit + − before multiplication) and the stall-open rule: no coverage gain in 5M rollouts opens the next level alongside the stalled one (owner, 2026-12-07).
- Owner decisions for run 2: no success replay; one learning rate (5e-4) for every size and arm; xs dropped; the scratchpad pilot starts automatically once phase 2 meets its success criteria; worked demonstrations are for a later, separate arm.

## REQUIRED: results page
Each run ends with the interactive results page updated and republished (`site/`, published with `publish_files`). The owner wants detail: "no data is useless data". Every chart, table and transcript is valuable; checkpoints are the exception.
- The page already covers: accuracy per level and against model size, the generalization grid, curriculum progress, reward / entropy / loss curves, scratch length, emergence probes, think vs no-think, thinking budgets, a transcript browser (human and raw forms), transcript changes over training, error analysis and the Grotto job charts.
- For run 2 the brief's "Results page updates" section lists what to add: signal metrics on the cards, 10×10 fact tables, accuracy by answer length, multi-digit levels by operand pattern, the rollout split over time, rollouts and tokens as x axes, and an unlock table with the real pass rate before each unlock. Keep existing data keys so the run 1 page still renders.
- `tools/extract.py RESULTS_DIR site/data --grotto HIST.json --label NAME` builds the data files. Read the claude-artifacts `guide` and the dataviz skill before changing charts. Render-check with scratchpad `secs.py` (headless Edge) before publishing.

## REQUIRED: keep a running lab log (`LOG.md`)
Log as you go, not at the end, so nothing is lost to compaction or interruptions. Append an entry whenever any of these happens:
- a change to code, config or plan (what changed and why)
- a job is launched, stopped or relaunched (job id, bundle and input file ids, args)
- a measurement or result comes in (numbers, plus the file or job it came from)
- a decision is made, including a decision not to intervene (reasoning and the evidence)
- a gotcha or tool quirk turns up (the exact error text and the fix)
- you learn something non-obvious, or an earlier claim turns out wrong (mark the old entry **Superseded**)

Entry format: a `### YYYY-MM-DD HH:MMZ: title` heading (UTC, from `date -u`), then short bullets with reference data: ids, paths, numbers. `STATUS.md` is the short current-state handoff; `LOG.md` is the complete record. Write the entry right after the event.

## REQUIRED: how to work
- **Parallel, not blocking.** Run any command whose result the next step does not need in the background and keep working. Batch independent tool calls in one message.
- **Do not babysit runs.** After a launch, check that the job started cleanly and is not crashing, record its id, then leave it. Analyse the logs afterwards (`tools/runstats.py`, `tools/gate1.py`). The job must log everything needed for that.
- **Git history.** Commit in logical steps with clear messages, on a branch off `main`. Push only when asked.
- **Check claims against data.** Before building on a finding, verify it from the logs or weights and record the check.
- **Storage.** Grotto quota is limited: delete `.pt` outputs after downloading and verifying them.
- **Privacy.** Never put the owner's email or personal details in requests to outside services.

## Repo map
- `src/arith.py`: tokenizer, problem generator, `LEVELS_V5` and `LEVELS_BRIDGE`, level enumeration, problem strata, eval grid.
- `src/model.py`: the transformer, the constrained sampler (`generate`) and `seq_logprobs`.
- `src/grpo.py`: one run. All run-2 changes are flags; with no `--arm` it is the v5 run.
- `src/frontier.py`: per-problem success tracker, frontier sampler, coverage-based unlocking.
- `src/configs.py`: sizes (`RUNS`), flags (`COMMON`), arms (`ARMS`), `run_cfg`, `run_tag`.
- `src/run_sweep.py`: job entry point. Spawns runs (`--runs ARM:SIZE:SEED,...` or plain sizes), merges metrics for the Grotto page, packs `results.tar.gz`.
- `src/sup_control.py`: supervised control (phase 0).
- `src/fastgen.py`, `src/fasttrain.py`, `src/bench*.py`: decoder speed work, benchmarked but used in no run.
- `tools/`: `bundle.py` (job bundle), `extract.py` (site data), `gate1.py` (Gate 1), `runstats.py` (post-hoc summary), `level_eval.py`, `offset_eval.py`.
- `site/`: the results page (`index.html`, `story.js`, `data/`).
- `results/`: downloaded results (`main/` = run 1, `phase0/`, `phase1/`). Weights and archives are not in git.

## Commands
- Local run: `ARITH_WORK=<dir> GROTTO_OUTPUT_DIR=<dir> python src/run_sweep.py --preflight --preflight-minutes 14 --runs B:s:0 --rollout-budget 60000000`. The local torch venv is the scratchpad `bench/.venv` (it can vanish; recreate with `uv venv` plus torch cu128).
- Smoke test of one run: `ARITH_SMOKE=1 python src/grpo.py --run s --arm B --out <dir> --rl-end <epoch> --end <epoch>`.
- Checks: `python tools/gate1.py <dir>`, `python tools/runstats.py <dir> --from-minute 5`.
- Job bundle: `BUNDLE_PART=200000 python tools/bundle.py` writes one part to `bundle/` and the commit to `src/buildinfo.py`.

## Grotto
All three machines are shared to this account for free. List them with `grotto_list_compute`.

| Machine | Device id | GPU | Job route | Limits |
|---|---|---|---|---|
| otachi | `520360c9-43b2-48db-b858-d4a74688fd66` | GB10, 124 GB | `projects_control hub_model_run` (profile `grotto-hub-vllm`, hash `19e614c4…a424`) | 86,400 s per job; about 256 MiB total output |
| knifehead | `03df9968-f599-4f15-b481-977c4eddd6a8` | GB10, 124 GB | same as otachi | same |
| RTX 5090 | `768a1ef1-8286-49fe-a5c3-1632ac572ef6` | 32 GB | `projects_run`, project `grotto-shared-cuda`, operation `run-gpu` (hash `9624a12c…f970`) | 7,200 s per job; 64 MiB output; no torch in the container |

- **Allocation:** `owner_acquire {deviceId, hours, requestKey}`. Return it with `rentals_return` once results are downloaded and cleanup is done.
- **Spark jobs** run in a sealed offline container (PyTorch 2.15 nv build, CUDA 13.4, Python 3.12, `python3`). They need the placeholder model `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, which is never used.
- **5090 jobs** have web access and Python 3.12 with pip but no torch or C compiler. Install torch into `/tmp/tp` at job start.
- **Args:** a short `python3 -c` one-liner that unpacks `bundle.part*` from `GROTTO_INPUT_DIR` and runs `run_sweep.py`, then its arguments. Long multi-line args and shell one-liners are rejected. Copy the one-liner from the a230c6d5 launch in `LOG.md`.
- **Supervision** must be configured for the exact profile hash before submitting (`projects_control supervision_configure`; progress = metrics, supervisor-only watchdog, 600 s stall).
- **Uploads:** `projects_control files_create {deviceId, name, size, purpose:'input', requestKey}` (no sha256 field), then scratchpad `ft/up.py`. Up to 7 input files per job.
- **Downloads:** `projects_control files_transfer {fileId}`, then scratchpad `ft/dl.py` with the saved capability JSON. Verify the SHA-256 against the artifact list. Delete with `files_delete {fileId, confirm:true}`.
- **Outputs** go to `GROTTO_OUTPUT_DIR`. Per-run files live in a work dir; `run_sweep.py` packs `results.tar.gz` every 30 minutes and exports bf16 final weights under a size budget.
- **Job page charts** read up to 16 `scalars` from `GROTTO_METRICS_FILE`. `projects_control_read metrics_history` returns the full history (large; it is saved to a file).
- Windows: write files as bytes so line endings stay LF.
