# reasoning_attempt: tabula-rasa RLVR arithmetic sweep

## REQUIRED FINAL DELIVERABLE (do not forget after compaction)
When the training run finishes, build an **interactive website to explore the results and what was learned**, and publish it as an artifact. The user asked for:
- **Detail.** Log everything; "no data is useless data". Every chart, table and transcript we have is valuable. Checkpoints are the only exception: no need to ship every one.
- **Explore the results:**
  - accuracy against model size (smallest model that works)
  - the generalization grid (ops / digits / depth / op kind, in vs. out of distribution)
  - curriculum progress over time, per run
  - reward, entropy and loss curves
  - scratch ("thinking") length over time and by difficulty
  - emergence probes (intermediate results found in the scratch vs. chance)
  - think vs. no-think control
  - eval with thinking budget 0 / train / 2× for the thinking models
- **Explore what was learned:**
  - a browsable sample of transcripts, filterable by run, level and correctness, showing human-readable scratch and the raw LSB form
  - how transcripts changed over training
  - error analysis (which digit positions or operators fail)
  - the Grotto job page charts, via `metrics_history`
- Plot locally from the downloaded artifacts with `uv run --with ...`. Read the claude-artifacts `guide` (pages, design and dataviz topics) before writing the page.

## REQUIRED: keep a running lab log (`LOG.md`)
Log as you go, not at the end, so nothing is lost to compaction or interruptions. Append an entry to `LOG.md` whenever any of these happens:
- a change to code, config or plan (what changed and why)
- a job is launched, stopped or relaunched (job id, bundle and input file ids, args)
- a measurement or result comes in (numbers, plus the file or job it came from)
- a decision is made, including a decision not to intervene (reasoning and the evidence)
- a gotcha or tool quirk turns up (the exact error text and the fix)
- you learn something non-obvious

Entry format: a `### YYYY-MM-DD HH:MMZ: title` heading (UTC, from `date -u`), then short bullets with reference data: ids, paths, numbers, and links to scripts or plots. Keep `STATUS.md` as the short current-state handoff; `LOG.md` is the complete chronological record. Write the entry right after the event, before moving on.

## REQUIRED: work in parallel, don't block on waits
- If the next step doesn't need a command's result, run the command in the background (`run_in_background`) and keep working. Examples: installs, benchmarks, local test runs, timers, long plots.
- Don't poll queued or running Grotto jobs in a loop. Check once, then do other work: logging, code, site, the next experiment. Come back when notified or at the next natural point.
- Send independent tool calls together in one message: reads, uploads, status checks, log appends.
- Block only on a result the very next step depends on.
- When a check-in timer fires, check the job **and start the next timer in the same turn**.

## Plan
The full approved plan is `C:\Users\donut\.claude\plans\heres-the-idea-use-groovy-eclipse-of-c3d4ad9a-032b-48e4-aaa2-be6167b2ebd4.md`.

In short:
- Start from random init and train with GRPO only: no pretrained base, no SFT, no example traces.
- Five runs train concurrently in one job: xs 0.6M, s 1.8M, m 3.9M, l 10.6M, and nt, a 10.6M control with no scratchpad.
- The adaptive curriculum lives in `src/arith.py` LEVELS. The eval grid is `eval_grid()`.
- Deadline: the job must end by **8:00 AM Pacific, 2026-12-06 (16:00Z)**. `run_sweep.py --deadline` plans every phase backwards from it.

## Grotto (DGX Spark "otachi")
- Device `520360c9-43b2-48db-b858-d4a74688fd66`. Owner allocation `605eb567-39cc-41d8-801e-59595b0426b9`, acquired 2026-12-05 for 13 h. Return it after cleanup once results are downloaded.
- Route: `projects_control hub_model_run` with `args` (sealed offline container: PyTorch 2.15 nv build, CUDA 13.4, Python 3.12, `python3`). Uses placeholder model `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, which is never used. Jobs can run up to 86400 s.
- Supervision is configured for profile `grotto-hub-vllm` hash `19e614c4…a424`: run/generate = metrics, download = process, supervisor-only, 600/900 s stall.
- Inputs: code is shipped as a base64 tar.gz split into parts of 8000 bytes or less (`tools/bundle.py`). Upload each part with `files_upload_text` (SHA-256 of the exact LF bytes). Up to 7 input files per job.
- Long multi-line `args` were rejected by the schema. Keep the unpack one-liner short.
- Outputs go to `GROTTO_OUTPUT_DIR`. `artifact_read` returns 64 KB chunks; large files need `files_transfer` plus the official `file_transfer.py` helper.
- The Grotto job page charts `scalars` (up to 16) from `GROTTO_METRICS_FILE`.
- Windows: write files as bytes so line endings stay LF (SHA-256 checks).

## Status / job log
See `STATUS.md`.
