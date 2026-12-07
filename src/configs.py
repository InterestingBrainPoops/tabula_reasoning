RUNS = {
    'xs': dict(d=128, L=3, H=4, budget=256, lr=1.0e-3),
    's':  dict(d=192, L=4, H=6, budget=256, lr=7.0e-4),
    'm':  dict(d=256, L=5, H=8, budget=256, lr=5.0e-4),
    'l':  dict(d=384, L=6, H=6, budget=256, lr=4.0e-4),
    'nt': dict(d=384, L=6, H=6, budget=0,   lr=4.0e-4),  # no-think control
    'lk': dict(d=384, L=6, H=6, budget=256, lr=4.0e-4, min_scratch=32),  # forced >=32 free scratch tokens
}

COMMON = dict(
    prompts_per_step=128,
    group=16,
    minibatches=2,
    clip_lo=0.2,
    clip_hi=0.28,
    ent_coef=0.003,          # decays linearly to 0 over ent_decay_frac of RL time
    ent_decay_frac=0.4,
    warmup_steps=30,
    lr_decay_start=0.8,      # fraction of RL time after which lr decays linearly to 10%
    wd=0.01,
    grad_clip=1.0,
    pos_off_max=128,         # random RoPE start offset during training
    dig_off_max=24,          # random Abacus digit-index offset during training
    temperature=1.0,
    max_ans=24,
    min_scratch=0,
    tok_per_micro=49152,     # micro-batch token budget for the training forward
    unlock_thresh=0.75,      # v5: 0.8 -> 0.75 (sampled accuracy is capped a little by the entropy floor)
    unlock_min=1500,         # rollouts seen at the top level before unlocking the next
    stall_rollouts=3_000_000,  # v5 failsafe: this many rollouts at the top level ...
    stall_thresh=0.55,         # ... with ema >= this unlocks the next level anyway (event marked forced)
    # v5 answer-token entropy floor (the preflight showed fast runs collapsing to deterministic
    # answers within ~200 steps, after which every group is all-right/all-wrong and GRPO has no signal)
    ans_ent_coef0=0.01,
    ans_ent_target0=0.25,    # nats per answer token at the start of RL ...
    ans_ent_target1=0.08,    # ... decaying linearly to this at the end
    ans_ent_lr=0.05,
    ans_ent_cmin=1e-3,
    ans_ent_cmax=0.5,
    sample_every=20,         # steps between logged random rollouts
    ckpt_every=1800,         # seconds
    snap_every=3600,         # seconds (bf16 weight snapshots kept for analysis)
    probe_every=900,         # seconds between fixed-probe-set greedy evals
    transcript_every=1200,   # seconds between per-level greedy transcripts
    eval_n=512,              # problems per eval-grid cell (final)
    eval_n_mid=128,
    # ---- next-run brief (2026-12-06): every change sits behind a flag, and the defaults below are v5 behaviour
    levels='v5',             # change 3: 'bridge' inserts B1-B6 before the 2-digit levels and requires a full-width operand
    skip_signal_free=False,  # change 0: no optimizer step for a minibatch without policy-gradient tokens
    sched='clock',           # change 0: 'rollouts' keys lr decay, scratch-entropy decay and entropy target to rollouts seen
    rollout_budget=0,        # shared rollout budget (0 = none); the horizon of sched='rollouts' and a stop condition
    vec_prompt=False,        # change 0: vectorised prompt build in generate (bit-identical tensors)
    zv_mode='off',           # change 1: 'neg_only' | 'both': zero-variance groups get advantage -b / +(1-b)
    zv_weight=0.25,
    zv_b=(0.1, 0.5),         # clip range of the baseline b (running sampled pass rate of the problem's level)
    zv_sat=False,            # all-wrong groups: minimise -b*log(1-p), whose push scales with p, not (1-p), so it does
                             # not vanish on confident wrong answers. 'answer': p is the probability of the whole
                             # sampled answer (only the whole answer is known to be wrong). 'token': per token.
    canonical_answers=False,  # owner decision 2026-12-07: an answer counts only if it is the canonical digits
                              # (no padding zeros, no negative zero). On in every arm; off reproduces run 1.
    sampler='level',         # change 2: 'variance' = per-problem / per-bucket frontier sampling
    unlock='ema',            # change 4: 'coverage' = unlock on per-problem coverage, no forced unlock
    ans_ent_scope='batch',   # change 5: 'level' = per-level entropy floor, never on mastered items | 'off'
    loss_norm='token',       # change 6: 'segment' = separate token means for answer and scratch
    scratch_weight=1.0,
    fr_alpha=0.3, fr_eps=0.02, fr_split=(0.75, 0.10, 0.15),
    fr_weight='variance',    # frontier weight: 'variance' = ph(1-ph)+eps | 'unsolved' = (1-ph)+eps, for runs where
                             # all-wrong groups also teach (owner, 2026-12-07)
    fr_track_max=5000,       # levels with at most this many distinct problems are tracked per problem
    fr_bucket_init=4000,     # generator draws used to find a bucketed level's strata
    fr_stuck_visits=50,      # all-wrong visits in a row with the same top answer before a problem counts as stuck
    fr_entry_n=2000,         # rollouts of the level-entry pass-rate test
    fr_probe_cov=0.8,        # coverage at which the next level enters the probe share
    fr_master_cov=0.95,      # coverage (and exhaustive greedy accuracy) for mastery of a tracked level
    fr_confirm_every=50,     # steps between exhaustive greedy confirmations of one level
    fr_bucket_min_rollouts=20_000,
    fr_stall_rollouts=2_000_000,  # no coverage gain for this long logs a stall alarm (never advances)
    fr_stall_open=0,         # rollouts without a coverage gain after which the next level opens alongside the
                             # stalled one, logged as stall-open (0 = never, as in the brief)
    gshare_every=25,         # steps between measurements of the zero-variance term's gradient-norm share
    level_eval_every=3600,   # seconds between the 512-per-level and exhaustive greedy evaluations
    level_eval_n=512,
)

# Arms of the 2026-12-07 run. Sizes come from RUNS; every arm uses one learning rate (owner decision).
LR_ALL = 5.0e-4
_ALL = dict(vec_prompt=True, canonical_answers=True)
_FIX0 = dict(_ALL, skip_signal_free=True, sched='rollouts')
# zv_sat='token': the whole-answer form failed five preflight runs (job 2670361a and a local run). A long,
# diffuse answer has total probability near zero, so the push vanishes and the model stays there.
# zv_mode='both' with a 25% rehearsal share ("both25", owner 2026-12-07): all-right groups get +(1-b), which
# holds solved answers in place while new levels open. In preflight 4 it kept 97% and 94% greedy accuracy on
# mastered levels (neg_only with 10% rehearsal: 94% and 89%) and mastered the most levels.
_SIGNAL = dict(_FIX0, zv_mode='both', zv_sat='token', sampler='variance', fr_weight='unsolved',
               fr_split=(0.60, 0.25, 0.15), unlock='coverage', ans_ent_scope='level', fr_stall_open=5_000_000)
ARMS = {
    'A': dict(_ALL),                            # control: v5 algorithm and curriculum (plumbing fixes, strict answers)
    # owner, 2026-12-07: the new arms use the add-first order (bridge and two-digit + - before multiplication)
    'B': dict(_SIGNAL, levels='bridge_add'),    # signal fix: changes 0-5
    'C': dict(_SIGNAL, levels='v5_add'),        # changes 0-2, 4, 5 without the bridge levels
    'D': dict(_SIGNAL, levels='bridge_add'),    # size reference (run with nt)
    'F0': dict(_FIX0),                          # phase 0: v5 plus change 0 only
}


# Preflight variants of an arm (Gate 1 tuning), e.g. --runs B:s:0:sat
VARIANTS = {
    'plain': dict(zv_sat=False),                 # change 1 as first specified: advantage -b, push ~ (1-p)
    'w4': dict(zv_sat=False, zv_weight=4.0),
    'w16': dict(zv_sat=False, zv_weight=16.0),
    'tok': dict(zv_sat='token'),                 # saturation-aware push per token (job fad2f673's 'sat')
    'ans': dict(zv_sat='answer'),                # ... on the whole answer
    # forgetting when a new level opens (local run of 2026-12-07 05:10Z): all-right groups get +(1-b) as well,
    # so solved problems are reinforced; the second also raises the rehearsal share to 25%
    'both': dict(zv_mode='both', fr_split=(0.75, 0.10, 0.15)),
    'both25': dict(zv_mode='both', fr_split=(0.60, 0.25, 0.15)),   # now the arm default
    'neg': dict(zv_mode='neg_only', fr_split=(0.75, 0.10, 0.15)),  # the launch candidate before preflight 4
    'nf': dict(ans_ent_scope='off'),             # entropy floor off
    'toknf': dict(zv_sat='token', ans_ent_scope='off'),
    'var': dict(fr_weight='variance'),           # frontier weight as first specified
    'af': dict(levels='bridge_add', fr_stall_open=0),   # preflight 3's name for what is now arm B's default
    'afc': dict(levels='v5_add'),
    'mf': dict(levels='bridge'),                 # multiplication-first order (the brief's original)
    'z1': dict(zv_weight=1.0),
    # job fad2f673 only (padded answers still counted there):
    'sat': dict(zv_sat='token', canonical_answers=False),
    'satnf': dict(zv_sat='token', ans_ent_scope='off', canonical_answers=False),
}


def run_cfg(size, arm=None, var=None, **over):
    """full config of one run. arm=None is the plain v5 run (as in job a230c6d5)."""
    cfg = dict(COMMON, **RUNS[size])
    if arm is not None:
        cfg.update(ARMS[arm], lr=LR_ALL, budget=0)  # phases 0-2: no arm uses a scratchpad
    if var:
        cfg.update(VARIANTS[var])
    cfg.update(over)
    return cfg


def run_tag(size, arm=None, seed=0, var=None):
    return size if arm is None else f'{arm}-{size}-s{seed}' + (f'-{var}' if var else '')
