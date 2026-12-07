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
)
