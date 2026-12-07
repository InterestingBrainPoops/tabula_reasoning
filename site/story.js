// Narrative for the results page (final, written after job a230c6d5; see LOG.md).
window.HEADLINE = 'Reward alone taught tiny transformers one-digit arithmetic, then the learning signal ran dry';
window.LEDE = 'Six transformers of 0.6M to 10.6M parameters were trained overnight from random weights, using reinforcement learning only: no pretraining, no worked examples, no supervised data. Each could write freely in a scratchpad before answering and was rewarded only for an exactly right answer. The 1.8M and 3.9M models learned one-digit addition and subtraction almost perfectly and about three quarters of one-digit multiplication. None learned to write a two-digit answer. The cause was the training signal, not the arithmetic: in most runs fewer than 1% of rollouts carried any gradient. No model used its scratchpad to reason: the small ones stopped writing in it, and the 10.6M ones filled it with repeated symbols.';
window.STORY = `
<h3>Results in brief</h3>
<ul>
<li><b>What was learned.</b> Greedy accuracy on 512 fresh problems per level, from the final weights:
  <ul>
  <li><b>s (1.8M)</b> solves every one-digit addition and subtraction level, carries and negative answers included, at 98–100%. <b>m (3.9M)</b> scores 91–100% on the same levels.</li>
  <li><b>xs (0.6M)</b> is reliable only on copying a digit and carry-free sums. It gets 65–75% once a carry or a negative answer is needed.</li>
  <li>The best one-digit multiplication score is 73–76% (s and m).</li>
  <li>The best score on level 7, two-digit sums and differences up to 99, is 34–38%. That is roughly the share of level-7 problems whose operands are both one-digit. Split 2,000 level-7 problems by operand: with two one-digit operands s gets 99% and m 96%; with any two-digit operand they get 8% and 5.5%.</li>
  <li>The 10.6M models finished far lower down the curriculum (see below).</li>
  </ul></li>
<li><b>Size vs updates.</b> Per hour, bigger was not better here. All six runs shared one GPU for 9.07 hours of RL:
  <ul>
  <li>xs and s made about 47,000 updates; m 37,000; nt (10.6M, no scratchpad) 34,000.</li>
  <li>The two 10.6M thinking runs made only 4,300 (l) and 1,400 (lk), because writing long scratchpads makes every step slow.</li>
  <li>Even at a similar number of updates, the larger model did not do better. nt (10.6M, 34,000 updates) ended weaker than m (3.9M, 37,000 updates): 90–92% on the first two levels and 65–89% on the next three, where m scores 91–100%. This is one seed each, and nt used a slightly lower learning rate (4e-4 against 5e-4).</li>
  </ul></li>
<li><b>Learning signal.</b> A group of 16 rollouts teaches something only when some are right and some are wrong. That was rare:
  <ul>
  <li>The median share of rollouts in such mixed groups was 0.8% for s and m, and zero for xs and nt.</li>
  <li>39–70% of training steps had no mixed group at all (xs 70%, nt 61%, m 43%, s 39%).</li>
  <li>The mean reward of about 0.6 hid this: it was all-right groups on old levels averaged with all-wrong groups on the newest one.</li>
  </ul></li>
<li><b>Thinking.</b> The scratchpad never helped, by any measure we have:
  <ul>
  <li>Accuracy with a thinking budget of 0, the training budget, and twice the training budget is the same to within noise for every run.</li>
  <li>The emergence probe, which looks for correct intermediate results in the scratch, scores about 0.001, which is chance. It is undefined on one-operation problems, which have no intermediate result, and no run trained past them, so it could not have fired.</li>
  <li>xs, s and m cut the scratchpad to about zero tokens within their first half hour.</li>
  <li>l filled it with brackets and equals signs, e.g. <code>1-9 → )=)=)=))=)=)=)=))5</code>. lk, forced to write at least 32 tokens, filled it with the digit 1, e.g. <code>3+1 → 7111…111</code>.</li>
  </ul></li>
<li><b>Generalization.</b> The evaluation grid (multi-operation chains, 2–6-digit numbers, nested brackets) sits entirely beyond where training stopped. Accuracy there is 1–5% in distribution and under 1% out of distribution for every run. The grid shows that no run got there; it cannot rank them.</li>
</ul>

<h3>What was trained</h3>
<p>Six decoder-only transformers were trained from random initialisation with reinforcement learning only: no pretrained weights,
no supervised fine-tuning and no example solutions. Every episode is a prompt such as <code>37+5*2</code>, then a free scratchpad
opened by <code>&lt;think&gt;</code>, then <code>&lt;/think&gt;</code>, an answer and an end token. The reward is 1 if the answer equals the exact
integer value and 0 otherwise. There is no partial credit, no length penalty and no format reward.</p>
<ul>
<li><b>Sizes:</b> xs 0.6M, s 1.8M, m 3.9M and l 10.6M parameters, each with a 256-token scratchpad.</li>
<li><b>Controls:</b> <b>nt</b> is the 10.6M model with no scratchpad (it must answer immediately); <b>lk</b> is the 10.6M model forced to write at least 32 scratch tokens.</li>
<li><b>Representation:</b> a character vocabulary (digits, <code>+ - * / ( ) =</code>, <code>~</code> for a minus sign, comma and space). Numbers are written least-significant digit first, with per-digit position embeddings (Abacus-style) and rotary positions, both with random offsets in training. The transcript browser shows both the raw form and a human-readable form.</li>
<li><b>Decoding:</b> constrained only to the episode format (the answer must be a well-formed number followed by the end token). Nothing constrains what goes in the scratchpad.</li>
</ul>

<h3>Algorithm</h3>
<p>GRPO, with a token-level loss and decoupled clip bounds as in DAPO, and an advantage without standard-deviation scaling as in Dr. GRPO:</p>
<ul>
<li>16 samples per prompt and 128 prompts per step (2,048 rollouts per step).</li>
<li>Advantage = reward minus the group mean, with no standard-deviation scaling. Groups whose 16 rewards are all the same carry no signal and are dropped.</li>
<li>Token-mean loss, asymmetric clipping (0.2 / 0.28), no KL term, AdamW.</li>
<li>All six runs trained at the same time on one DGX Spark (GB10) for 9.07 hours of RL. The whole job took 9.13 hours and exited cleanly.</li>
</ul>

<h3>Curriculum</h3>
<p>The curriculum has 21 levels, from copying a digit up to seven-term, three-digit expressions (see the table below).</p>
<ul>
<li>Each run samples mostly from the levels it is still learning.</li>
<li>A level unlocks when its moving-average pass rate reaches 0.75.</li>
<li>A failsafe unlocks the next level after 3M rollouts at the top level with a pass rate of at least 0.55. Those unlocks are marked <i>forced</i>.</li>
</ul>

<h3>How the night went</h3>
<p><b>First attempt (v4): entropy collapse.</b> Within about 20 minutes, every run sat on level 1 (one-digit addition) at 45–50% reward.</p>
<ul>
<li>The policies had become nearly deterministic, so most groups of 16 got identical rewards and were dropped as having no signal.</li>
<li>Learning stopped. l's scratchpad shrank from 66 tokens to 1.</li>
</ul>
<p><b>Relaunch (v5), with three changes:</b></p>
<ol>
<li>An adaptive entropy floor on answer tokens, keeping answer entropy near a target that decays from 0.25 to 0.08 nats. It also applies to a sample of the zero-signal groups, which contribute only the entropy term.</li>
<li>An eased curriculum: 5 extra stepping-stone levels (no-carry addition, subtraction alone, multiplication alone, small 2-digit numbers, 3 single-digit terms).</li>
<li>An unlock threshold of 0.75 instead of 0.8, plus the forced-unlock failsafe.</li>
</ol>
<p>Dense or partial-credit rewards were deliberately not used.</p>

<p><b>v5: what happened.</b></p>
<ul>
<li><b>Plateaus, then unlocks that fired on noise.</b> Every run alternates long flat stretches with sudden unlocks, and reward drops after each one. The level average that triggers an unlock moves by up to half per step, so it is close to a two-step mean. Both kinds of unlock fired on lucky draws and are not different in kind:
  <ul>
  <li>"Natural" unlocks at an average of 0.75 or more often had a real pass rate near 0.5 over the 200 steps before: 0.46 for m at level 4, 0.52 for nt at level 5, 0.56 for xs at level 7.</li>
  <li>Failsafe unlocks at 0.55–0.58 had real pass rates of 0.35 to 0.56.</li>
  </ul>
  The failsafe unlocks were:
  <ul>
  <li><b>xs:</b> levels 3, 4, 5 and 6 were forced.</li>
  <li><b>s:</b> levels 3 and 6.</li>
  <li><b>m:</b> level 6.</li>
  <li><b>nt:</b> levels 3, 4 and 6.</li>
  <li><b>l:</b> level 3, after about 2,600 steps on level 2.</li>
  <li><b>lk</b> never left level 2.</li>
  </ul>
  The deepest dip is at level 3 (a−b), the first time answers can be negative: m fell to 0.21 reward and xs to 0.38.</li>
<li><b>Multiplication never reached the bar.</b> One-digit multiplication (level 5) stalled below the 0.75 pass rate for every run that reached it, and was force-unlocked.
  <ul>
  <li>m and s then passed the mixed-operator level within seconds. That looks like sudden skill transfer but isn't: two thirds of the mixed level is addition and subtraction, which they had already mastered, so its average crossed 0.75 at once.</li>
  <li>Final greedy accuracy on multiplication alone is still 73–76% for s and m, and 41% for xs.</li>
  </ul></li>
<li><b>Level 7 (two-digit sums and differences up to 99) was a wall.</b> s and m spent more than 30,000 steps there; xs and nt also ended there. The failsafe never fired, so the pass rate there stayed below 0.55. The models kept solving the one-digit problems inside level 7 and failed nearly every problem with a two-digit operand. Half or more of their wrong answers had too few digits, e.g. 25+2 → 7 and 97−6 → 3. Carrying was never reached. Answers are written units digit first, so a carry does not need a deeper forward pass.</li>
<li><b>The small models dropped their scratchpad</b> within their first half hour and answered directly from then on.</li>
<li><b>The 10.6M thinking model (l) kept writing.</b> Its scratch length came in waves of 45–120 tokens. The waves never lined up with reward gains, and the content is filler.</li>
<li><b>lk filled its budget.</b> It wrote the full 256 tokens (almost all the digit 1) and managed only 1,440 updates.</li>
</ul>

<p><b>Per step vs per hour.</b> At 10.6M, the scratchpad runs passed carry-free addition in fewer steps: lk about 200, l about 600, nt about 1,900. But a thinking step costs far more time. l ran at about 4–8 steps per minute while writing scratch, against about 50 when it wrote none, and lk at about 2. Over a fixed night, the thinking runs got 8–25 times fewer updates. The step/time switch at the top of the page shows both views. The forced filler tokens may have acted as extra compute in lk's early steps, but nothing in the final evals shows a benefit.</p>

<h3>What this suggests</h3>
<ul>
<li>With binary reward and no examples, a scratchpad is a cost before it is a tool. Writing in it slows every step, and nothing rewards useful content until the model already happens to write some. Under GRPO, the cheapest policy (write nothing) won wherever it was allowed.</li>
<li>The barrier was signal starvation and exploration, not carries and not model size. A multi-token answer is almost never hit by chance, and a group in which every rollout is wrong teaches nothing under this advantage. So most rollouts went to problems that were already solved or still hopeless, and a confidently wrong answer was never corrected.</li>
<li>The next run targets that directly:
  <ul>
  <li>give all-wrong groups a small negative advantage, so wrong answers lose probability</li>
  <li>sample problems where success is uncertain, not by level</li>
  <li>add small bridging levels between one-digit and two-digit answers</li>
  <li>unlock levels on how many distinct problems are solved, not on a fast average, and never by force</li>
  </ul></li>
</ul>

<h3>Caveats</h3>
<ul>
<li>This is one seed per configuration.</li>
<li>All six runs shared one GPU, so wall-clock comparisons include contention.</li>
<li>The learning rate differed by model size (1e-3 for xs, 7e-4 for s, 5e-4 for m, 4e-4 for the 10.6M runs), so comparisons across sizes are confounded.</li>
<li>The reward on the curves is the mean over each run's own curriculum mix, so the same reward means different things on different levels.</li>
<li>The per-level table was computed after the job, on a laptop GPU, from the downloaded bf16 final weights with the same greedy decoding as the in-job eval.</li>
<li>The fixed probe set (32 problems per level) is noisy at single-level resolution.</li>
</ul>
`;
