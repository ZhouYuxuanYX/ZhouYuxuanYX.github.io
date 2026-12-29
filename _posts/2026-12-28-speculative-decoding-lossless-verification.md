---
layout: post
title: "The Frontier of Lossless Verification in Speculative Decoding"
date: 2026-12-28 00:00:00 +0000
categories: [LLM, Speculative Decoding, Machine Learning]
excerpt: "A unified guide to lossless verification in speculative decoding, from rejection sampling and Block Verification to Tree HSD, with SGLang PRs and batched serving benchmarks."
image:
  path: /assets/images/hsd_share_card.png
  width: 1200
  height: 630
  alt: "Two orthogonal axes of lossless verification in speculative decoding: Marginal to Joint (Single-Draft HSD rescuing GSM8K 'she work ed 45' from 82% to 100%) and Single-Draft to Draft Trees (Tree HSD handing the stop residual to sibling spines)."
---

<div style="background: #f8f9fa; border-left: 3px solid #2a7ae2; padding: 0.95em 1.2em; margin: 0 0 1.6em 0; border-radius: 0 4px 4px 0; font-size: 0.95em;">
  <p style="margin: 0 0 0.5em 0;"><b>TL;DR</b></p>
  <ul style="margin: 0 0 0.65em 1.2em; padding: 0;">
    <li><b>Two orthogonal axes:</b> lossless verification moves beyond marginal token-wise rejection sampling by verifying prefixes <b>jointly</b> (Single-Draft HSD / Block Verification) and extending from <b>one draft to draft trees</b> (RRS / RRSw to Tree HSD), accepting strictly more tokens from the same drafter while matching $p$ identically.</li>
    <li><b>Match draft temperature first:</b> under stochastic decoding ($T_{\text{target}} &gt; 0$), greedy drafting ($T_{\text{draft}} = 0$) leaves 20–35% accepted length (15–20% throughput) on the table before verifier choice even enters.</li>
    <li><b>Shipping in SGLang:</b> sampled-tree RRSw (<code>#59809</code>) and Tree HSD (<code>#59810</code>) make compact narrow trees (<code>k=2, S=4, N=15</code>) the sweet spot at low-to-medium batch sizes (up to +18% over chains on Hopper <code>bs=4–8</code>; 533 to 2,613 tok/s across <code>bs=1–8</code> and 6,952 tok/s at <code>bs=32</code> on Blackwell FP8), with single chains taking over at <code>bs=64</code>.</li>
  </ul>
  <p style="margin: 0; font-size: 0.9em; color: #555;">
    <b>Jump to:</b>
    <a href="#section-1-single-draft-verification">§1 Single-Draft</a> &middot;
    <a href="#section-2-multi-draft-and-draft-tree-verification">§2 Multi-Draft &amp; Trees</a> &middot;
    <a href="#section-3-shipping-in-sglang">§3 SGLang &amp; Serving</a> &middot;
    <a href="#reproducing-table-1-and-exact-equivalence">Reproduce</a> &middot;
    <a href="#where-lossless-verification-stops">Limits</a>
  </p>
</div>

At small-to-medium batch sizes, LLM decoding is memory-bandwidth bound, so verifying $\gamma$
candidate tokens proposed by a fast draft model $q$ in one forward pass of the target model $p$
costs almost the same as scoring one token; a *lossless* verifier guarantees that the emitted
sequence matches autoregressive sampling from $p$ exactly. In practice, speculative decoding breaks
down into three distinct axes: **verification algorithms**, **drafter design**, and **serving-side
optimization** (e.g., dynamic draft truncation, kernel and vocabulary engineering). Across the
field, verification is commonly treated as settled after standard rejection sampling, while
published benchmarks often conflate these axes (sometimes all three at once).
[DSpark](https://arxiv.org/abs/2607.05147) [10], for instance, defaults to matched
$T_{\text{draft}} = T_{\text{target}} = 1$ rejection sampling (which markedly lifts accepted length
on high-entropy tasks) and bundles a serving-side dynamic draft truncation scheduler, while
reporting unusually low accepted lengths for competing drafters compared with our controlled
$T_{\text{target}} = 1$ measurements
([Section 3.1](#31-match-the-draft-temperature-t_textdraft--t_texttarget)).

Treating verification as solved only held when benchmarks centered on greedy decoding
($T_{\text{target}} = 0$), where every lossless verifier reduces to exact token matching.
Increasingly, though, the workloads that matter run with stochastic sampling
($T_{\text{target}} > 0$): RL training rollouts sample for exploration, where high and fluctuating
policy entropy causes greedy drafting to break down [8], and real-world serving spans a mixture of
low- and high-entropy requests yet is overwhelmingly stochastic [7]. Under stochastic sampling,
many practitioners and default engine paths still draft greedily ($T_{\text{draft}} = 0$) or with
deterministic top-$k$ and lose 15–20% throughput
([Section 3.1](#31-match-the-draft-temperature-t_textdraft--t_texttarget),
[Section 3.2](#32-sglang-pr-map-and-batched-serving-speedup)), whereas frontier labs, including
[Qwen](https://arxiv.org/abs/2606.12370) [8], [GLM](https://z.ai/blog/glm-5.2) [9], and
[DeepSeek](https://arxiv.org/abs/2607.05147) [10], have already caught on and adopted matched
stochastic drafting ($T_{\text{draft}} = T_{\text{target}}$) with probabilistic rejection sampling.

Yet beyond matching the draft temperature lies a second layer that open-source serving stacks
rarely tap: **the verification algorithm itself**. Most open-source implementations that adopt
stochastic drafting still stop at standard token-wise rejection sampling, even though better
lossless verifiers accept strictly more tokens from the same drafter by verifying prefixes jointly
rather than marginally and extending from a single draft to multiple drafts (which engines like
SGLang lacked until very recently).

This post isolates the verification axis, walking through lossless verification from standard
rejection sampling to **HSD** [1], alongside the SGLang PRs that ship them. Lossless verification
advances along two orthogonal axes:

**1. Marginal vs. Joint verification (how you verify).** Checking one token at a time gives
**Token-wise Rejection Sampling** [2]. Verifying a whole prefix jointly lets strong later tokens
rescue a slightly weak early token, giving **Single-Draft HSD** [1], which is equivalent to
**Block Verification** [3] but derived from an intuitive, directly interpretable branch-mass
conservation picture (Figure 1).

<figure style="display: flex; flex-direction: column; align-items: center; text-align: center;">
  <img src="{{ '/assets/images/sd_marginal_vs_joint.png' | relative_url }}"
       alt="Top-to-bottom comparison of Marginal vs. Joint lossless verification on the real GSM8K draft from HSD Section 5.4 ('she work ed 45 -'), sharing a top raw-probability strip (target p = 0.72, 1.00, 1.00, 1.00, 0.00; draft q = 0.88, 0.79, 0.65, 0.26, 0.68). Top (a) Marginal (Token-wise Rejection Sampling): 'she' has p/q = 0.72/0.88 = 0.82, leaving an 18% chance of rejecting at position 1, losing the strong tail 'work ed 45' (p = 1.00 > q), resampling 1 token, and stopping (keeping all 4 tokens only 82% of the time). Bottom (b) Joint (Single-Draft HSD / Block Verification): backward scan rejects '-' (p = 0, R_5 = 0), tracks cumulative joint ratios R_t = p(X_{1:t})/q(X_{1:t}) = 0.82 -> 1.03 -> 1.59 -> 6.12, jointly accepts 'she work ed 45' with probability 1 via R_4 = 6.12 >= 1, and resamples 1 token after '45' (keeping all 4 tokens 100% of the time)."
       style="width:100%; max-width:920px; height:auto;">
  <figcaption style="max-width: 820px; margin: 0.6em auto; text-align: left;">
    <b>Figure 1:</b> <b>Marginal vs. Joint</b> verification on the real GSM8K draft from HSD §5.4
    [1], sharing the raw target $p$ and draft $q$ probabilities at top (ratios rounded from 4-decimal
    paper values). (a) Under marginal token-wise rejection sampling, <code>she</code> is accepted
    only with probability $\min(1, p/q) = 0.82$, leaving an <b>18% chance</b> of rejecting at
    position 1 and discarding the strong tail (keeping all 4 tokens only 82% of the time).
    (b) Joint verification (Single-Draft HSD / Block Verification) scans backward from
    <code>-</code> ($p = 0, R_5 = 0$) and accepts <code>she worked 45</code> with
    <b>probability 1</b> via its 4-token joint ratio $R_4 = p(X_{1:4})/q(X_{1:4}) = 6.12 \ge 1$.
  </figcaption>
</figure>

**2. Single-Draft vs. Multi-Draft (what you verify).** Checking a single draft stops on rejection
to resample one token, whereas checking multiple drafts hands the residual off to another drafted
candidate so verification keeps going in the same target pass, lifting marginal verification to
**Recursive Rejection Sampling (RRS / RRSw)** [4, 5] and joint verification to **Multi-Draft / Tree
HSD** [1] (Figure 2).

<figure style="display: flex; flex-direction: column; align-items: center; text-align: center;">
  <img src="{{ '/assets/images/sd_single_vs_multi_draft.png' | relative_url }}"
       alt="Top-to-bottom comparison of Single-Draft HSD vs. Multi-Draft HSD continuing from Figure 1 after jointly accepting 'she work ed 45' (R_4 = p/q = 6.12 >= 1) and rejecting '-' (p = 0, R_5 = 0). Top (a) Single-Draft HSD: after rejecting '-' (p = 0), draws 1 replacement token and ends the step, waiting for the next target pass. Bottom (b) Multi-Draft HSD: keeps the same 4-token spine, skips the unused depth-1 sibling 'Eliza work', and hands the stop residual off to the depth-5 sibling 'hours ...' to keep verifying within the same target pass."
       style="width:100%; max-width:920px; height:auto;">
  <figcaption style="max-width: 820px; margin: 0.6em auto; text-align: left;">
    <b>Figure 2:</b> <b>Single-Draft vs. Multi-Draft</b> verification continuing directly from
    Figure 1. After jointly accepting <code>she worked 45</code> ($R_4 = 6.12 \ge 1$) and rejecting
    <code>-</code> ($p = 0, R_5 = 0$), (a) Single-Draft HSD resamples one token and ends the step,
    while (b) Multi-Draft HSD hands the depth-5 stop residual off to sibling <code>hours …</code> in
    the same target pass.
  </figcaption>
</figure>

Below, we walk through the full 2×2 space: Section 1 covers single-draft verification (Marginal →
Joint), Section 2 covers multi-draft and draft-tree verification (Marginal → Joint), and Section 3
covers shipping in SGLang (draft temperature matching, the 2×2 PR map and batched serving speedup,
and three practical serving gotchas behind conflicting benchmarks).

**Contents**

* TOC
{:toc}

## Section 1: Single-Draft Verification

Start with single-draft verification: one linear draft chain.
Given a draft $x_1, \dots, x_\gamma$ from $q$ with prefixes $X_{1:t} = (x_1, \dots, x_t)$ (prompt
conditioning omitted), **one target pass gives $p(\cdot \mid X_{1:t})$ for $t = 0, \dots, \gamma$,
and nothing off the drafted path.** A verification step accepts some prefix $X_{1:\tau}$ and emits
one extra token (either a resampled replacement on rejection, or a bonus token from
$p(\cdot \mid X_{1:\gamma})$ if the full draft passes), yielding $\tau + 1$ tokens per pass (its
expectation is the *block efficiency*). Throughout Sections 1–2 we assume matched stochastic
drafting ($T_{\text{draft}} = T_{\text{target}} > 0$);
[Section 3.1](#31-match-the-draft-temperature-t_textdraft--t_texttarget) measures why mismatching
$T_{\text{draft}}$ costs 20–35% accepted length before verification algorithms even enter the
picture.

### 1.1 Marginal verification: token-wise rejection sampling

The classic rule of Leviathan et al. [2] checks the **marginal** next-token
distribution at each position, left to right (conditioning on the prefix is left implicit within
one position). After sampling $x \sim q$, accept it with probability $h(x) = \min(1,\, p(x)/q(x))$
and move to the next token; on the first rejection, draw a replacement from the normalized deficit
$P_{\text{res}}$ and discard the rest of the draft (Figure 3).

<figure style="display: flex; flex-direction: column; align-items: center; text-align: center;">
  <img src="{{ '/assets/images/hsd_tokenwise_verify.png' | relative_url }}"
       alt="Marginal token-wise rejection sampling with a top circle legend (Accepted token in blue, Rejected token in red, Resampled token in orange, Pending draft token in white, Discarded token in dashed gray). Left: draft q(x_t) and target p(x_t) split into Overlap sum min(p,q) (blue), Excess sum max(q-p, 0) (red), and Deficit sum max(p-q, 0) (orange), with the Accept h(x), Reject 1-h(x), and Resample P_res(x) formulas framed below. Right: Case 1 accepts x1' (prob h) and checks the next token; Case 2 rejects x2' (prob 1-h), resamples x2'' from P_res, and discards x3'."
       style="width:100%; max-width:1000px; height:auto;">
  <figcaption style="max-width: 820px; margin: 0.6em auto; text-align: left;">
    <b>Figure 3:</b> Marginal verification on a single draft. Left: total overlap
    $\sum_x \min(p(x), q(x))$ (blue), draft excess $\sum_x \max(q(x) - p(x),\, 0)$ (red), target
    deficit $\sum_x \max(p(x) - q(x),\, 0)$ (orange), and the accept / reject / resample rules.
    Right: accepted tokens advance forward; the first rejection draws one replacement token from
    $P_{\text{res}}$ and discards the rest of the draft.
  </figcaption>
</figure>

**Why marginal verification is lossless.** Split the vocabulary into three total areas: overlap
$\sum_x \min(p(x), q(x))$ (blue), draft excess $\sum_x \max(q(x) - p(x),\, 0)$ (red), and target
deficit $\sum_x \max(p(x) - q(x),\, 0)$ (orange). Because $p$ and $q$ are proper distributions over
the same vocabulary (both sum to 1), subtracting the overlap leaves **excess $=$ deficit**, so they
cancel identically in the resampling term and the emitted distribution equals $p(x)$ exactly
(Figure 4). Keep that cancellation in mind: when we move from *marginal* to *joint* distributions
in Section 1.2, it is precisely this `excess = deficit` symmetry that breaks.

<figure style="display: flex; flex-direction: column; align-items: center; text-align: center;">
  <img src="{{ '/assets/images/hsd_tokenwise_areas.png' | relative_url }}"
       alt="Left: draft q(x_t) and target p(x_t) split into Overlap sum min(p,q), Excess sum max(q-p, 0), and Deficit sum max(p-q, 0), with a mass-conservation card showing sum q(x) = Overlap + Excess = 1 and sum p(x) = Overlap + Deficit = 1 so Excess = Deficit. Right: two-step lossless proof showing Accepted = min(p(x), q(x)) and Resampled = Excess * max(p(x) - q(x), 0) / Deficit = max(p(x) - q(x), 0) via Excess = Deficit cancellation, summing to p(x) identically with acceptance rate alpha = 1 - TV(p,q)."
       style="width:100%; max-width:1000px; height:auto;">
  <figcaption style="max-width: 820px; margin: 0.6em auto; text-align: left;">
    <b>Figure 4:</b> Losslessness and acceptance rate of marginal verification. Because total draft
    excess equals total target deficit over the full vocabulary, accepted plus resampled mass
    equals $p(x)$ identically, and the per-token acceptance rate equals the total overlap
    $\alpha = 1 - \text{TV}(p, q)$.
  </figcaption>
</figure>

Under independent acceptance $\alpha = 1 - \text{TV}(p, q)$, a step emits
$(1 - \alpha^{\gamma+1})/(1 - \alpha)$ tokens on average [2], and if one draft forward costs a
fraction $c$ of a target pass, wall-clock speedup scales as
$(1 - \alpha^{\gamma+1})/\big((1 - \alpha)(1 + \gamma c)\big)$.

### 1.2 Stepping from marginal to joint: why marginal checks leave tokens on the table

Even with matched $T_{\text{draft}} = T_{\text{target}} > 0$, **marginal verification is local**.
Write the per-token ratio $r_t = p(x_t \mid X_{1:t-1}) / q(x_t \mid X_{1:t-1})$ and the cumulative
joint prefix ratio $R_t = p(X_{1:t}) / q(X_{1:t}) = \prod_{i=1}^t r_i$ (with $R_0 = 1$). We already
saw the consequence in Figure 1: on the real GSM8K draft `"she worked 45"` from HSD §5.4 [1],
checking each $r_t$ in isolation leaves an 18% chance of rejecting `"she"` ($r_1 = 0.82$) and
discarding the strong tail, even though the 4-token joint ratio reaches $R_4 = 6.12 \ge 1$.

Why not simply replace $p(x_t)/q(x_t)$ with $p(X_{1:t})/q(X_{1:t})$? Once you move from
single-token marginals to joint sequence distributions, the `excess = deficit` symmetry breaks, a
problem we call **joint intractability** (Figure 5).

<figure style="display: flex; flex-direction: column; align-items: center; text-align: center;">
  <img src="{{ '/assets/images/hsd_joint_branch.png' | relative_url }}"
       alt="Left: the joint distributions of draft and target over sequences, grey except for one branch where red excess and orange deficit differ. Right: a token tree in which the drafted path is solid, the other continuations of the first drafted token are dashed blue, and everything under an undrafted first token is dashed grey."
       style="width:100%; max-width:1000px; height:auto;">
  <figcaption style="max-width: 820px; margin: 0.6em auto; text-align: left;">
    <b>Figure 5:</b> Joint intractability. Left: over length-$t$ sequences, one
    target pass only reveals the coloured slice, the branch $\text{Branch}(X_{1:t-1})$, where red
    excess and orange deficit need not match. Right: sibling continuations of the drafted prefix
    $x_1^{\prime}$ (dashed blue) are known; everything under an undrafted prefix $x_1^{\prime\prime}$
    (grey) is unknown.
  </figcaption>
</figure>

Inside the only sequence subset the verifier can see at depth $t$, the *branch* of one-token
continuations $\text{Branch}(X_{1:t-1}) = \lbrace (X_{1:t-1}, \tilde{x}) : \tilde{x} \in \mathcal{V} \rbrace$, two
things go wrong simultaneously:

- **Issue 1 (`excess ≠ deficit` inside a branch).** Over a single token's marginal, $p$ and $q$
  both sum to 1. Over $\text{Branch}(X_{1:t-1})$, they sum to $p(X_{1:t-1})$ and $q(X_{1:t-1})$,
  which are unequal. Whenever $p(X_{1:t-1}) > q(X_{1:t-1})$, the branch's target deficit exceeds
  its draft excess, so there is not enough rejected mass inside the branch to repair itself.
- **Issue 2 (off-path probabilities are unknown).** Borrowing mass from outside the branch means
  resampling into an undrafted prefix like $x_1^{\prime\prime}$, whose next-token probabilities were
  never computed in the target pass.

Simply accepting jointly and resampling inside the last branch is therefore **lossy**. To stay
strictly lossless in one target pass, we have to resolve both issues.

### 1.3 Joint verification on one chain: Single-Draft HSD (equivalent to Block Verification)

Sun et al. [3] first established an optimal one-pass lossless single-draft rule (**Block
Verification**), verifying correctness by backward induction on a 1D running clamp
$\pi_t = \min(1,\, \pi_{t-1}\, r_t)$. While provably optimal on a single chain, an inductive proof
offers little interpretability: it hides *why* the residual distribution balances probability mass
and does not generalize cleanly to multiple drafts or draft trees.
**[Hierarchical Speculative Decoding (HSD)](https://arxiv.org/abs/2601.05724) [1]** derives the
**exact same single-draft rule** from a directly interpretable geometric principle,
**probability-mass conservation across tree branches** (bottom panel of Figure 1). Every quantity
(`capped deficit`, `capped excess`, and `stop probability`) has a clear visual meaning, and the
stop residual falls out directly as the exact uncovered target distribution ready to hand off to
sibling drafts in Section 2.

#### 1. Branch mass conservation across levels

Inside one branch $\text{Branch}(X_{1:t-1})$ (all next-token continuations of prefix $X_{1:t-1}$),
target and draft probabilities sum to $p(X_{1:t-1})$ and $q(X_{1:t-1})$ rather than $1$. Subtracting
their overlap leaves one simple identity:

$$
\text{Deficit} - \text{Excess} = p(X_{1:t-1}) - q(X_{1:t-1}).
$$

- **Deficient vs. surplus branches (Figure 6a–b):** When the draft under-predicted the prefix
  ($p > q$, orange), deficit exceeds excess, so the branch lacks mass to repair itself locally.
  When the draft over-predicted the prefix ($q \ge p$, red), excess $\ge$ deficit, so the branch
  repairs itself locally and has $(q - p)$ of surplus rejected mass to spare.
- **Hierarchical conservation (Figure 6c):** Step one level up to the parent branch
  $\text{Branch}(X_{1:t-2})$, where each child prefix $X_{1:t-1}$ is just a single bar: every
  deficient child ($p > q$) rolls up directly into one deficit bar of its parent, and every surplus
  child ($q > p$) rolls up into one excess bar of its parent, canceling out to $1 - 1 = 0$ at the
  root.

<figure style="display: flex; flex-direction: column; align-items: center; text-align: center;">
  <img src="{{ '/assets/images/hsd_branch_hierarchy.png' | relative_url }}"
       alt="Two-row diagram of branch mass conservation across tree levels. Top-left (a) Prefix Tree & Branches: parent prefix X_{1:t-2} splits into an under-predicted deficient child X'_{1:t-1} (p > q, orange) and an over-predicted surplus child X''_{1:t-1} (q > p, red). Bottom row (b) Child Branch histograms: bottom-left Surplus Child Branch(X''_{1:t-1}) has Excess > Deficit (repairs itself with mass to spare); bottom-right Deficient Child Branch(X'_{1:t-1}) has Deficit > Excess (lacks mass to self-repair). Top-right (c) Parent Branch(X_{1:t-2}): arrows roll both child gaps up into one red excess bar and one orange deficit bar of the parent, obeying Deficit - Excess = p(X_{1:t-1}) - q(X_{1:t-1}) and canceling to 1 - 1 = 0 at the root."
       style="width:100%; max-width:980px; height:auto;">
  <figcaption style="max-width: 840px; margin: 0.6em auto; text-align: left;">
    <b>Figure 6:</b> Branch asymmetry and hierarchical mass conservation across tree levels.
    (a)–(b) An over-predicted child prefix ($q > p$, red) yields a surplus branch
    ($\text{Excess} > \text{Deficit}$), while an under-predicted sibling ($p > q$, orange) yields a
    deficient branch ($\text{Deficit} > \text{Excess}$). (c) Stepping up to the parent branch
    $\text{Branch}(X_{1:t-2})$, each child branch rolls up directly into one excess or deficit bar,
    canceling to $1 - 1 = 0$ at the root.
  </figcaption>
</figure>

#### 2. Naive backward scan → Capped HSD

If you turn that hierarchy straight into an uncapped backward scan (**Naive HSD**, Algorithm 1 of
[1]), stopping at prefix $X_{1:\tau}$ still requires redrawing every remaining position
$\tau + 1, \dots, \gamma$ to preserve the full sequence distribution. As soon as the first redraw
($x_1^{\prime\prime}$ in Figure 7a) leaves the drafted path, deeper redraws land in unknown grey
subtrees and require extra target passes.

**Capped HSD (Algorithm 2 of [1], Figure 7b) solves both issues in one move:** cap each prefix's
effective target weight at $\pi_t = R_t / M_t \le 1$, measuring each prefix relative to the highest
earlier joint peak $M_t = \max(R_0, R_1, \dots, R_t)$. Because $\pi_t \le 1$, scaling the target
inside $\text{Branch}(X_{1:t})$ by $\pi_t$ guarantees $\text{Excess} \ge \text{Deficit}$ at
every reachable prefix ($\sum_x q(x \mid X_{1:t}) = 1 \ge \pi_t = \sum_x \pi_t\, p(x \mid X_{1:t})$),
so no branch ever runs short of rejected mass and one redraw inside the known branch is always
enough.

<figure style="display: flex; flex-direction: column; align-items: center; text-align: center;">
  <img src="{{ '/assets/images/hsd_naive_tree.png' | relative_url }}"
       alt="Side-by-side comparison of Naive HSD versus Capped HSD on the same prefix tree after a backward scan rejects the drafted tail x'_{t-1} and x'_t and stops at x'_{t-2}. Left (a) Naive HSD (uncapped, needs extra passes): redrawing x''_1 inside the known branch still forces a 2nd redraw into the unknown grey subtree to complete length gamma. Right (b) Capped HSD (Algorithm 2, strictly 1 target pass): capping at pi_t = R_t / M_t <= 1 guarantees Excess >= Deficit at every prefix, so a single redraw from P_res* inside the known branch suffices and goes straight to the next decoding step without ever entering the grey subtree."
       style="width:100%; max-width:980px; height:auto;">
  <figcaption style="max-width: 840px; margin: 0.6em auto; text-align: left;">
    <b>Figure 7:</b> Naive HSD vs. Capped HSD. (a) Under uncapped Naive HSD, once the first redraw
    ($x_1^{\prime\prime}$) leaves the drafted path, completing length $\gamma$ hits unknown grey
    subtrees and requires extra target passes. (b) Capped HSD caps each prefix at
    $\pi_t = R_t / M_t \le 1$ so $\text{Excess} \ge \text{Deficit}$ everywhere: one redraw from
    $P_{\text{res}}^{\ast}$ inside the known branch suffices and advances directly to the next
    decoding step.
  </figcaption>
</figure>

Scanning backward from $t = \gamma$ down to $0$ (Figure 1b):

1. Compute the capped branch deficit $S_t$ and stop probability $h_t$:

$$
S_t = \sum_{x \in \mathcal{V}} \max\big(\pi_t\, p(x \mid X_{1:t}) - q(x \mid X_{1:t}),\ 0\big),
\qquad
h_t = \frac{\text{capped deficit}}{\text{capped excess}} = \frac{S_t}{S_t + 1 - \pi_t},
\qquad
h_\gamma = \pi_\gamma.
$$

2. Drop rejected tail tokens until the longest prefix $X_{1:\tau}$ passes (with probability
   $h_\tau$, or $\tau = 0$ if none passes). If $\tau = \gamma$, emit a bonus token from
   $p(\cdot \mid X_{1:\gamma})$; otherwise draw one single token $\tilde{x}_{\tau+1}$ from the
   capped branch deficit and move straight to the next decoding step:

$$
P_{\text{res}}^{\ast}(x \mid X_{1:\tau}) = \frac{\max\big(\pi_\tau\, p(x \mid X_{1:\tau}) - q(x \mid X_{1:\tau}),\ 0\big)}{S_\tau}.
$$

<details markdown="1">
<summary>Formal branch notation & telescoping lossless proof (Theorems 1–6 of [1])</summary>

In the notation of [1], write the capped prefix ratio $r^{\ast}(X_{1:t}) = R_t / M_{t-1}$ (so
$\pi_t = \min(1, r^{\ast}(X_{1:t}))$ and $r^{\ast}(X_{1:t}x) = \pi_t\, p(x \mid X_{1:t}) / q(x \mid X_{1:t})$),
and define the joint-space capped branch deficit and excess:

$$
D_{\text{Branch}}^{\ast}(p, q \mid X_{1:t}) = \sum_{x \in \mathcal{V}} \max\big(r^{\ast}(X_{1:t}x) - 1,\ 0\big)\, q(X_{1:t}x) = q(X_{1:t})\, S_t,
$$

$$
D_{\text{Branch}}^{\ast}(q, p \mid X_{1:t}) = \sum_{x \in \mathcal{V}} \max\big(1 - r^{\ast}(X_{1:t}x),\ 0\big)\, q(X_{1:t}x) = q(X_{1:t})\big(S_t + 1 - \pi_t\big).
$$

Their common factor $q(X_{1:t})$ cancels in both
$h_t = D_{\text{Branch}}^{\ast}(p, q \mid X_{1:t}) / D_{\text{Branch}}^{\ast}(q, p \mid X_{1:t}) = S_t / (S_t + 1 - \pi_t)$
and $P_{\text{res}}^{\ast}$. For losslessness (Theorem 6 of [1]), fix any sequence $Y = Y_{1:\gamma}$
with prefix ratios $R_t$ and running maxima $M_t$:

1. **Upward pass:** each child $Z = Y_{1:t}x$ passes up $(1 - R_{t+1}/M_{t+1})\, q(Z) = \max(1 - r^{\ast}(Z), 0)\, q(Z)$, so prefix $Y_{1:t}$ ($t < \gamma$) receives $D_{\text{Branch}}^{\ast}(q, p \mid Y_{1:t})$ from below.
2. **Stop & redraw:** stopping at $Y_{1:t}$ and redrawing $Y_{t+1}$ contributes $\max(r^{\ast}(Y_{1:t+1}) - 1, 0)\, q(Y_{1:t+1})\, p(Y_{t+2:\gamma} \mid Y_{1:t+1})$.
3. **Telescoping:** writing $k = t + 1$, this term is non-zero only at new record peaks ($R_k > M_{k-1} \implies M_k = R_k$), where it equals $p(Y)(1/M_{k-1} - 1/M_k)$. Adding full-draft acceptance $p(Y)/M_\gamma$ telescopes to:

$$
P(Y \text{ is produced}) = p(Y)\left[\frac{1}{M_\gamma} + \sum_{k=1}^{\gamma}\left(\frac{1}{M_{k-1}} - \frac{1}{M_k}\right)\right] = p(Y)\cdot\frac{1}{M_0} = p(Y). \quad \square
$$

</details>

**Equivalence with Block Verification and single-chain optimality.** Unrolling Sun et al.'s running
clamp $\pi_t = \min(1, \pi_{t-1} r_t)$ (with $\pi_0 = 1$) gives
$\pi_t = \min(1, r_t, r_{t-1} r_t, \dots, r_1 \cdots r_t) = R_t / M_t$ (Lemma 11 of [1]). Capped
HSD and Block Verification therefore produce the exact same acceptance probabilities $h_t$ and
residuals $P_{\text{res}}^{\ast}$ (verified to $4 \times 10^{-16}$ TV distance by exact
enumeration). Whenever the joint ratio hits a new peak above 1, $\pi_t$ resets to 1, matching Sun
et al.'s one-pass optimality ceiling (Theorem 2 of [3]) while dominating token-wise verification
prefix by prefix ($\prod_{i=1}^t \min(1, r_i) \le \pi_t$):

$$
\mathbb{E}[\tau]_{\text{HSD}} = \mathbb{E}[\tau]_{\text{block}} \ge \mathbb{E}[\tau]_{\text{token}}.
$$

<p style="margin-top: 1.8em; margin-bottom: 0.45em;">
  <b>Table 1: GSM8K draft from Figure 1 extended to length 10 (Section 5.4 of [1]).</b>
  Single-Draft HSD (equivalent to Block Verification) keeps <code>she worked 45</code> with
  probability <b>1.00</b> (4.00 draft tokens) vs. marginal token-wise <b>0.82</b> (3.26 draft
  tokens).
</p>

| | `she` | `work` | `ed` | `45` | `-` | `40` | `=` | `5` | `hours` | `of` |
|---|---|---|---|---|---|---|---|---|---|---|
| target $p$ | 0.72 | 1.00 | 1.00 | 1.00 | 0 | 0 | 0 | 1.00 | 0 | 0.50 |
| draft $q$ | 0.88 | 0.79 | 0.65 | 0.26 | 0.68 | 0.15 | 0.58 | 1.00 | 0.46 | 0.36 |
| joint ratio $R_t$ | 0.82 | 1.03 | 1.59 | 6.12 | 0 | 0 | 0 | 0 | 0 | 0 |
| clamp $\pi_t = R_t / M_t$ | 0.82 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| HSD / block $h_t$ | 0.12 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| marginal token-wise $h$ | 0.82 | 1 | 1 | 1 | 0 | 0 | 0 | 1 | 0 | 1 |

**Cost and gains.** Computing $S_t$ costs only $4\gamma|\mathcal{V}|$ FLOPs (~6.1M FLOPs on Qwen2.5
at $\gamma = 10$, under 0.5% of step latency [1]). Across Qwen2.5-14B / 32B / 72B drafted by
Qwen2.5-0.5B ($\gamma = 10$, $T_{\text{target}} = T_{\text{draft}} = 1$), lossless single-draft HSD
(equivalent to block verification) raises block efficiency by +3.1% and decoding speed by +3.1%
over token-wise verification (Table 2).

<p style="margin-top: 1.8em; margin-bottom: 0.45em;">
  <b>Table 2: Single-draft block efficiency (tokens/pass), marginal token-wise → joint Single-Draft
  HSD (equivalent to block verification).</b> Qwen2.5-0.5B draft, $\gamma = 10$,
  $T_{\text{target}} = T_{\text{draft}} = 1$ (Table 1 of [1]).
</p>

| Target model | GSM8K | HumanEval | CNN/DailyMail |
|---|---|---|---|
| Qwen2.5-14B | 5.99 → 6.13 (+2.3%) | 4.83 → 5.11 (+5.8%) | 2.39 → 2.50 (+4.6%) |
| Qwen2.5-32B | 6.14 → 6.26 (+2.0%) | 4.89 → 5.15 (+5.3%) | 2.36 → 2.42 (+2.5%) |
| Qwen2.5-72B | 6.44 → 6.53 (+1.4%) | 5.23 → 5.34 (+2.1%) | 2.35 → 2.39 (+1.7%) |

On Llama-3.1-8B-Instruct + EAGLE-3 single chains ($T_{\text{target}} = T_{\text{draft}} = 1$,
bs=1), the lead over marginal token-wise rejection sampling also grows steadily with draft length
$\gamma$: +4.0% at $\gamma = 5$ (`3.26 → 3.39`, +3% speed), +4.8% at $\gamma = 10$
(`3.65 → 3.83`), and +5.6% at $\gamma = 15$ (`3.71 → 3.92`).

And because HSD derives $P_{\text{res}}^{\ast}(\cdot \mid X_{1:\tau})$ as the exact uncovered
target distribution on $\text{Branch}(X_{1:\tau})$ rather than a 1D induction artifact, we do not
have to stop at one chain: we can hand that residual directly to another drafted branch in the same
target pass.

## Section 2: Multi-Draft and Draft-Tree Verification

Now move to multi-draft verification (Figure 2): drafting multiple candidates per position arranged
as independent drafts or a shared-prefix draft tree (as in EAGLE-3 [6]), following the same
Marginal → Joint progression.

### 2.1 Marginal verification on multiple drafts and trees: RRS and RRSw

The core idea of **Recursive Rejection Sampling (RRS)** [4, 5] is surprisingly simple. In
single-draft marginal verification (Section 1.1), when candidate $x^1$ is rejected, we resample
from the residual distribution $P_{\text{res}}$ and stop. **RRS simply treats that residual as the
new target distribution and runs single-draft rejection sampling again** on the next drafted
candidate $x^2$, repeating across candidates $x^1, x^2, \dots$ and drawing from the final residual
only if every candidate fails (Figure 8a).

Starting from $p^{(1)} = p$, candidate $i$ is accepted with probability
$\min\big(1,\, p^{(i)}(x^i) / q^{(i)}(x^i)\big)$; on rejection, the next target shrinks to the
remaining uncovered deficit $p^{(i+1)}(x) \propto \max\big(p^{(i)}(x) - q^{(i)}(x),\, 0\big)$.

- **With replacement ($q^{(i)} = q$, Yang et al. [4]):** later draws can repeat an already-rejected
  token, which has probability $0$ in $p^{(i+1)}$ and automatically fails.
- **Without replacement (RRSw, Jeon et al. [5]):** drawing via Gumbel top-$k$ renormalizes
  $q^{(i)}$ over untried tokens so every candidate is fresh; RRSw strictly accepts more and is the
  right marginal baseline for draft trees.

**Draft trees at $T_{\text{target}} > 0$ must also sample at $T_{\text{draft}} > 0$.** Standard
EAGLE-3 [6] builds its tree by deterministic top-$k$ ($q = 1$ on chosen branches), capping root
acceptance at $\sum_{i=1}^k p(x_i)$ where no lossless verifier can beat token-wise checks. On
identical unpruned 4×6 (84-node) EAGLE-3 trees (`Llama-3.1-8B-Instruct`, $T_{\text{target}} = 1$,
480 prompts × 2 seeds), switching from deterministic top-4 (`3.98` tok/step) to without-replacement
sampled trees ($T_{\text{draft}} = 1$) + RRSw (`4.37` tok/step) lifts accepted length by +10.0%
(+18.4% on MT-Bench, +13.5% on Natural Questions) and decoding speed by +11.1%.

### 2.2 Joint verification on multiple drafts and trees: Tree HSD

**Tree HSD** (Algorithm 3 of [1]; bottom panel of Figure 2) applies the same recursive trick to
joint single-draft verification. Instead of testing one token at a time, run single-draft HSD along
one branch spine down to a leaf; if it stops part-way at prefix $X_{1:\tau}$, treat its capped
branch stop residual
$P_{\text{res}}^{\ast}(\cdot \mid X_{1:\tau}) \propto \max(\pi_\tau p - q, 0)$ as the new target
at $X_{1:\tau}$ and run single-draft HSD again on the next untried sibling spine in the same target
pass (resetting the running joint ratio to $1$ at $X_{1:\tau}$). Independent chains rarely share
that exact prefix $X_{1:\tau}$, whereas sampled draft trees share prefixes by construction.

While RRSw walks a sampled tree node by node, Tree HSD walks it spine by spine (Figure 8):

1. **Run single-draft HSD on the leading spine:** From the current node (initially $x_0$), trace
   its first-child spine down to a leaf ($(c_1, a_1, d_1)$ in Figure 8b) and run single-draft HSD
   backward along it. If the full spine passes, accept every token on it with zero vocabulary scans
   and draw the bonus token from the leaf.
2. **Turn the stop residual into the new target:** If the backward scan stops part-way (accepting
   $c_1$ and rejecting $(a_1, d_1)$), commit the accepted prefix and replace the active target at
   $c_1$ with its capped stop residual $P_{\text{res}}^{\ast} \propto \max(\pi_{c_1} p - q, 0)$ (if
   even the first node on the spine fails, shrink the current node's residual just like RRSw).
3. **Re-run HSD on the next sibling spine:** Move to the stop node's next untried sibling ($a_2$
   under $q^{(2)}$) and run single-draft HSD on its spine $(a_2, e_1)$ in the same target pass,
   drawing a final residual token only when no untried siblings remain.

<figure style="display: flex; flex-direction: column; align-items: center; text-align: center;">
  <img src="{{ '/assets/images/sd_tree_hsd_walk.png' | relative_url }}"
       alt="Side-by-side comparison of Marginal Token-wise RRSw (node by node) and Joint Tree HSD (spine by spine) on the same sampled draft tree. Left (a) Marginal RRSw: Step 1 accepts c_1 via single-draft RS; Step 2 rejects a_1 (discarding d_1 below it); Step 3 treats residual P_res as the new target and re-runs RS on sibling a_2 -> e_1. Right (b) Joint Tree HSD: Step 1 runs single-draft HSD backward along the full first-child spine (c_1, a_1, d_1); Step 2 stops at c_1 and sets the branch stop residual P_res* as the new target at c_1; Step 3 re-runs HSD on sibling spine (a_2, e_1). Same recursive trick, lifted from single tokens to joint spines."
       style="width:100%; max-width:1000px; height:auto;">
  <figcaption style="max-width: 820px; margin: 0.6em auto; text-align: left;">
    <b>Figure 8:</b> The same recursive residual-as-new-target trick on a sampled draft tree,
    lifted from single tokens to joint spines. (a) Token-wise RRSw checks one node at a time: on
    rejecting $a_1$ (losing $d_1$), it sets residual $P_{\text{res}}$ as the new target and re-runs
    RS on sibling $a_2 \to e_1$. (b) Tree HSD runs single-draft HSD backward on spine
    $(c_1, a_1, d_1)$; on stopping at $c_1$, it sets the branch residual $P_{\text{res}}^{\ast}$ as
    the new target at $c_1$ and re-runs HSD on sibling spine $(a_2, e_1)$.
  </figcaption>
</figure>

**HSD [1] (Appendix I) pairs Tree HSD with two unbiased tree-construction rules that give it long
spines to amortize over:**

- **No score-based leaf pruning:** standard EAGLE-3 expands wide (`top-10`) and prunes leaves by
  their path scores down to 59 nodes, which works under deterministic top-$k$ checks but biases $q$
  if applied to drawn samples; lossless sampled trees therefore keep an unpruned `4×6` (84-node)
  expansion instead.
- **Reserve one first-child spine (`spines = 1`):** pure log-prob frontier ranking lets the root's
  first-child spine reach full depth in only ~43–47% of steps; reserving one slot per level for
  that leading spine raises full-depth spine coverage to 100% without biasing any draw distribution
  (verified to $4.7 \times 10^{-15}$ TV distance in
  [`tree-hsd/verify_sampled_tree_wor.py`](https://github.com/ZhouYuxuanYX/Hierarchical-Speculative-Decoding/blob/main/tree-hsd/verify_sampled_tree_wor.py)).

<p style="margin-top: 1.8em; margin-bottom: 0.45em;">
  <b>Table 3: Standalone PyTorch/Triton comparison on Llama-3.1-8B-Instruct + EAGLE-3 across the 6
  EAGLE tasks.</b> 480 prompts × 2 seeds, $T_{\text{target}} = 1$, bs=1 (Table A.5 of [1] +
  same-shape unpruned top-4 control). Dropping score-based pruning and narrowing top-10 to top-4
  lowers deterministic top-$k$ from <code>4.22</code> to <code>3.98</code>, yet switching that same
  unpruned 4×6 tree to sampled RRSw and Tree HSD more than recovers the gap and beats EAGLE-3's
  pruned top-10 tree by <b>+6.9%</b> tokens/step (<b>+9.0%</b> speed).
</p>

| Tree (Llama-3.1-8B-Instruct + EAGLE-3, $T_{\text{target}} = 1$, bs=1) | Verifier | Tokens / step | Speed vs. EAGLE-3 |
|---|---|---:|---:|
| EAGLE-3 default (top-10, pruned to 59 nodes) | marginal token-wise | 4.22 | — |
| Same-shape top-4, unpruned (4×6, 84 nodes) | marginal token-wise | 3.98 | −6.5% |
| Sampled, unpruned (4×6, 84 nodes) | marginal RRSw | 4.37 (+3.6%) | +6.0% |
| Hybrid (`spines = 1`, unpruned 84 nodes) | marginal RRSw | 4.38 (+3.8%) | +6.0% |
| **Hybrid (`spines = 1`, unpruned 84 nodes)** | **joint Tree HSD** | **4.51 (+6.9%)** | **+9.0%** |

Paired shadow draws on identical trees confirm Tree HSD keeps +0.5% to +3.3% more draft tokens than
RRSw across tasks (+0.5% on HumanEval up to +3.0% on Natural Questions), running +2.9% faster
end-to-end than RRSw and +9.0% faster than EAGLE-3's default top-$k$ tree.

## Section 3: Shipping in SGLang

Algorithms on paper only pay off once a serving engine runs the matching draft and verification
path end-to-end. Below we walk through the temperature prerequisite, the 2×2 SGLang PR map and
batched serving speedups, and three integration gotchas that frequently skew $T_{\text{target}} > 0$
benchmarks.

### 3.1 Match the draft temperature ($T_{\text{draft}} = T_{\text{target}}$)

Before comparing verifiers in production, **the draft temperature $T_{\text{draft}}$ must match the
target temperature $T_{\text{target}}$** to maximize overlap $\alpha = 1 - \text{TV}(p, q)$:

- When the target is **greedy ($T_{\text{target}} = 0$)**, $p$ is a one-hot point mass, so greedy
  drafting ($T_{\text{draft}} = 0$) is optimal; sampling the draft at $T_{\text{draft}} > 0$ wastes
  probability mass on non-argmax tokens.
- When the target **samples ($T_{\text{target}} > 0$)**, greedy drafting ($T_{\text{draft}} = 0$, as
  in SGLang's original EAGLE/MTP path) puts all mass on one token $\hat{x}$, capping acceptance at
  $p(\hat{x}) \le \max_x p(x)$ even for a perfect drafter. Matching
  $T_{\text{draft}} = T_{\text{target}}$ with rejection sampling restores full-support overlap,
  lifting acceptance to $1 - \text{TV}(p, q)$.

Following ECHO's 14-benchmark evaluation suite [7] ordered by target predictive entropy ($K = 7$,
concurrency 1), Figure 9 sweeps $T_{\text{target}} \times T_{\text{draft}}$ across three drafters
on the same target model: two causal drafters (ECHO [7] and a 1-layer 32K-vocab EAGLE-3 chain) and
a 5-layer semi-autoregressive drafter (DSpark [10]). Regardless of drafter architecture, the curves
flip cleanly between the two regimes and matching $T_{\text{draft}} = T_{\text{target}}$ wins on
all 14 tasks, lifting mean accepted length by roughly 23–35% (with the largest
$T_{\text{target}} = 1$ gains on high-entropy tasks such as SWE-bench and QA).

<figure style="display: flex; flex-direction: column; align-items: center; text-align: center;">
  <img src="{{ '/assets/images/sd_draft_temp_matching.png' | relative_url }}"
       alt="Two-panel plot across ECHO's 14-benchmark suite ordered by target predictive entropy for ECHO (causal, blue, K=7), EAGLE-3 (1-layer 32K chain, teal, K=7), and DSpark (5-layer semi-autoregressive, red, K=7). Left (a) Greedy target T_target=0: matched greedy draft T_draft=0 outperforms mismatched T_draft=1 on all 14 tasks for all three drafters (ECHO 4.48 vs 3.42, EAGLE-3 4.41 vs 3.40, DSpark 4.65 vs 3.76). Right (b) Sampled target T_target=1: the curves flip, and matched sampled draft T_draft=1 with rejection sampling outperforms mismatched greedy draft T_draft=0 on all 14 tasks (ECHO 3.72 vs 2.76, EAGLE-3 3.39 vs 2.66, DSpark 3.39 vs 2.77)."
       style="width:100%; max-width:1000px; height:auto;">
  <figcaption style="max-width: 820px; margin: 0.6em auto; text-align: left;">
    <b>Figure 9:</b> Target vs. draft temperature sweep across ECHO's 14-benchmark suite [7]
    ordered by target predictive entropy ($K = 7$, concurrency 1) for ECHO (causal, blue), EAGLE-3
    (1-layer 32K chain, teal), and DSpark [10] (5-layer semi-autoregressive, red). Matching
    $T_{\text{draft}} = T_{\text{target}}$ wins on every task in both regimes: (a) greedy drafting
    wins at $T_{\text{target}} = 0$; (b) sampled drafting with rejection sampling wins at
    $T_{\text{target}} = 1$.
  </figcaption>
</figure>

The same pattern holds on public EAGLE-3 chains in SGLang (Sections 3.2–3.3 below) and across
recent stochastic RL and serving stacks from Qwen [8], GLM [9], and DeepSeek [10], all of which
converge on matched $T_{\text{draft}} = T_{\text{target}} > 0$ rejection sampling. Notably,
Figure 9b also reveals a sharp discrepancy with the baseline numbers reported in [10]: under
matched $T_{\text{target}} = T_{\text{draft}} = 1$ rejection sampling on identical prompts, even a
1-layer cold-start EAGLE-3 chain (32K hot vocab, `topk = 1`) matches 5-layer full-vocab DSpark in
mean accepted length (`3.39` vs. `3.39`), while ECHO (`3.72`) pulls clearly ahead across open-ended
tasks [7]. Without auditing every detail of [10]'s pipeline we stop short of blaming a single bug,
yet the size of the gap strongly points to confounding asymmetries in those reported baseline
comparisons rather than drafter architecture alone (such as restricting EAGLE-3 to `topk = 1`
chains or mismatched engine and training setups; see Section 3.3).

### 3.2 SGLang PR map and batched serving speedup

<p style="margin-top: 1.4em; margin-bottom: 0.45em;">
  <b>Table 4: SGLang PR map covering all four cells of the 2×2 lossless $T_{\text{target}} > 0$
  verification grid.</b>
</p>

| 2×2 Verification Cell | SGLang PR | Status | What it unlocks |
|---|---|---|---|
| **Single-Draft Marginal** (Token-wise RS) | **[#26312](https://github.com/sgl-project/sglang/pull/26312)** (`liyucheng09`) | Merged | Adds `--speculative-use-rejection-sampling` for `topk = 1` MTP / EAGLE chains. |
| **Single-Draft Joint** (Block / Single HSD) | **[#42297](https://github.com/sgl-project/sglang/pull/42297)**, **[#43012](https://github.com/sgl-project/sglang/pull/43012)** (`maocheng23`) | Merged | Adds `--speculative-use-block-verification` for `topk = 1` EAGLE / NEXTN chains (`#42297`) and parallel **DFlash** drafters (`#43012`). |
| **Multi-Draft Marginal** (Tree RRSw) | **[#59809](https://github.com/sgl-project/sglang/pull/59809)** (`ZhouYuxuanYX`) | Open | Adds `topk > 1` without-replacement **sampled EAGLE draft trees** ($T_{\text{draft}} = T_{\text{target}}$) and RRSw verification. |
| **Multi-Draft Joint** (Tree HSD) | **[#59810](https://github.com/sgl-project/sglang/pull/59810)** (`ZhouYuxuanYX`) | Open | Stacked on `#59809`: enables **Tree HSD (Algorithm 3)** with unbiased spine reservation on sampled draft trees. |

To benchmark SGLang's public `Llama-3.1-8B-Instruct + EAGLE-3` serving path directly against
Table 3, Figure 10 uses EAGLE-3's standard 6-task suite [6] on a single GPU (`1× GPU, TP = 1`)
across `bs = 1` to `64` (CUDA Graphs, FlashInfer, 32K hot draft vocab; full 19-row breakdown in
Table 5). Real CUDA profiles show the Tree HSD verifier takes only 0.4%–1.3% of step GPU time on
Hopper and 1.0%–4.3% on Blackwell (`74–114 μs/step` at `bs = 1`), so this tiny extra verification
cost does not affect end-to-end speedup.

<figure style="display: flex; flex-direction: column; align-items: center; text-align: center;">
  <img src="{{ '/assets/images/sd_sglang_batched_serving.png' | relative_url }}"
       alt="Two-panel plot comparing three lossless topologies on a single GPU (TP=1) across per-GPU batch sizes bs=1 to 64: Narrow Tree HSD (red solid, k=2, N=15), Single Chain Block/HSD (blue dashed, k=1, N=6), and Wide Tree HSD (teal dash-dot, k=4, N=60). Left (a) 1x Hopper GPU (BF16, TP=1): Wide Tree leads at bs=1 (349 tok/s), Narrow Tree HSD leads across bs=4-8 (1,026 / 1,636 tok/s, up to +18% over chains) and matches chains at bs=16, and Single Chain takes over at bs=64 (5,511 BV / 6,350 RS tok/s). Right (b) 1x Blackwell GPU (FP8 target + BF16 draft, TP=1): 1.4x-2.2x faster overall, with Narrow Tree HSD winning from bs=1 (533 tok/s, 1.88 ms/tok) through bs=8 (2,613 tok/s), FP8 lifting bs=32 Narrow Tree by +35% to 6,952 tok/s, and Single Chain leading at bs=64 (11,702 tok/s)."
       style="width:100%; max-width:1040px; height:auto;">
  <figcaption style="max-width: 860px; margin: 0.6em auto; text-align: left;">
    <b>Figure 10:</b> End-to-end SGLang batched serving on a single GPU (<code>1× GPU,
    TP = 1</code>) over EAGLE-3's 6-task suite [6] (Llama-3.1-8B-Instruct + EAGLE-3,
    $T_{\text{target}} = 1.0$, <code>top_p = 1.0</code>, CUDA Graphs; total throughput equals
    per-request speed $\times$ <code>bs</code>). (a) 1× Hopper (BF16); (b) 1× Blackwell (FP8 target
    + BF16 draft; BF16 curves and all baselines are in Table 5).
  </figcaption>
</figure>

**Rule of thumb for topology selection** (determined by `N × bs` relative to the GPU's
compute-to-bandwidth ridge point):

- **Low-to-medium concurrency (`bs = 1–16` per GPU):** compact narrow trees (`k = 2, S = 4, N = 15`)
  with Tree HSD (`#59810`) are the sweet spot (`3.51` tok/pass with one fewer draft step than
  5-step chains), winning across `bs = 4–8` on Hopper (only `bs = 1` favors wide 60-node trees) and
  right from `bs = 1` on Blackwell.
- **Mid-batch with FP8 (`bs = 32` per GPU):** quantizing target weights to FP8 (BF16 draft head)
  doubles Tensor Core throughput and unblocks tree verification, lifting narrow Tree HSD by +35% to
  stay alongside single chains.
- **High concurrency (`bs = 64` per GPU):** once target verification turns compute-bound, 5-step
  single chains (`#26312` / `#42297`) take over.

These `bs` thresholds are per GPU (`TP = 1`): scaling out with DP multiplies the tree-friendly
cluster concurrency by the replica count, and sparse MoE models (especially with EP) stay
bandwidth-bound to much higher batch sizes since each expert sees only a small fraction of tokens,
whereas pure dense TP shards weights and FLOPs together and leaves the per-GPU crossover largely
unchanged.

<details markdown="1">
<summary>Full batched SGLang serving breakdown across Hopper (BF16) and Blackwell (BF16 & FP8) (Table 5)</summary>

<p style="margin-top: 1.1em; margin-bottom: 0.45em;">
  <b>Table 5: Warmed steady-state single-GPU (<code>1× GPU, TP = 1</code>) SGLang serving
  throughput (<code>tok/s</code>) and weighted mean accepted length.</b> <code>~70K</code>
  generated tokens per configuration across 6 balanced EAGLE tasks,
  <code>max_new_tokens = 256</code>, FlashInfer, CUDA Graphs, single-BOS chat format (Blackwell FP8
  quantizes target weights online via <code>--quantization fp8</code> while keeping the EAGLE-3
  draft head in BF16). On 85-node trees (<code>k = 4, S = 6, N = 85</code>, <code>bs = 64</code>)
  on Hopper, accepted length progresses <code>4.22 → 4.36 → 4.54</code>, reproducing Table 3 inside
  a full serving engine.
</p>

| GPU & precision | Topology & verifier ($T_{\text{target}} = 1.0$, `top_p = 1.0`) | Weighted `acc` | `bs=1` | `bs=4` | `bs=8` | `bs=16` | `bs=32` | `bs=64` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Hopper BF16** | `k=1, S=5, N=6` Chain Greedy ($T_{\text{draft}}=0$) | 2.93 | 265.9 | 832.9 | 1456.9 | 2482.6 | - | 4334.2 |
| **Hopper BF16** | `k=1, S=5, N=6` Chain RS ([#26312](https://github.com/sgl-project/sglang/pull/26312)) | 3.23 | 319.4 | 910.0 | 1473.4 | 2079.4 | - | **6349.5** |
| **Hopper BF16** | `k=1, S=5, N=6` Chain Block ([#42297](https://github.com/sgl-project/sglang/pull/42297)) | 3.26 | 315.6 | 870.0 | 1625.8 | **2763.8** | - | 5510.6 |
| **Hopper BF16** | `k=2, S=4, N=15` Narrow Target-only | 3.27 | 293.6 | 903.8 | 1218.7 | 2546.5 | - | 4141.3 |
| **Hopper BF16** | `k=2, S=4, N=15` Narrow RRSw ([#59809](https://github.com/sgl-project/sglang/pull/59809)) | 3.48 | 329.5 | 909.4 | 1577.9 | 2745.2 | - | 4934.1 |
| **Hopper BF16** | **`k=2, S=4, N=15` Narrow Tree HSD ([#59810](https://github.com/sgl-project/sglang/pull/59810))** | **3.51** | 336.2 | **1026.4** | **1636.1** | 2701.4 | - | 4159.3 |
| **Hopper BF16** | `k=4, S=5, N=60` Wide Target-only / RRSw / **Tree HSD** | 3.95 / 4.08 / **4.16** | 345.5 / 341.6 / **349.1** | 696.4 / 880.3 / 954.4 | 1117.0 / 1249.3 / 1294.1 | 1274.2 / 1384.0 / 1647.3 | - | 1802.9 / 1897.3 / 1860.5 |
| **Blackwell BF16** | `k=1, S=5, N=6` Chain Greedy ($T_{\text{draft}}=0$) | 2.91 | 402.4 | 1198.7 | 2070.3 | 2648.4 | 5899.0 | 6324.0 |
| **Blackwell BF16** | `k=1, S=5, N=6` Chain RS ([#26312](https://github.com/sgl-project/sglang/pull/26312)) | 3.25 | 489.0 | 1277.4 | 2387.8 | 4133.2 | **7043.2** | **10480.9** |
| **Blackwell BF16** | `k=1, S=5, N=6` Chain Block ([#42297](https://github.com/sgl-project/sglang/pull/42297)) | 3.35 | 476.2 | 1305.8 | 2262.2 | **4245.0** | 6573.4 | 10156.8 |
| **Blackwell BF16** | `k=2, S=4, N=15` Narrow Target-only | 3.22 | 473.2 | 1268.9 | 2298.9 | 3968.8 | 3292.7 | 6372.7 |
| **Blackwell BF16** | `k=2, S=4, N=15` Narrow RRSw ([#59809](https://github.com/sgl-project/sglang/pull/59809)) | 3.40 | 502.3 | 1264.5 | **2481.9** | 4079.9 | 5280.8 | 7937.8 |
| **Blackwell BF16** | **`k=2, S=4, N=15` Narrow Tree HSD ([#59810](https://github.com/sgl-project/sglang/pull/59810))** | **3.51** | **512.3** | **1459.2** | 2243.6 | 4098.9 | 5151.9 | 8104.8 |
| **Blackwell BF16** | `k=4, S=5, N=60` Wide Target-only / RRSw / **Tree HSD** | 3.97 / 4.09 / **4.16** | 504.6 / 507.3 / 475.8 | 1205.9 / 1270.4 / 1215.4 | 1352.3 / 1592.4 / 1991.9 | 2807.6 / 2576.3 / 2797.2 | 3261.2 / 3410.6 / 3381.7 | 2782.5 / 3670.0 / 3326.1 |
| **Blackwell FP8** | `k=1, S=5, N=6` Chain Greedy ($T_{\text{draft}}=0$) | 2.90 | 446.1 | 1309.7 | 1901.0 | 3937.7 | 6379.4 | 10714.9 |
| **Blackwell FP8** | `k=1, S=5, N=6` Chain RS ([#26312](https://github.com/sgl-project/sglang/pull/26312)) | 3.23 | 498.2 | 1360.0 | 2374.9 | 3557.6 | 6867.8 | 11510.3 |
| **Blackwell FP8** | `k=1, S=5, N=6` Chain Block ([#42297](https://github.com/sgl-project/sglang/pull/42297)) | 3.29 | 508.9 | 1376.4 | 1912.2 | **4910.0** | **7550.3** | **11701.5** |
| **Blackwell FP8** | **`k=2, S=4, N=15` Narrow Tree HSD ([#59810](https://github.com/sgl-project/sglang/pull/59810))** | **3.47** | **533.4** | **1541.4** | **2612.6** | 3501.1 | **6951.6** | 8588.0 |
| **Blackwell FP8** | **`k=4, S=5, N=60` Wide Tree HSD ([#59810](https://github.com/sgl-project/sglang/pull/59810))** | **4.12** | 527.0 | 1361.4 | 2035.4 | 2887.3 | 3849.9 | 3992.8 |

</details>

### 3.3 Three serving gotchas behind conflicting benchmarks

Three engine-level gaps frequently skew $T_{\text{target}} > 0$ benchmarks more than drafter choice:

1. **Hot-vocab (`d2t`) draft heads need verifier support
   ([#40893](https://github.com/sgl-project/sglang/pull/40893), `ZhouYuxuanYX`, merged).** On
   ~200K-vocab models, truncating the draft head to 32K–65K hot tokens pays off directly on
   SGLang's shared-KV standard EAGLE/MTP path bridged by `#40893`: in ECHO [7]
   ($T_{\text{target}} = 1, K = 7$), a 65K head lifts 10B-A1B speed by +3.7%–4.0% (retaining 98.5%
   accepted length; 32K reaches 2.11× on predictable tasks) and cuts 280B-A14B MoE round latency by
   5%–11% across `bs = 1–64`/rank at 64K context with no acceptance drop. Before `#40893`,
   reduced-vocab EAGLE-3 either crashed or silently fell back to greedy target-only verification,
   quietly losing 12.5%–30.5% accepted length.
2. **Mixed batches can leak $T_{\text{draft}} = 1$ onto greedy requests
   ([#47434](https://github.com/sgl-project/sglang/pull/47434), `vorapolsiloai`, open).** SGLang
   encodes greedy requests as `T = 1, top_k = 1`; under global RS, unguarded draft paths sample
   greedy rows at $T_{\text{draft}} = 1$ (taking the Figure 9(a) hit). `#47434` guards the standard
   prefill path; multi-layer paths still need the same `top_k == 1` check.
3. **Tree-native drafters forced onto single chains at $T_{\text{target}} > 0$
   ([#59809](https://github.com/sgl-project/sglang/pull/59809),
   [#59810](https://github.com/sgl-project/sglang/pull/59810)).** Until `#59809`–`#59810`, SGLang
   had no lossless sampled-tree path at $T_{\text{target}} > 0$, capping EAGLE-3 to `topk = 1`
   chains (`3.23–3.26` in Table 5 vs. `4.51` Tree HSD in Table 3).

Before trusting any $T_{\text{target}} > 0$ comparison, verify two things: matched draft
temperature (no silent `d2t` fallback or greedy leak) and the same verification class (chain vs.
sampled tree, marginal vs. joint).

## Reproducing Table 1 and exact equivalence

The script below reproduces Table 1 (marginal 3.26 vs. HSD/block 4.00 draft tokens) and checks
losslessness and Single-Draft HSD / Block Verification equivalence by exact enumeration on a small
vocabulary ($V = 4, \gamma = 3$); full sampled-tree checks live in
[`tree-hsd/verify_sampled_tree_wor.py`](https://github.com/ZhouYuxuanYX/Hierarchical-Speculative-Decoding/blob/main/tree-hsd/verify_sampled_tree_wor.py).

<details markdown="1">
<summary>Show the script (NumPy, about 70 lines)</summary>

```python
import itertools
import numpy as np

# 1. Table 1 (GSM8K §5.4): realized draft ratios r_t = p_t / q_t (4-decimal paper values)
r = np.array([0.8157, 1.2658, 1.5385, 3.8565, 0.0, 0.0, 0.0, 1.0, 0.0, 1.3889])
R = np.cumprod(r)                                       # cumulative joint ratios R_t
M = np.maximum.accumulate(np.concatenate([[1.0], R]))[1:]
pi_hsd = R / M                                          # HSD cap: R_t / M_t
pi_blk = np.empty_like(r)                               # Sun et al. 1D clamp: min(1, pi_{t-1} r_t)
cur = 1.0
for i, rt in enumerate(r):
    cur = min(1.0, cur * rt)
    pi_blk[i] = cur
assert np.allclose(pi_hsd, pi_blk, atol=1e-15)

# Forward marginal scan vs. backward HSD/block scan on this realized draft
p_keep_tok = np.cumprod(np.minimum(1.0, r))             # P(tau >= t | draft)
h_hsd = np.where(pi_hsd >= 1.0, 1.0, np.where(pi_hsd == 0.0, 0.0, 0.12))  # h_1=0.12 from Table 1
rem, e_hsd_draft, p_keep4_hsd = 1.0, 0.0, 0.0
for t in range(len(r), 0, -1):
    stop = rem * h_hsd[t - 1]
    e_hsd_draft += t * stop
    if t >= 4:
        p_keep4_hsd += stop
    rem *= 1.0 - h_hsd[t - 1]
print(f"Table 1 keep-4 prob:  marginal = {p_keep_tok[3]:.2f},  HSD/block = {p_keep4_hsd:.2f}")
print(f"Table 1 E[draft tok]: marginal = {p_keep_tok.sum():.2f},  HSD/block = {e_hsd_draft:.2f}")

# 2. Exact enumeration over all V^G sequences (V = 4, gamma = 3): losslessness & dominance
rng, V, G = np.random.default_rng(0), 4, 3
P = {s: rng.dirichlet(np.ones(V)) for L in range(G) for s in itertools.product(range(V), repeat=L)}
Q = {s: rng.dirichlet(np.ones(V)) for L in range(G) for s in itertools.product(range(V), repeat=L)}

def exact_eval(mode):
    emitted, etau = np.zeros(V ** G), 0.0
    idx_of = lambda y: sum(v * V ** (G - 1 - i) for i, v in enumerate(y))
    for seq in itertools.product(range(V), repeat=G):
        q_seq = float(np.prod([Q[seq[:t]][seq[t]] for t in range(G)]))
        rs = [P[seq[:t]][seq[t]] / Q[seq[:t]][seq[t]] for t in range(G)]
        if mode == "token":
            surv = 1.0
            for t in range(G):
                h = min(1.0, rs[t])
                res = np.maximum(P[seq[:t]] - Q[seq[:t]], 0.0)
                if res.sum() > 0:
                    res /= res.sum()
                    for x in range(V):
                        for tail in itertools.product(range(V), repeat=G - t - 1):
                            y = seq[:t] + (x,) + tail
                            p_t = float(np.prod([P[y[:k]][y[k]] for k in range(t + 1, G)]))
                            emitted[idx_of(y)] += q_seq * surv * (1.0 - h) * res[x] * p_t
                etau += q_seq * surv * (1.0 - h) * t
                surv *= h
            emitted[idx_of(seq)] += q_seq * surv
            etau += q_seq * surv * G
        else:
            pi = [1.0]
            for rt in rs:
                pi.append(min(1.0, pi[-1] * rt))
            rem = 1.0
            for t in range(G, -1, -1):
                if t == G:
                    h = pi[G]
                    emitted[idx_of(seq)] += q_seq * rem * h
                    etau += q_seq * rem * h * G
                else:
                    defi = np.maximum(pi[t] * P[seq[:t]] - Q[seq[:t]], 0.0)
                    S = defi.sum()
                    h = 1.0 if t == 0 else (S / (S + 1.0 - pi[t]) if S > 0 else 0.0)
                    if rem * h > 0 and S > 0:
                        res = defi / S
                        for x in range(V):
                            for tail in itertools.product(range(V), repeat=G - t - 1):
                                y = seq[:t] + (x,) + tail
                                p_t = float(np.prod([P[y[:k]][y[k]] for k in range(t + 1, G)]))
                                emitted[idx_of(y)] += q_seq * rem * h * res[x] * p_t
                    etau += q_seq * rem * h * t
                rem *= 1.0 - h
    p_true = np.array([np.prod([P[s[:t]][s[t]] for t in range(G)]) for s in itertools.product(range(V), repeat=G)])
    return 0.5 * np.abs(emitted - p_true).sum(), etau

tv_tok, e_tok = exact_eval("token")
tv_hsd, e_hsd = exact_eval("hsd")
print(f"Exact TV to p:        marginal = {tv_tok:.1e},  HSD/block = {tv_hsd:.1e}")
print(f"Exact E[tau] (V=4):   marginal = {e_tok:.4f},  HSD/block = {e_hsd:.4f} (+{100*(e_hsd/e_tok - 1):.2f}%)")
```

</details>

## Where lossless verification stops

Lossless verification sits inside hard mathematical ceilings:

- At **greedy decoding ($T_{\text{target}} = 0$)**, every cell of the 2×2 map collapses to exact
  token matching, and deterministic top-$k$ trees stay optimal.
- For **one sampled chain**, Block Verification (equivalent to Single-Draft HSD) is already
  provably optimal among one-pass lossless rules.
- On **sampled trees**, Tree HSD extends joint prefix verification across branching drafts at
  negligible verifier cost (~1% of step GPU time), yet any lossless verifier on a fixed draft budget
  remains bounded by the probability overlap between the draft and target distributions
  ($\text{TV}(p, q)$).

Once lossless verification approaches that overlap ceiling, pushing speedup further without
sacrificing exactness (as lossy verification rules do when distribution shift is tolerable) comes
down to drafter design and serving-side optimization: shrinking $\text{TV}(p, q)$ and draft cost
$c$ while keeping engine-level optimizations cleanly separated from drafter benchmarks.

### Scope and limitations

The end-to-end SGLang batched serving measurements (Figure 10, Table 5) evaluate a single 8B dense
target (`Llama-3.1-8B-Instruct` + EAGLE-3) on one GPU (`TP = 1`) at `max_new_tokens = 256` across
six EAGLE tasks; exact crossover batch sizes on larger sparse MoE targets under multi-GPU DP/EP or
long-context KV-cache loads remain to be measured end-to-end. SGLang PRs `#59809` and `#59810` are
currently open upstream, and the controlled DSpark comparison in Figure 9b reflects our own
14-benchmark sweep [7] rather than an end-to-end re-execution of [10]'s pipeline.

### A note on paper versions

All references to [1] are checked against [arXiv v3](https://arxiv.org/abs/2601.05724) and
[the updated repository](https://github.com/ZhouYuxuanYX/Hierarchical-Speculative-Decoding),
not the earlier arXiv v1/v2 versions.

- **Theorem 7.** Earlier versions wrote

  $$
  \mathbb{E}[\tau]_{\text{branch}} \ge \mathbb{E}[\tau]_{\text{block}} \ge \mathbb{E}[\tau]_{\text{token}};
  $$

  for a single draft the first inequality is an exact equality for every $\gamma$, which v3 states
  directly.
- **Single-draft and multi-draft tables.** In v1 and v2, the empirical tables ran an uncapped
  implementation ($\min(1, R_\gamma)$ instead of $\min(1, r^{\ast}(X_{1:\gamma}))$), which is
  lossy. Table 2 above reports exact lossless single-draft HSD, and the repository now defaults to
  lossless mode (keeping uncapped `--fast` as an opt-in lossy flag).
- **EAGLE-3 integration.** v2 applied HSD to deterministic top-$k$ trees, where no lossless verifier
  can beat token-wise verification in expectation; v3 replaces it with lossless Tree HSD on sampled
  EAGLE-3 trees with a reserved spine (Tables 3 and 5).
- **Section 5.4.** Entries 4 and 5 of $D_{\text{Branch}}^{\ast}(q, p)$ were swapped in v2, and the
  row labelled $r^{\ast}$ printed $\min(1, r^{\ast})$.

## References

To cite HSD, please cite the paper [1]:

```bibtex
@misc{zhou2026overcomingjointintractabilitylossless,
      title={Overcoming Joint Intractability with Lossless Hierarchical Speculative Decoding},
      author={Yuxuan Zhou and Fei Huang and Heng Li and Fengyi Wu and Tianyu Wang and Jianwei Zhang and Junyang Lin and Zhi-Qi Cheng},
      year={2026},
      eprint={2601.05724},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      note={ICLR 2026 (Oral)},
      url={https://arxiv.org/abs/2601.05724},
}
```

The 2×2 verification survey, draft-temperature sweep synthesis, and SGLang batched serving results
appear in this post; to cite them, cite the post as well:

```bibtex
@misc{zhou2026losslessverification,
      author       = {Zhou, Yuxuan},
      title        = {The Frontier of Lossless Verification in Speculative Decoding},
      howpublished = {Blog post},
      year         = {2026},
      month        = dec,
      url          = {https://zhouyuxuanyx.github.io/2026/12/28/speculative-decoding-lossless-verification.html},
}
```

[1] Zhou, Yuxuan, Fei Huang, Heng Li, Fengyi Wu, Tianyu Wang, Jianwei Zhang, Junyang Lin, and Zhi-Qi Cheng. *Overcoming Joint Intractability with Lossless Hierarchical Speculative Decoding.* International Conference on Learning Representations (ICLR), 2026, Oral. [ICLR Oral Page](https://iclr.cc/virtual/2026/oral/10010024) · [arXiv:2601.05724](https://arxiv.org/abs/2601.05724) · Code: [github.com/ZhouYuxuanYX/Hierarchical-Speculative-Decoding](https://github.com/ZhouYuxuanYX/Hierarchical-Speculative-Decoding)

[2] Leviathan, Yaniv, Matan Kalman, and Yossi Matias. *Fast Inference from Transformers via Speculative Decoding.* International Conference on Machine Learning (ICML), PMLR, 2023. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)

[3] Sun, Ziteng, Uri Mendlovic, Yaniv Leviathan, Asaf Aharoni, Ahmad Beirami, Jae Hun Ro, and Ananda Theertha Suresh. *Block Verification Accelerates Speculative Decoding.* 2024. [arXiv:2403.10444](https://arxiv.org/abs/2403.10444)

[4] Yang, Sen, Shujian Huang, Xinyu Dai, and Jiajun Chen. *Multi-Candidate Speculative Decoding.* 2024. [arXiv:2401.06706](https://arxiv.org/abs/2401.06706)

[5] Jeon, Wonseok, Mukul Gagrani, Raghavv Goel, Junyoung Park, Mingu Lee, and Christopher Lott. *Recursive Speculative Decoding: Accelerating LLM Inference via Sampling Without Replacement.* 2024. [arXiv:2402.14160](https://arxiv.org/abs/2402.14160)

[6] Li, Yuhui, Fangyun Wei, Chao Zhang, and Hongyang Zhang. *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test.* 2025. [arXiv:2503.01840](https://arxiv.org/abs/2503.01840)

[7] Zhou, Yuxuan, Junyuan Shang, Tianyu Wang, Chunrui Zheng, Zichang Liu, Wenbin Chang, Shuohuan Wang, and Dianhai Yu. *ECHO: Efficient Causal Self-Recursion Beyond Auxiliary Multi-Token Prediction.* 2026. [arXiv:2610.24766](https://arxiv.org/abs/2610.24766)

[8] Li, Yucheng, Huiqiang Jiang, Yang Xu, Jianxin Yang, Yi Zhang, et al. (Qwen Team). *Breaking Entropy Bounds: Accelerating RL Training via MTP with Rejection Sampling.* 2026. [arXiv:2606.12370](https://arxiv.org/abs/2606.12370)

[9] GLM Team. *GLM-5.2: Built for Long-Horizon Tasks.* Z.ai Blog, 2026. [z.ai/blog/glm-5.2](https://z.ai/blog/glm-5.2)

[10] Cheng, Xin, Xingkai Yu, Chenze Shao, Jiashi Li, Yunfan Xiong, et al. (DeepSeek-AI). *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation.* 2026. [arXiv:2607.05147](https://arxiv.org/abs/2607.05147)

<!-- MathJax for the equations of this post: the site theme (minima 2.5) does not load it -->
<script>
  window.MathJax = {
    tex: {
      inlineMath: [['$', '$'], ['\\(', '\\)']],
      displayMath: [['$$', '$$'], ['\\[', '\\]']],
      processEscapes: true
    },
    options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
  };
</script>
<script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>

<!-- Page views at the bottom right (vercount, a busuanzi-compatible counter); hidden until the count loads -->
<div><span id="vercount_container_page_pv" style="display: none; position: fixed; right: 14px; bottom: 12px; z-index: 20; font-size: 12px; color: #6b7280; background: rgba(255, 255, 255, 0.92); border: 1px solid #e5e7eb; border-radius: 4px; padding: 2px 8px;"><span id="vercount_value_page_pv"></span> views</span></div>
<script defer src="https://events.vercount.one/js"></script>
