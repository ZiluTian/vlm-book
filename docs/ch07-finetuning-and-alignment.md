# Chapter 7 — Fine-tuning and Alignment, Piece by Piece

> 🎯 **The one sentence:** SFT is masked next-token training on instruction data;
> LoRA/QLoRA make that cheap; DPO/GRPO then push the model's *distributions* toward
> preferred answers — with GRPO being the 2024–26 recipe that turned "thinking"
> models on (and now turns multimodal reasoning on).

## 7.1 SFT in one mechanism

Everything in SFT is §6.6: build sequences, mask all but the assistant spans,
cross-entropy. The only "new" engineering is **packing** — many short samples into
one long sequence to keep the GPU saturated:

```python
def pack(samples, max_len):
    # samples: list of (h, target) pairs, each already tokenized+masked
    seq, tgt = [], []
    for h, target in samples:
        if len(seq) + len(h) > max_len: break
        seq += list(h);  tgt += list(target)
        seq += [EOS];     tgt += [EOS]           # EOS between samples = boundary
    return seq[:max_len], tgt[:max_len]          # attend only within one sample
                                          # (segment-level attention mask — don't skip this)
```

Two failure modes: (1) forgetting the **segment attention mask** → samples attend to
each other and quality quietly rots; (2) EOS boundaries missing → the model learns
to run samples together. Both are data-pipeline bugs, not model bugs.

**Check:** why not just use a batch of short sequences instead of packing? →
*GPU utilization: short sequences waste the context budget; packing turns many
short tasks into few long ones (more work per kernel launch, better FLOPs/GPU-sec).*

## 7.2 LoRA: five lines of math

Freeze `W` [d×k]. Add a low-rank bypass `B·A` (B: [d×r], A: [r×k], r ≪ min(d,k)):

```python
def lora_linear(x, W, A, B, alpha, drop):
    r = A.shape[0]
    return x @ W.T + (alpha / r) * ((drop(x) @ A.T) @ B.T)
# trained: A (init N(0, 0.02²)), B (init 0)  →  delta = 0 at step 0 (safe start)
```

**The parameter arithmetic, done once and kept.** New params per adapted matrix =
`r·(d + k)` (the two factors) vs `d·k` for the full matrix. For a 7 B decoder with
`d = k = 4096` and `r = 128`, applied to `q, k, v, o` in all 32 layers:

```
per matrix:  128 · (4096 + 4096)      = 1,048,576 params
per layer:   4 matrices · 1,048,576   = 4,194,304
whole model: 32 layers · 4,194,304    = 134,217,728  ≈ 134 M  ≈ 1.9 % of 7 B
```

(That is the same number as Ch 12 §12.3 M5 — the book carries it consistently.)
Note the GQA caveat: with `n_kv_heads < n_heads`, the `k`/`v` projections have
narrower *output* widths, so their true count is `r·(d_in + d_out)` with the actual
widths, not the square `4096×4096` assumed above. Square is an upper bound.

**The memory arithmetic — what LoRA actually saves.** Training memory is dominated
by *model state*, which for full fine-tuning with Adam is ~16 bytes/param:

| | weights | gradients | Adam m+v (fp32) | model state |
|---|---|---|---|---|
| full FT (7 B) | 14 GB (bf16) | 14 GB (bf16) | 56 GB (fp32) | **~84 GB** |
| LoRA (7 B base + 134 M adapter) | 14 GB (frozen bf16) | 0.27 GB (bf16) | 1.07 GB (fp32, adapter only) | **~15.3 GB** |

The frozen base still needs its 14 GB of weights in memory — LoRA does **not**
shrink that. What it shrinks is gradients + optimizer state, because those exist
only for the 134 M trainable params, not the 7 B. That is why LoRA is a *training*
technique (§7.3's "merge at deploy") and why QLoRA (§7.4) exists: to attack the
14 GB that remains.

- Applied to q,k,v,o (and often gate/up/down) of selected layers.
- **Merge at deploy:** `W ← W + (α/r)·B·A` → zero inference overhead. This is the
  line that makes LoRA a *training* technique, not a *serving* one.

**Check:** why initialize B to zero? → *the adapter starts as the identity: day-0
model == base model; no capability cliff before training kicks in.*

## 7.3 LoRA in practice (the knobs that matter)

- **Rank:** 16–64 for narrow skills; 128–1024 when you're really reshaping behavior.
  (Yes, "large-rank LoRA" is a real thing — don't cargo-cult r=8.)
- **Where:** attention projections minimum; +FFN for bigger behavior shifts.
- **α (scaling):** usually α = 2·r; it's a learning-rate-like knob on the adapter.
- **When full-FT wins:** you have compute + your data is huge + you want max
  quality. LoRA wins on memory, speed, and *keeping many adapters* (one base,
  N LoRAs for N domains — hot-swappable at serving time).

### Worked example: what LoRA saves, and what it doesn't

**Why:** fewer trainable parameters do not guarantee a long multimodal batch
fits. The frozen backbone still runs, and gradients must pass through it to the
adapters and any trainable projector.

**What:** assume 7B parameters, BF16 weights and gradients, FP32 Adam moments,
and no FP32 master weights. Full fine-tuning needs `7B × (2 + 2 + 8) = 84 GB`
for model state before activations and temporary buffers. With 20M adapter
parameters, LoRA instead needs `14 GB + 20M × 12 bytes ≈ 14.24 GB` under the
same assumptions. If you double the number of image tokens, those model-state
numbers stay the same, but saved activations and attention work still grow.

**How:** count the parameters that actually require gradients, including the
connector, and profile peak allocation on a batch near your real token cap.
If peak usage grows mainly with image and text sequence length, try activation
checkpointing or a smaller microbatch before reducing LoRA rank. If the frozen
weights dominate even on short batches, quantizing or sharding the backbone
addresses a different part of the budget. Compare task accuracy and text-only
regressions at equal data exposure before choosing a configuration.

## 7.4 QLoRA: quantize the base, train the adapter

```
base W  ──► frozen 4-bit NF4 weights, dequantized in blocks for compute
adapter ──► trainable LoRA branch operating on higher-precision activations
memory  ──► 65B fine-tuning demonstrated on one 48 GB GPU in the QLoRA paper
```

The base is frozen at 4-bit; only the bf16 adapter trains. Quality ≈ full-FT for
many SFT tasks at a fraction of the memory. **Why 4-bit doesn't collapse — NF4.**
Weights are approximately normal-distributed, so a *uniform* 4-bit grid wastes
levels on the tails and under-resolves the dense middle. NF4 (NormalFloat4) places
its 16 quantization levels at the **quantiles of a normal distribution** — more
levels where the weights actually are. That single choice is most of the reason
4-bit works without a quality collapse; it is not magic, it is matched quantization.

Two more pieces the paper adds (name them, don't oversell them):
- **Double quantization:** the per-block scale factors are themselves quantized
  (4-bit → 8-bit), saving ~a MB per billion params of scale storage.
- **Paged optimizers:** Adam moments are offloaded to CPU RAM when a memory spike
  hits, so training survives transient OOM instead of crashing.

**The memory budget, concretely.** A 65 B base at 4 bits is `65e9 × 0.5 B ≈ 32.5 GB`
of frozen weights — that alone nearly fills a 48 GB card. The remaining ~15 GB
must hold the bf16 adapter, activations, and the (paged) optimizer state for the
adapter only. That is why "65 B on one 48 GB GPU" is true but tight: it is the
*weights* that dominate, and QLoRA's job is to shrink them enough that the rest
fits. 4 bits per base parameter alone is **not** a peak-training-memory estimate.

**Check:** where does QLoRA's quality actually come from, given 4-bit weights?
→ *the gradients never touch the base — only the bf16 adapter is optimized;
quantization noise is static and small enough that a good adapter compensates.*

## 7.5 The recipe table (what moves, what doesn't)

| Stage | ViT | Connector | LLM | Typical data |
|---|---|---|---|---|
| pretrain-alignment (LLaVA s1) | frozen | **train** | frozen | image–caption pairs |
| instruction tuning (s2) | frozen | **train** | **train** (FT or LoRA) | instruction/chat |
| domain SFT (your AV data) | frozen (or light FT) | **train** | LoRA/FT | your (image, text) tasks |
| RL (DPO/GRPO) | frozen | frozen | **train** (policy) | prompts + reward/verifier |

The pattern: **the newer the component, the more you're allowed to move it**;
the older, the more you protect it.

**Check:** why is it dangerous to full-FT the ViT during RL? → *the visual features
drift while the reward model (often built on the same features) judges the model —
a moving ruler. Keep the perception side fixed during alignment.*

## 7.6 Learning rates and epochs — the silent killers

- Full-FT LLM: 5e-6–2e-5. LoRA: 1e-4–3e-4. ViT (if touched at all): ≤1e-5.
- 1–3 epochs for SFT. Past that you're usually *memorizing* the instruction set,
  not learning it — and memorization shows up as: worse generalization, more
  repetition, style collapse ("As an AI…").
- Watch **text-only eval** every epoch. The first drop is your overfit alarm.

**Check:** SFT val loss is falling but text-only bench is dropping — diagnosis?
→ *overfitting to the (probably synthetic) SFT distribution; stop, lower LR,
mix in base-style data, or switch to LoRA with fewer steps.*

## 7.7 RLHF: reward model + PPO (the 60-second version)

```
1. Collect: for a prompt, sample K model answers
2. Humans rank them  (or a strong LLM does)
3. Train RM: score(prompt, answer)  →  binary ranking loss over pairs
4. PPO: maximize  E[RM(x,y)]  −  β·KL(π ‖ π_ref)
   policy = the LLM;  π_ref = the SFT model (KL keeps it from drifting)
```

PPO works and was the original recipe (InstructGPT), but: four models in memory
(policy, ref, RM, critic), reward hacking is common, and it's hyperparameter hell.
Which is why the field moved to DPO and then GRPO — next two sections.

**Check:** what does the KL term *buy*? → *it bounds how far the policy can wander
from SFT: you're shaping a distribution, not inventing a new one. Remove it and
the policy chases the RM's blind spots until the text rots.*

## 7.8 DPO: RLHF without the RL

DPO rewrites the PPO objective in closed form. Here is the algebra the book's
earlier drafts skipped — it is four lines and it is *the* interview answer.

**Start from KL-regularized RLHF:**

```
max_π  E_{y~π}[ r(x, y) ]  −  β · KL( π ‖ π_ref )
```

This has a known optimum — a Gibbs/posterior form:

```
π*(y | x)  =  (1 / Z(x)) · π_ref(y | x) · exp( r(x, y) / β )
```

**Invert it for the reward.** Take logs and solve for `r`:

```
r(x, y)  =  β · log[ π*(y|x) / π_ref(y|x) ]  +  β · log Z(x)
```

**Substitute into Bradley-Terry.** The preference model says
`p(y_w ≻ y_l | x) = σ( r(x,y_w) − r(x,y_l) )`. The `β·log Z(x)` term is identical
for both completions and **cancels in the difference** — that is the whole trick,
because the intractable partition function never has to be computed:

```
r(x,y_w) − r(x,y_l)  =  β · [ (log π*(y_w|x) − log π_ref(y_w|x))
                            − (log π*(y_l|x) − log π_ref(y_l|x)) ]
```

**The loss.** Replace `π*` with the policy being trained and minimize negative
log-likelihood of the observed preference:

```python
def dpo_loss(policy, ref, x, y_win, y_lose, beta=0.1):
    # x: prompt; y_win / y_lose: preferred / dispreferred completions
    lp_w = log_softmax_x(policy(x), y_win)    # log-prob of the whole answer
    lr_w = log_softmax_x(ref(x), y_win)
    lp_l = log_softmax_x(policy(x), y_lose)
    lr_l = log_softmax_x(ref(x), y_lose)
    return -log_sigmoid(beta * ((lp_w - lr_w) - (lp_l - lr_l)))
```

Read it: "raise the *relative* (vs ref) log-prob of the winner, lower the loser's."
No sampling loop, no RM, no critic — two forward passes, stable, good-enough.
Cost: you inherit the preference data's quality; garbage pairs → garbage alignment.

**Why β is the KL term in disguise.** `β` is exactly the KL coefficient from the
original objective. Small β → the policy is free to move far from `π_ref` (aggressive
alignment, more reward-hacking risk); large β → it stays anchored (conservative).
And the `ref` model is not optional: if `π = π_ref`, both brackets are zero, the
sigmoid input is zero, and the gradient vanishes — `ref` is what makes "the policy
moved relative to where it started" measurable. Without it, the model could satisfy
"win > lose" by collapsing *both* to high-probability junk.

**Check:** why keep the `ref` model in the loss at all? → *it's the KL term in
disguise: without it the model can satisfy "win > lose" by collapsing both to
high-prob junk. ref anchors the distribution.*

## 7.9 GRPO: the R1 recipe (group-relative, no critic)

The DeepSeek-R1 move: **you don't need a learned reward or a critic if your reward
is verifiable** (math answer correct? format valid? tool call succeeded?). Sample a
*group* of G answers per prompt, score each, use within-group ranking as the
advantage:

```python
def grpo_step(policy, ref, prompt, reward_fn, G=8, beta=0.001):
    ys = [sample(policy, prompt) for _ in range(G)]
    R  = [reward_fn(prompt, y) for y in ys]            # e.g. 1.0/0.0 + format bonus
    adv = (tensor(R) - mean(R)) / std(R + 1e-8)        # group-relative advantage
    loss = 0
    for y, a in zip(ys, adv):
        ratio = exp(logp(policy, y) - logp(ref, y))     # per-token, summed
        loss -= a * ratio
        loss += beta * kl(policy, ref)                  # keep the anchor
    return loss / G
```

**What "group-relative advantage" actually computes.** PPO estimates an advantage
`A(y) = R(y) − V(x)` with a learned value network `V` (the critic). GRPO deletes
`V` and estimates the baseline *from the group itself*: the mean reward of the G
samples for the *same* prompt. So `adv[i] = (R_i − mean(R)) / std(R)` says "how much
better is this answer than the *average answer the model itself produces for this
question*." Two consequences worth saying out loud:

1. **The baseline is per-prompt, not global.** A hard prompt where every sample
   scores 0.2 and an easy prompt where every sample scores 0.9 are normalized
   separately, so the advantage is scale-free across prompts — the model isn't
   biased toward "easy" prompts that happen to have higher raw reward.
2. **The same advantage is applied to every token in the answer.** There is no
   per-token credit assignment; a correct 200-token reasoning chain gets one scalar.
   That is the simplification that removes the critic — and the price is blunter
   credit than PPO's per-token `A`.

**The failure mode the `1e-8` is hiding.** If all G samples score identically
(`std(R) = 0`), every `adv` is 0 and the group contributes **zero gradient**. So a
prompt the model *always* gets right, or *always* gets wrong, teaches it nothing —
GRPO only learns from prompts where the model's success is *variable*. This is why
GRPO curricula mix difficulty: you need prompts at the model's edge. It is also why
reward variance, not reward mean, is the thing to monitor during training.

Why it won: one less model (no critic), no learned RM (the *verifier* is the
reward — a unit test for the answer), and the group normalization makes the
advantage scale-free across prompts. This is how "reasoning" became a *trainable
behavior*: reward correct *process+outcome* → the model learns to show work.
Same machinery, now pointed at *visual* verifiers, is what multimodal reasoning
models (Ch 8 §8.4) are built from.

**Check:** what's the failure mode of verifiable-reward RL? → *rewards that are
cheap to game: format gaming, degenerate-but-correct answers, and (in vision)
reward hacking when the verifier sees what the model can't. Verifier and policy
must be matched in perception.*

## 7.10 Alignment for multimodal (where it's still young)

- **Grounding:** reward answers that point to the right region (boxes in output →
  IoU verifier → GRPO-style loop). This is the visual analog of the math verifier.
- **Hallucination reduction:** penalize objects not present (POPE-style pairs as
  preference data; "the image has X" vs "it does not" — Ch 11).
- **Interleaved reasoning:** the model emits `<think>` text, then *tool calls*
  (crop, zoom, OCR), then more thinking — trained with GRPO on verifiable tasks.
  The VLM becomes an agent that inspects its own image. (Ch 8 §8.4.)

**Check:** why is multimodal RL harder than text RL? → *the verifier is the hard
part: "correct" in vision needs perception (boxes, OCR, video consistency) that
itself can be wrong. In text, a unit test settles it.*

## 7.11 ❓ Interview

**Q: LoRA math, on the whiteboard.** — §7.1–7.2: W + (α/r)BA, r ≪ d, B init 0,
merge at deploy. Then give the *number*: r=128 on q,k,v,o of a 7 B (d=k=4096, 32
layers) is `4·32·128·8192 ≈ 134 M ≈ 1.9 %`. Then say which matrices you'd apply it
to, and that GQA makes k/v narrower than the square upper bound.

**Q: Full FT vs LoRA vs QLoRA — how do you choose?**
— Compute × data × goal. Max quality + big data + compute: full FT. One-off domain
adaptation: LoRA. 70B-class on one GPU: QLoRA. Many domains, one base: LoRA zoo.
Always: freeze the ViT unless you have a reason (§7.5). Add the memory reason:
full FT of 7 B is ~84 GB of model state; LoRA cuts gradients+optimizer to the
adapter (~15 GB total); QLoRA attacks the frozen 14 GB itself via NF4 (§7.4).

**Q: DPO vs PPO — when would you still use PPO?**
— When you have *online* signal PPO can use that DPO can't express: a reward model
  over live user behavior, or you need to sample *new* behavior (DPO only reshapes
  pairs you already have). Otherwise DPO/GRPO: simpler, cheaper, stable.

**Q: Derive DPO from RLHF.** — §7.8, four beats: (1) the KL-regularized objective
has Gibbs optimum `π* ∝ π_ref·exp(r/β)`; (2) invert for `r = β·log(π*/π_ref) +
β·logZ`; (3) plug into Bradley-Terry — `logZ` cancels in the difference; (4) the
loss is `−log σ(β·[(logπ_w − logπ_ref_w) − (logπ_l − logπ_ref_l)])`. Punchline:
the intractable partition function never gets computed, and `ref` *is* the KL term.

**Q: GRPO in one breath, and its prerequisite?**
— Sample a group per prompt, score with a *verifier*, rank within group as the
advantage (`(R − mean)/std`), train with ratio + KL anchor; no critic, no learned
RM. Prerequisite: a reward you can compute programmatically (answer-correct,
format-valid, IoU, tool-success).

**Q: When does GRPO teach a model *nothing*?**
— When every sample in a group scores the same: `std(R) = 0` → every advantage is
zero → zero gradient (§7.9). Always-right and always-wrong prompts are invisible
to GRPO, so it only learns from prompts at the model's edge — which is why the
curriculum must mix difficulty and why you monitor reward *variance*, not mean.

**Q: How would you fine-tune a 7B VLM on 50k AV (image, caption+QA) pairs, 4×H100?**
— ViT frozen; connector full-train; LLM LoRA r=128–256 (attention+FFN) @ ~1e-4;
  pack to 8k context; 2 epochs; eval: your private holdout *and* a text-only bench
  every epoch (regression alarm); then DPO/GRPO pass if you have a verifier
  (e.g., "does the answer match the ground-truth event label?").
