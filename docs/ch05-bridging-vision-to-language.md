# Chapter 5 — The Connector: Where Vision Meets Language

> 🎯 **The one sentence:** the connector maps P image features into the LLM's
> embedding space at a chosen token budget — linear/MLP keeps them all, Q-Former
> compresses them to a fixed few, pooling trades detail for context room.
> It's the cheapest component and the most consequential design choice.

## 5.1 The mismatch, stated plainly

After the ViT you have `P` vectors in *its* space, width `D_v` (e.g. 1024).
The LLM expects tokens in *its* space, width `D` (e.g. 3584), and it has a limited
context. Three sub-problems in one:

1. **Space mismatch** — `D_v ≠ D`, and the two spaces have no shared geometry yet.
2. **Budget** — `P` may be 576–4096; the LLM's context is expensive (KV memory!).
3. **Timing** — the ViT and the LLM were trained separately; something has to learn
   the translation *without breaking the LLM*.

Every connector design is an answer to these three. That's the whole chapter.

**Check:** which sub-problem makes the connector trainable-small while the LLM
stays frozen? → *#3 — the bridge is the only newly-trained part (usually).*

## 5.2 Option 1 — one linear layer

```python
v = feat @ W.T + b          # feat: [P, D_v], W: [D, D_v] → v: [P, D]
# LLaVA-1.5 numbers: D_v = 1024 (CLIP ViT-L), D = 4096 (Vicuna-7B)
# W: [4096, 1024] → 4,194,304 weights; + b: [4096] → 4,198,400 params ≈ 4.2 M
```

Original LLaVA used a learned linear projection. Count it against the rest of the
stack: the ViT-L encoder is ~0.3 B params and the 7 B decoder is ~6.7 B, so the
**entire bridge is ~0.06 % of the model.** That number is the whole argument —
a component this small cannot be where the capability lives, so it must be doing
something *structural* (changing the geometry of the features), not something
*representational* (adding knowledge).

**Why a bare linear map is enough.** Three reasons, in order of importance:

1. **It is a change of basis, not a compression.** `W` has shape `[4096, 1024]`,
   so its rank is at most 1024 — but the input only *has* 1024 dimensions. Nothing
   is thrown away: the map is injective on the span of the features. The ViT's
   576 × 1024 features enter the sequence at full rank; the linear layer just
   re-expresses them in the decoder's coordinate system.
2. **The decoder is the deep part.** 32 transformer layers of attention and FFN
   can learn to *use* an almost-arbitrary linear reparameterization of their input.
   The bridge only has to make the features *legible* (right scale, right rough
   direction); the LLM does the rest. This is why "thin bridge + fat frozen LLM"
   trains at all.
3. **Gradient flow is the real job (§5.1 #3).** The bridge is the only newly
   trained path between two pre-trained spaces; a linear map gives it a clean,
   well-conditioned gradient (no saturation, no dead units) so stage 1 converges
   in hours, not days.

A fixed multiplier is not part of the recipe. If you suspect a scale problem,
compare the RMS norm of the projected features against the RMS norm of the text
embedding table — if the vision tokens enter the residual stream an order of
magnitude larger or smaller than text tokens, the decoder's first LayerNorm will
spend its capacity undoing that. Test whether fixing the scale actually changes
grounding quality before believing it.

**Check:** does matching the LLM's width make the projected tokens meaningful to
it? → *no; width makes concatenation legal. Training makes the vectors useful.*

## 5.3 Option 2 — MLP projector (LLaVA-1.5, most open models)

```python
v = gelu(feat @ W1.T + b1) @ W2.T + b2   # [P, D_v] → [P, D] → [P, D]
# LLaVA-1.5 (official builder, mlp2x_gelu): D_v = 1024, D = 4096
#   W1: [4096, 1024] + b1: [4096]  →  4,198,400 params
#   W2: [4096, 4096] + b2: [4096]  → 16,781,312 params
#   total ≈ 20.98 M  (~21 M), still < 0.4 % of the 7 B stack
```

A nonlinearity in the bridge. Marginally better alignment, still token-preserving
(`P` in, `P` out). This avoids a spatial token-count bottleneck, but preserving
the count does not guarantee that the projection preserves every feature.

What the second layer actually buys: the first linear + GELU can only produce
features in a *convex-ish* recombination of the ViT's directions; the second
linear lets the bridge compose those into directions the text embedding table
never occupies. Empirically the gain over the linear projector is small but
consistent — the honest interview line is *"MLP beats linear by a little; the
biggest single win in LLaVA-1.5 was actually the 336 px encoder and the 665 k
instruction mix, not the projector."* Name the trade you're making rather than
overselling the component.

**Check:** P in → P out. What does that imply for the token budget? → *nothing is
reclaimed; budget management must happen upstream (resolution, pooling) or
downstream (pruning — Ch 8).*

## 5.4 Option 3 — Q-Former: learned queries do the projection (BLIP-2)

Instead of projecting *every* image feature, learn a fixed set of `Q` query vectors
(= 32) that **attend to** the image features and summarize them:

```python
class QFormer:
    def __init__(self, Q=32, D=768):
        self.queries = param([Q, D])        # learned, image-agnostic
        # BLIP-2 init: a BERT-base text encoder — 12 layers, D=768,
        # 12 heads (head_dim 64), FFN width 3072. The queries are 32 extra
        # "word" rows prepended to that encoder's input.

    def forward(self, feat):                # feat: [P, D_v] from ViT
        q = self.queries
        for blk in cross_attn_blocks:       # ~12 layers (BLIP-2 uses all 12)
            # self-attn among the 32 queries:      [32, 768]
            # cross-attn: queries read the image:  Q reads K,V = feat
            q = self_attn(q) + cross_attn(q, K=feat, V=feat)
            q = q + ffn(q)
        return q                            # [32, D]  ← always 32 tokens
```

**Parameter count (the number that makes the trade-off concrete).** Per layer:
self-attn `4·768² ≈ 2.36 M`, cross-attn another `4·768² ≈ 2.36 M`, FFN
`2·768·3072 ≈ 4.72 M` → ~9.4 M/layer × 12 ≈ **113 M**, plus the 32 query rows
(24 k) and the two output projections. BLIP-2 reports the Q-Former at **~0.19 B
trainable params** in stage 1 — about **half** the ViT's 0.3 B, and ~3 % of the
frozen 175 B OPT it later talks to. So the Q-Former is *not* a thin bridge; it is
a small transformer of its own. That is the price of the fixed 32-token budget.

This is BEVFormer in disguise: a fixed set of *queries* distilled from a variable
feature map. (🔗 BEV bridge: you literally built this — BEV queries attending to
camera features, except here the "BEV grid" is a flat bag of 32.)

**What the 32 queries can and cannot carry — the capacity argument.** Each query
is a 768-dim vector; 32 of them are 24,576 numbers. That is *not* the limit — the
limit is **what the queries are optimized to preserve.** Q-Former is trained with
image-text contrastive and matching objectives (Ch 3): those reward *semantic
summary*, not *exact transcription*. A 7-character plate is a high-entropy string
that must survive bit-for-bit; a contrastive objective never asks the queries to
keep it. Mean-pooling 4 patches into 1 token (§5.7) at least keeps a *linear*
record of all four; the resampler keeps a *learned, lossy, answer-agnostic*
summary. Different failure modes — which is why §5.5's "what it costs" is the
part to remember, not the 18× compression ratio.

**Check:** why can't you just train the 32 queries harder to read the plate? →
*you can train them, but the objective is the constraint: contrastive/matching
losses don't reward character-exact retention, so more training sharpens the
summary, not the transcription. Change the objective (add an OCR/generation loss)
or change the budget (more queries / no resampler).*

## 5.5 What Q-Former buys, what it costs

**Buys:**
- **Fixed, tiny token count** (32) regardless of image size → LLM context is cheap
  and predictable. At the running 128 KiB/token, that is **4 MiB of decoder KV per
  image** — vs 72 MiB for the 576-token projector path. Predictability is the real
  win: a serving fleet can size its KV budget from the *image count*, not the
  image content. Great when the LLM is small or context is precious.
- **A training scaffold:** BLIP-2 trains the Q-Former against a frozen vision
  encoder with image-text contrastive, matching, and generation objectives. In
  stage 2 it connects the queries to a frozen LLM and trains the bridge with a
  language generation objective. The three objectives are the mechanism: contrastive
  aligns the summary with the caption, matching forces the queries to discriminate
  the right image, generation makes the 32 tokens *decodable* by the LLM. Remove
  the generation objective and the tokens align but the LLM cannot read them.

**Costs:**
- **Bottleneck:** 576 → 32 is an 18× squeeze, and (per §5.4) a *semantic* one. Fine
  detail (text in images, small objects, counting) gets lost — the queries can't
  keep it, because nothing in the training objective asked them to.
- The fixed count ignores how much detail an image actually needs: a blank sky and
  a dense street sign both pay 32 tokens, so the budget is *uniform where the
  information is not.*
- **~0.19 B extra params and a second transformer's worth of prefill compute** the
  projector doesn't pay (§5.4). "Fewer tokens" is not "cheaper encoder."

**Check:** for "what's the license plate number," which connector wins? →
*token-preserving (linear/MLP at high res) — 32 queries cannot reliably carry
a 7-character string. For "describe the scene," Q-Former's summary is plenty.*

## 5.6 Option 4 — Perceiver resampler (Flamingo)

Same query-attention idea as Q-Former, different layout: the resampler is a
Perceiver (cross-attention over a large feature set → fixed latent size), and the
LLM itself is frozen with **cross-attention layers injected** between its blocks
(visual tokens attend into the LLM at multiple depths, not just at the front).

One-liner distinction: *Q-Former compresses once, up front; Flamingo injects
compressed visual latents repeatedly through the LLM's depth.* Both answer "budget"
with "fewer, deeper-read tokens."

**Check:** why inject at multiple depths instead of once at the input? → *early
LLM layers are doing token-local/linguistic work; mid-late layers do global
composition — feeding vision at several depths gives each stage a fresh read of the
image latents.*

## 5.7 Option 5 — spatial pooling

Keep all tokens through the ViT, then mean-pool each 2×2 block of the feature
grid into one token:

```python
# feat: [24*24, D_v] from 336px
grid = feat.view(24, 24, D_v)
pooled = grid.view(12, 2, 12, 2, D_v).mean(dim=(1, 3))   # [144, D_v]
```

576 → 144 tokens for the same image. This is a generic spatial downsampler, not
the original LLaVA-NeXT any-resolution recipe (see [Chapter 6](ch06-llava-the-blueprint.md)).
It cuts decoder cost but not the cost of the already-computed ViT features.

**Read the reshape carefully — it is a stride trick, not a conv.** `view(12, 2,
12, 2, D_v)` groups the 24×24 grid into 12×12 blocks of 2×2 *without moving any
data*; `.mean(dim=(1, 3))` then averages the four members of each block. The
output token at block `(i, j)` is the arithmetic mean of ViT patches `(2i, 2j)`,
`(2i, 2j+1)`, `(2i+1, 2j)`, `(2i+1, 2j+1)`. That is why it is cheap (no params,
no matmul) and why it is lossy in a *predictable* way: high-frequency detail
inside a block cancels toward the block mean. Two patches that differ only by a
thin stroke average to a grey-ish vector — the stroke is still *in* the mean, but
no longer separable from its neighbours.

**Check:** 2×2 pooling — what dies first? → *thin structure: edges of text, thin
gauge, fine texture. If your task is OCR-ish, pool less (or not at all).*

## 5.8 Learned spatial merging (Qwen2-VL)

Qwen2-VL uses dynamic resolution but still merges each spatial 2×2 group with
a learned MLP. At 448×448 with 14-pixel patches, that is a 32×32 patch grid and
256 visual embeddings sent to the decoder, excluding boundary tokens. Unlike
mean pooling, the merger sees features in a fixed order within each group, so
it can learn that a stroke in the top-left patch differs from one in the
bottom-right. It still compresses those four positions into one decoder token.

```python
# Qwen2-VL merger: concat the 2×2 group, then a 2-layer MLP into LLM space
# Qwen2-VL ViT hidden = 1280, LLM hidden = 3584 (Qwen2-7B)
g = cat([feat[2i,2j], feat[2i,2j+1], feat[2i+1,2j], feat[2i+1,2j+1]])  # [4*1280] = [5120]
m = gelu(g @ W1.T + b1) @ W2.T + b2     # W1: [3584, 5120], W2: [3584, 3584]
#   W1 ≈ 18.35 M + W2 ≈ 12.85 M  →  ~31 M params per merger, applied to every group
```

The difference from §5.7 is *what the four positions contribute*. Mean pooling
commits to "one token = the average of these four." The merger is a learned
function of the *ordered* four, so it can keep the maximum-contrast direction,
suppress one patch, or route a stroke to a specific output channel — it is a
2×2 *conv with learned weights*, not a fixed average. The price is ~31 M params
and a matmul per group; the payoff is that 4× compression no longer has to destroy
the within-group signal.

**Check:** pool-upfront vs no-pooling — same ViT, same LLM: which is higher quality
on fine-detail tasks, and what's the price? → *no-pooling wins quality (more
tokens in), pays prefill FLOPs + KV memory; pooling wins cost.*

## 5.9 The token-budget decision table

| Connector | Tokens out | Bridge params | Detail | KV / image | Typical user |
|---|---|---|---|---|---|
| Linear (§5.2) | 576 | ~4.2 M | preserves spatial slots | 72 MiB | original LLaVA |
| MLP (§5.3) | 576 | ~21 M | preserves spatial slots | 72 MiB | LLaVA-1.5 |
| 2×2 mean-pool (§5.7) | 144 | 0 | block-mean, lossy | 18 MiB | cheap baselines |
| Learned merge (§5.8) | 256 | ~31 M | ordered 2×2, less lossy | 32 MiB | Qwen2-VL |
| Q-Former (§5.4) | 32 (fixed) | ~0.19 B | semantic summary only | 4 MiB | BLIP-2, small LLMs |
| Dynamic tiling (Ch 6) | 576·(1+hw) | ~21 M | very high | very high | InternVL, LLaVA-NeXT |

KV/image at the running 128 KiB/token (7 B-GQA, fp16); params for a 1024→4096
bridge. Read the columns together and the design space collapses to one question:
**how much detail must survive, and what will you pay to keep it?** The linear and
MLP rows buy full spatial fidelity at 72 MiB; the pool/merge rows buy 4× cheaper
context by giving up within-block detail; Q-Former buys the cheapest, most
predictable context by giving up detail *and* paying ~0.19 B params to do it.

Interview framing: *"The connector is where you decide what the image is allowed to
cost. Every other part of the system just pays that invoice."*

## 5.10 Why the connector gets its own training stage

If you train ViT + connector + LLM together from scratch, the LLM's embedding space
drifts while the bridge chases it — unstable. So the standard recipe (BLIP-2, LLaVA,
Qwen-VL): **stage 1 = train the connector alone** (ViT frozen, LLM frozen), aligning
the two existing spaces; **stage 2 = unfreeze and tune together** on instruction data.
Ch 6 shows the full loop.

The reason is gradient *scale*, not just stability. In stage 1 the only trainable
path is `feat → bridge → LLM`, so the loss gradient reaches the bridge directly and
cleanly. In a joint start, the same gradient first has to propagate through 32
frozen-ish layers whose weights are about to move, and the LLM's text capability
begins degrading on the same steps the bridge is still learning to point anywhere —
two moving targets. Freezing turns a coupled optimization into a sequential one:
align first (§6.9), then tune.

**Check:** what breaks if you skip stage 1 and go straight to joint SFT? → *the
LLM gets gradient noise from a misaligned image stream → capability regressions
(catastrophic forgetting of pure-text behavior) and a much less stable start.*

### Worked example: why did OCR get worse after compression?

**Why:** a connector that scores well on scene summaries can still drop the
single character that makes an OCR answer correct. An average score can hide it.

**What:** suppose the ViT returns 576 patches. Compare a projector (576 decoder
tokens), 2×2 pooling (144), and a 32-query resampler. At 128 KiB of KV per token
([Chapter 9](ch09-inference-and-serving.md)), each image needs **72, 18, or 4 MiB**
respectively (576·128 KiB = 72 MiB; 144·128 KiB = 18 MiB; 32·128 KiB = 4 MiB).
These are decoder KV costs, not total GPU memory. The ViT did the same work in all
three cases; the resampler adds computation of its own (§5.4).

**How:** keep the encoder, image size, decoder, data and training budget fixed;
train each bridge before comparing. Report exact-match OCR by character size,
scene QA accuracy, and time to first token. Include images where changing a
single digit changes the answer. If even the unpooled model fails, probe a
higher-resolution crop with the same model as a diagnostic for upstream detail
loss. If only the compressed model fails on the same features, test whether a
larger token budget restores accuracy. Neither comparison alone proves the
cause, but together they narrow down where to spend the next experiment.

## 5.11 ❓ Interview

**Q: Why not just resize the image smaller and skip the connector's budget job?**
— You can (lower native res), but resolution is a *global* knob: it also kills the
coarse semantics. The connector gives you *selective* compression (pool 2×2 in the
grid, keep a global token, or keep all and prune at inference) without lowering the
input.

**Q: Q-Former vs linear projector — how would you choose?**
— Task first: need fine detail / OCR / grounding → token-preserving; need cheap
context on a small LLM → Q-Former. Second: training compute — Q-Former's stage-1
alignment is a nice scaffold if the LLM must stay frozen (licensing, cost). Third:
measure — a 2×2-pool A/B against no-pool on *your* eval is cheaper than any theory.

**Q: The connector is <1 % of the params. Why does it matter so much?**
— Because it sets the *token budget*, and the budget is paid twice: prefill FLOPs
and a permanent KV tax on every generated token (§5.9, Ch 9). A 4 M-param linear
bridge that emits 576 tokens costs 72 MiB of decoder KV per image; the params are
negligible, the *tokens* are not. "Small component, large invoice" is the point.

**Q: Mean-pool vs learned merge — same 4× compression, why is one better?**
— Mean-pool commits to "token = average of the four patches," so a thin stroke
cancels into its neighbours (§5.7). The merger is a learned function of the
*ordered* four, so it can keep the high-contrast direction instead of averaging it
away (§5.8). Same token count, different information retained — and ~31 M params
to show for it.

**Q: BLIP-2's two stages — why freeze the LLM in stage 1?**
— Stage 1's job is purely to align spaces; letting a 175B LLM move while a 32-query
bridge learns is a waste of compute and risks destroying text capability. Freeze
what's already good; train what's new.

**Q: Where does a connector fail that scaling the LLM can't fix?**
— Information destroyed upstream: 32 queries, heavy pooling, low native resolution.
The LLM can't reconstruct detail its tokens never carried — the connector sets the
ceiling, the LLM only sets how well it's used.

**Q: What would you change about a LLaVA-style stack, given 2025-era tricks?**
— Drop heavy pooling (or make it adaptive), use 2D/3D RoPE for layout, prune
low-attention vision tokens at inference (§8.3), and consider a second dense
encoder branch (DINOv2/SAM) for spatial precision — without moving the LLM at all.
