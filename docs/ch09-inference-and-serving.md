# Chapter 9 — Inference and Serving: Where the Money Goes

> 🎯 **The one sentence:** LLM serving is cache management + scheduling: the KV cache
> is your memory problem, continuous batching is your throughput problem, FlashAttention
> is your attention-memory problem, speculative decoding is your latency problem — and
> vision tokens add work at prefill and stay in memory during decode.

## 9.1 The two phases, one last time (then we stop repeating)

- **Prefill:** run the whole input (P vision + L text) in parallel. Compute-bound.
  Builds the KV cache. Cost ≈ O(S²·D) attention + O(S·D²) matmuls.
- **Decode:** one token per step. Memory-bandwidth-bound: every step re-reads
  *weights* (N params) + *all KV so far*. Nothing is computed from scratch — the
  KV cache is the reuse.

**Check:** which phase does a *long* image hurt? → *prefill (S² attention + S·D²
matmuls) — and then decode pays a permanent KV-tax on it (§9.10).*

## 9.2 Decode bandwidth: the arithmetic that decides hardware

In a simplified batch-one decode step, FP16 weights cost `2·N` bytes and KV
reads cost `2·layers·T·kv_heads·head_dim·2` bytes. For 7B parameters and 4,096
tokens at the §9.3 geometry, that's ~14 GB + 0.54 GB ≈ **14.5 GB per step**.
At an assumed 3 TB/s of memory bandwidth, the idealized ceiling is
`3,000 GB/s ÷ 14.5 GB ≈ 207 steps/s`, or **207 tokens/s** for one sequence.
Compute, kernel launches, and less-than-peak bandwidth bring the real rate down.

**Read the two terms — they have different scalings, and that is the whole story.**
The weight term (`14 GB`) is *constant* in context length; the KV term (`0.54 GB`)
*grows linearly* with `T`. So:

- **Short context:** the step is ~all weights. Decode is a pure weight-streaming
  problem → quantize the weights (int4 cuts 14 GB → 3.5 GB, a ~4× ceiling gain).
- **Long context:** the KV term catches up. At 32k context the KV term is
  `32,768 × 128 KiB ≈ 4 GiB` for the 7 B — still smaller than its 14 GB of weights.
  For a 70 B (320 KiB/token) the KV term is `10 GiB` against 140 GB of fp16 weights,
  so weights still dominate — but a 70 B doesn't fit on one GPU anyway, so both
  weights *and* KV get sharded across devices (§9.9's int8 KV is what keeps the
  sharded KV affordable at long context).

**Batching changes which term dominates.** In a batched step of `b` sequences, the
weights are read *once* (amortized over `b`) but every sequence's KV is read
*separately*:

```
bytes/step ≈ 2·N  +  b · (2·layers·T·kv_heads·head_dim·2)
```

So batching amortizes the *weight* term (raising aggregate throughput) but adds a
*per-sequence KV* term (raising per-step latency). That single equation is why
continuous batching (§9.5) trades p99 latency for throughput, and why KV pruning
(§8.4) and KV quantization (§9.9) exist: they attack the `b · KV` term that
batching makes worse.

**Consequence (say this in interviews):** decode speed is limited by memory
bandwidth, so (a) fewer/bigger GQA groups help, (b) quantization helps (fewer bytes
to read), (c) batching helps *throughput* (weights amortized over users) but costs
*latency*, and (d) KV pruning (§8.4) cuts the per-token read.

## 9.3 The KV cache, concretely

```python
class KVCache:
    def __init__(self, n_layers, n_kv_heads, head_dim, max_seq, dtype=fp16):
        self.K = [zeros(max_seq, n_kv_heads*head_dim) for _ in range(n_layers)]
        self.V = [zeros_like(k) for k in self.K]
    def append(self, layer, k_new, v_new, pos):
        self.K[layer][pos:pos+len(k_new)] = k_new
        self.V[layer][pos:pos+len(v_new)] = v_new
    # After appending token p, q[p] can attend to K[layer][:p+1], including itself.
```

Per-user memory = `2 (K+V) × n_layers × n_kv_heads × head_dim × 2 bytes × T_max`.
7B-GQA @ 32,768 tokens: 2·32·8·128·2 = 128 KiB/token → **4 GiB/user**. A 70B
(80 layers, 8 KV heads, head dimension 128): 320 KiB/token → **10 GiB/user**.
That single number explains most serving
architecture. (You did this math in §2.14 — now you use it to *design*.)

## 9.4 Paged KV: vLLM's core idea

Problem: if you reserve `max_seq` KV per request up front, you waste ~60–80% of
memory on *potential* sequences that never happen (same story as OS virtual memory).
vLLM's answer: **page the KV cache** — allocate in blocks (e.g. 16 tokens), keep a
block table per request, grow on demand:

```python
# per request: block_table = [block_id, ...];  block = 16 tokens of (K,V) across layers
def allocate_tokens(req, n_new):
    need = ceil((req.cached + n_new) / BLOCK) - len(req.block_table)
    for _ in range(need):
        req.block_table.append(alloc_block())   # from a global free pool
```

Payoffs: ~no reserved waste, **zero copy** between prefill and decode (same blocks),
and — the killer feature — **prefix sharing**: two requests with the same system
prompt (or the same cached image!) literally share physical KV blocks.

**Check:** what does an exact prefix hit save? → *it avoids recomputing prefix KV
and can share those physical blocks. Decode still attends to the prefix.*

## 9.5 Continuous batching: the scheduler that made serving real

Static batching waits for the slowest sequence in the batch to finish before
starting the next batch. Continuous batching **swaps requests in/out every step**:

```python
def serving_loop(model, queue, max_batch_tokens=8192):
    running = []                      # active (req, its KV blocks)
    while True:
        # 1) admit: pull queued requests while the token budget allows
        while queue and can_fit(queue.front(), running, max_batch_tokens):
            running.append(prefill(queue.pop(), model))      # build its KV
        # 2) one decode step over EVERY running request (their tokens are batched)
        out = model.decode_step(batch_of_last_tokens(running))
        # 3) settle: append tokens; free blocks for finished requests
        for req, tok in zip(running, out):
            req.append(tok)
            if tok == EOS or req.done: free(req.blocks)
```

Two numbers to know: (a) **prefill and decode have different bottlenecks** —
naively mixing a huge prefill into a decode step spikes latency (modern engines
schedule them separately, or chunk prefill); (b) throughput vs latency is a *dial*
(bigger batches → more tok/s total, more p99 latency per request). SLOs are set
*on the dial*, not on the model.

**Check:** why does batching raise total throughput but per-request latency?
→ *each step's fixed cost (reading weights) is amortized over the batch — total
work/byte drops; but every request in the batch waits for the step to finish, so
per-request step time grows with batch size.*

## 9.6 FlashAttention: why attention doesn't OOM

Naive attention materializes the `[T, T]` score matrix → O(T²) memory (8k context:
67M entries per head-layer — and you have hundreds of head-layers).
FlashAttention: **tile the computation** — process q/k/v in blocks that fit SRAM,
compute the softmax online (running max + running sum), never store the full
score matrix. Same result, O(T) memory, and it's *faster* (HBM traffic drops).
FA2/FA3 add better scheduling and FP8 paths.

**Check:** why does tiling *speed up* attention, not just save memory?
→ *the bottleneck was HBM round-trips for the score matrix; tiling keeps the hot
blocks in SRAM and fuses the elementwise ops — fewer bytes moved, same FLOPs.*

## 9.7 Prefix caching (the MLLM superpower)

There are two different caches. A **vision-feature cache** reuses the encoder
output for an image processed the same way, even if preceding text changes.
A **decoder prefix cache** reuses KV only for the identical ordered prefix,
including the image identity and position: at deeper layers, visual KV depends
on earlier text too. Key reuse on the model/adapter revision, the formatted
prefix, and the effective image preprocessing, not just the placeholder ID.

For example, `[system, image, question A]` and `[system, image, question B]`
can share complete KV blocks through their common prefix. Insert different
instructions *before* the image and you may still reuse the vision features,
but not the image's decoder KV. Test both cases separately and compare hit rates
and time to first token with the caches disabled and enabled.

**Check:** what breaks prefix caching in a VLM product? → *anything that changes the
byte prefix: adaptive resolution that varies per call, template drift, different
image preprocessing. Stabilize the pipeline, then cache.*

## 9.8 Speculative decoding: latency without retraining

Idea: a cheap **draft** model (or the same model's early layers) proposes k tokens;
the big model verifies them **in one parallel prefill**; accept the longest correct
prefix, resample the first mismatch:

```python
def speculative_decode(big, draft, x, k=5):
    y = draft.generate(x, k)              # k small tokens, cheap
    p_big = big.forward(x + y)            # one pass scores ALL k candidates
    for i, yi in enumerate(y):
        if sample(p_big[:, i]) != yi:     # first disagreement
            return (x + y[:i] + resample) # accept prefix, fix the tail
    return x + y                          # all k accepted (rare: speedup ≈ k)
```

Rejection sampling keeps the distribution *exactly* the big model's — free quality,
2–3× decode latency typically. For MLLMs: draft the *text* part only; the image KV
is shared — spec-decode is even better when the vision prefix dominates.

**Check:** why is the big model's single verification pass valid for k tokens at
once? → *it's just prefill over x+y: causal attention gives p(yi | x, y<i) for
every i in one pass — the same math as training, parallelized.*

## 9.9 Quantization for serving (the menu)

- **Weights only (W4/W8, A16):** AWQ/GPTQ-style — 4-bit weights, dequant on the fly.
  ~2–4× less weight traffic → near-linear decode speedup, <1–2% quality loss (well-tuned).
- **W8A8:** 8-bit activations too → faster matmuls; more calibration care.
- **KV quant (fp8/int8 KV):** cuts the *other* half of the bandwidth bill (§9.2) —
  increasingly standard at long context.
- **The AV note:** on-vehicle serving = int4 weights + int8 KV + small GQA + short
  context; cloud = the full menu plus spec-decode and paged KV.

**Check:** which quantization helps *prefill* and which helps *decode*?
→ *weights-only helps decode (the bandwidth-bound phase); activation quant helps
prefill (compute-bound, fewer FLOPs via int8 tensor cores).*

## 9.10 MLLM serving: vision token economics

Per-image costs, made explicit (336 px, 576 tokens, 7B-GQA):
- prefill: for `T` text tokens and `P` extra visual tokens, causal attention adds
  `T·P + P·(P+1)/2` query–key pairs per head per layer, besides the added matmuls;
- decode: +576 × 128 KiB = **+72 MiB of KV** while the image stays in context;
- tiled hi-res (2880 tokens): +360 MiB. Now you *see* why token budgets are product
  decisions.

**The prefill FLOPs, derived (do this out loud).** Prefill cost splits into a
*matmul* term (linear, grows with `S`) and an *attention* term (quadratic, grows
with `S²`). For the 7 B geometry (`N ≈ 7e9`, `D = 4096`, 32 layers) and a
576-token image + 128-token prompt (`S = 704`):

```
matmul:    2 · N · S            = 2 · 7e9 · 704        ≈ 9.85 TFLOP
attention: 4 · layers · D · S²  = 4 · 32 · 4096 · 704²  ≈ 0.26 TFLOP
total      ≈ 10.1 TFLOP
```

Two things fall out. First, the **image is ~82 % of the matmul cost** (576/704) —
that is the token-budget argument in one number (Ch 12 §12.3 M4 rounds this to
~10 TFLOP, the matmul term alone). Second, **attention is still under 3 % here**
(0.26 of 10.1), because `S = 704` is short: for a typical VLM request, prefill is
a *matmul* problem, not an attention problem. The crossover where attention
*catches up* to the matmuls is `S = N / (2·layers·D) ≈ 27,000` tokens for this
model — so at 32k context (long documents, video) attention becomes the majority
of prefill, and *that* is when FlashAttention (§9.6) and chunked prefill (§9.11)
stop being optional.

Standard levers, in order: (1) don't over-tile; (2) prefix-cache the image across
turns; (3) prune vision KV post-prefill (§8.4); (4) quantize KV; (5) smaller GQA.

**Check:** a user sends 20 images in one document Q&A (each 1k tokens): what's your
first architectural response? → *reject/summarize: run a cheap pass (or a small
VLM) per image to produce text summaries, then one long-context query over the
summaries. Rerouting beats raw context.*

## 9.11 Chunked prefill and disaggregated serving (the modern scheduler)

Continuous batching (§9.5) admits requests per step, but a single *prefill* is a
long, compute-heavy pass. Drop a 3,000-token prefill into a decode step and every
user already decoding waits for it — their inter-token latency spikes. Two fixes,
both about *not letting a prefill stall a decode*:

**Chunked prefill.** Slice a long prefill into fixed-size chunks (e.g. 512 tokens)
and *interleave* them with decode steps:

```python
def chunked_prefill(req, chunk=512):
    while req.remaining_prefill() > 0:
        model.step(req.next_chunk(chunk))   # one chunk per scheduler step
        model.step(decode_batch())           # every running decode advances too
    # req's KV is built incrementally; its first generated token is unchanged
```

The first token of a long prompt is delayed by a few steps, but *nobody else's*
latency moves — the inter-token-time (ITL) tail flattens. This is why vLLM exposes
`--enable-chunked-prefill` and why "max num batched tokens" is a real SLO dial.

**Disaggregated (prefill/decode split) serving.** The two phases have different
bottlenecks (§9.1: compute vs bandwidth), so running them on the *same* GPU forces
one hardware choice for two jobs. The frontier splits them onto separate pools:
prefill workers (compute-optimized, big batches) build KV, then hand it to decode
workers (bandwidth-optimized, large resident batches) over high-speed interconnect.
DistServe / Mooncake / vLLM's disagg mode do this. The cost is a KV-transfer
pipeline; the payoff is that each phase runs at its own optimal batch size and
hardware — and a VLM's image prefill (§9.10) is exactly the kind of burst that
benefits, because it no longer contends with the decode stream.

**Check:** when does chunked prefill *hurt*? → *when time-to-first-token is the
binding SLO and prompts are short — chunking delays the first token for no
latency-tail benefit. It's a tail-latency tool, not a throughput tool.*

## 9.12 The cost worksheet (do this out loud in interviews)

Given: model N params, context T, batch b, tok/s target.
1. **Memory:** weights (N×bytes) + KV (b×T×KV/token) + activations ≈ fits where?
2. **Throughput:** bandwidth ÷ bytes per *batched step* gives steps/s, hence
   tokens/s per active sequence if each step emits one token for it. Multiply by
   active batch size for aggregate decode throughput in this idealization.
3. **Cost:** `(GPU cost/hour × 1,000,000) / (measured output tok/s × 3,600)`
   gives GPU cost per million output tokens. Measure with representative
   prefill and decode traffic, rather than pricing the decode-only ceiling.

### Worked example: budget a burst of document questions

**Why:** a model can fit on the GPU at idle but run out of KV space when several
large requests arrive together. Daily request counts can't tell you whether a burst fits.

**What:** budget for 64 active requests, each with 2,880 visual tokens, 512 text
tokens, and room for 256 generated tokens. At 128 KiB/token, that's 456 MiB per
request or **28.5 GiB** of live KV, before weights, workspaces, and page overhead.
Capping vision at 576 tokens lowers the same budget to **10.5 GiB**. Separately,
the prefill sequence shrinks from 3,392 to 1,088 tokens: about **9.7× fewer
causal attention pairs**, not 9.7× less total prefill time.

**How:** enforce a per-request token cap and use the live KV block count for
admission. Load-test a representative mix of short prompts and tiled documents
at burst concurrency. Measure p95 time to first token (including queue and ViT),
p95 time between output tokens, and high-water KV usage. If long prefills hurt
the inter-token tail for other users, test chunked prefill. If KV fills up first,
reduce the admitted token budget or test KV quantization. Before adopting the
lower image cap, check that small-text accuracy still meets the product target.

**Check:** what single change usually has the biggest cost impact in a VLM service?
→ *the vision token budget (how many image tokens per query) — it moves both
prefill FLOPs and the permanent KV tax, for every request.*

## 9.13 ❓ Interview

**Q: How much KV memory for X?** — formula + numbers, shown (§9.3). Then: "so we
quantize the KV / cap context / share prefixes."

**Q: Explain vLLM in one paragraph.** — Paged KV (blocks, block tables, no
pre-allocation waste, prefix sharing) + continuous batching (per-step admission)
→ 2–3× throughput at equal quality vs static batching; the de-facto open engine.

**Q: FlashAttention, why and how?** — OOMs from the [T,T] score matrix; tile q/k/v
in SRAM, online softmax, O(T) memory, fewer HBM bytes → also faster.

**Q: Why is decoding bandwidth-bound?** — per token: read all weights + all KV;
HBM/s sets the ceiling; batching amortizes weight reads; quantization cuts bytes;
pruning cuts KV. (Four levers, one cause.)

**Q: Derive the decode ceiling for a 7 B on an H100.** — §9.2: bytes/step ≈ weights
`2·N` (14 GB fp16) + KV `2·layers·T·kv_heads·head_dim·2` (≈0.54 GB at 4k) ≈ 14.5 GB;
at ~3 TB/s that's ~207 tok/s idealized, real ~150 because of kernel overhead. Then
say which term you'd attack at short vs long context (weights vs KV).

**Q: When does attention, not the matmuls, dominate prefill?** — §9.10: matmul is
`2·N·S` (linear in S), attention is `4·layers·D·S²` (quadratic). For the 7 B they
cross at `S = N/(2·layers·D) ≈ 27,000` tokens. So a 700-token image+prompt is
~97 % matmul; a 32k document is attention-bound — and *that* is when FlashAttention
and chunked prefill (§9.11) become mandatory.

**Q: What does chunked prefill buy, and when does it hurt?** — §9.11: it slices a
long prefill into chunks interleaved with decode steps, so a big image prefill stops
stalling every other user's inter-token latency. It *hurts* time-to-first-token when
prompts are short and TTFT is the SLO — it's a tail-latency tool, not a throughput
tool. Disaggregated serving (§9.11) is the heavier version: separate prefill/decode
pools so each runs at its own optimal batch and hardware.

**Q: Design a VLM endpoint for 100k document-questions/day, p95 < 5s.**
— (1) budget: avg ~2k vision + 512 text tokens, 300-token answers; (2) int4 7–8B +
GQA + int8 KV on 4–8 H100s with vLLM; (3) prefix-cache stable system+image blocks;
(4) chunk/limit images per query (§9.10) — route "many images" to a summarize-then-ask
pipeline; (5) spec-decode for the text tail; (6) load-test the *dial*: batch size
vs p95. Show you'd measure, not guess.
