# JARVIS medium_v3 eval report

- Finished: 2026-11-02 12:37:52 ET (America/New_York)
- Checkpoint: `/workspace/jarvis/checkpoints/medium_v3/best.pt` (step 14500)
- Threads: 2 (callosum experiment shared the box)
- Wall time: 572.9s

## 1) Config verify

- Matches medium preset: **True** (d_model=1024, n_layers=24, n_heads=16, d_ff=4096, ctx=512, attn=plain)
- Params: **319,121,408** (tied emb/lm_head=True)
- Missing/unexpected keys on load: 0/0
- Meta eval_loss on ckpt: 3.2063471913337707

## 2) Perplexity vs base

| Model | Params | Best/reported eval loss | eval PPL | Notes |
|-------|--------|-------------------------|----------|-------|
| **medium_v3 (this box)** | 319.1M | **3.2063** (ckpt meta 3.2063471913337707) | **24.69** | 40×bs1 on `bundle_medium/val_tokens.npy`, RNG 123 |
| base 97.7M (reported) | ~97.7M | **3.135** | **22.99** | step_14863; **.pt not on box** — no local recompute |

- Local medium val loss − base reported = **+0.0713** (medium still slightly worse on this metric).
- Held-out literary text PPL (30 passages, ctx 128): **126.54**

## 3) Sample generations

Base checkpoint absent → no side-by-side with base weights. Below: medium greedy vs temp 0.8 on fixed prompts.

### Prompt: `who wrote Dracula?`

**Greedy:**

```
who wrote Dracula?
The first time that the first woman to be born was a woman who was born in the 1960s. She was born in the 1970s.
She was born in the 1970s.
She was born in
```

**temp=0.8:**

```
who wrote Dracula?
- The Evolution of the Differential Cases
- Cases of the Differential Cases
- The Human Societies
- Variations of the Cases
- D
```

### Prompt: `What is the capital of France?`

**Greedy:**

```
What is the capital of France?
The capital of France is the capital of France. The capital of France is the capital of France. The capital of France is the capital of France. The capital of France is the capital of France. The capital of France is the capital
```

**temp=0.8:**

```
What is the capital of France?
The capital is French territory (European: "European"). In Europe, this capital is called the capital of the United States.
```

### Prompt: `Once upon a time`

**Greedy:**

```
Once upon a time, the government has been in a position to take steps to protect the environment and the environment.
The government has been in a position to protect the environment and the environment. The government has been in a position to protect
```

**temp=0.8:**

```
Once upon a time it appears, the planetary satellites will be expected to be in the same position. (Rather, they have been planned to carry out the transit by an unknown target.
The planetary sate
```

All 10 prompts are in `results.json` → `samples`.

## 4) Benchmarks

### Simple QA (plain greedy, 9 items)

- Containment accuracy: **0.000** (0/9)
- Base comparison: unavailable (base .pt not on box)

- ✗ `arith_1` gold=`12` → `Question: What is 7 + 5? / Answer: The following is a list of the following: / - The following`
- ✗ `arith_2` gold=`24` → `Question: What is 8 * 3? / Answer: The following is a list of the following: / - The following`
- ✗ `arith_3` gold=`14` → `Question: What is 20 - 6? / Answer: The following is a list of the most common questions tha`
- ✗ `fact_1` gold=`Bram Stoker` → `Question: Who wrote Dracula? / Answer: Dracula is a word that means “to be” or “to be”. / Answ`
- ✗ `fact_2` gold=`Mary Shelley` → `Question: Who wrote Frankenstein? / Answer: The first question is the question of the relati`
- ✗ `fact_3` gold=`Paris` → `Question: What is the capital of France? / Answer: The capital of France is the capital of F`
- ✗ `fact_4` gold=`1914` → `Question: What year did World War I begin? / Answer: The war was a war of the past. The war `
- ✗ `reason_1` gold=`yes` → `Question: If A=9, B=4, C=2: is A > C? / Answer: The following is a list of the following: / An`
- ✗ `reason_2` gold=`yes` → `Question: If all dogs are animals and Rex is a dog, is Rex an animal? / Answer: If all dogs `

### Knowledge-injection subset (ctx 128; 30 pack + 12 novel; baseline + rag_bm25 only)

| Method | Pack TF↑ | Pack gen↑ | Novel TF↑ | Novel gen↑ | Novel extractive↑ |
|--------|----------|-----------|-----------|------------|-------------------|
| baseline | 0.338 | 0.200 | 0.049 | 0.000 | 0.000 |
| rag_bm25 | 0.359 | 0.200 | 0.338 | 0.167 | 1.000 |

`gen_acc` counts **continuation only** (not the prompt). An earlier draft wrongly scored the full prompt+gen string, which made RAG novel gen look like 1.0 because the fact was already in `Context:`.

Prior RESULTS.md used a 1.1M tiny CPU ckpt (ppl~825–990). Not a fair absolute compare; method ranking on tiny: rag_bm25 won extractive upload.

## Verdict

1. **Config OK.** medium_v3 loads cleanly as 319.1M plain-attn (24×1024/16/4096, ctx 512), step 14500, weights tied.
2. **Perplexity:** local val loss **3.206** / PPL **24.7**. Still a bit behind the reported base 97.7M best of **3.135** (Δ +0.071). Matches the story that medium is catching up after run 2 but has not beaten base yet. Base `.pt` was never downloaded, so this is report-vs-report plus local medium recompute.
3. **Samples:** English-like fluency (articles, clauses) but still mostly **gibberish / topic drift** on QA prompts — e.g. Dracula does not yield “Bram Stoker”. Not a usable assistant yet.
4. **QA containment:** 0/9. RAG **uploads** novel facts into context (extractive 100%) and lifts novel TF (0.049→0.338), but **continuation gen_acc stays 17%** — it still rarely copies the answer out.
5. **Bottom line:** keep training medium (run 3) if the goal is to beat base’s 3.14 loss; pair with RAG for factual lookup rather than expecting parametric answers yet.

