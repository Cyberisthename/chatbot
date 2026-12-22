# Training Your Own JARVIS Model: What Works

Research date: November 9, 2026 (America/New_York). Research only: no training, Kaggle runs, deployment, model-weight downloads, or messages sent. Model details below are supplied in the brief, not measurements performed for this report.

Page: [Training Your Own JARVIS Model: What Works](https://cursor.com/canvas/store-647d3d39-993c-4bd6-b961-e4186fea32e0/0fb0086e-28a7-467d-b045-64926a719fd4)

## Executive recommendation

**Keep the existing 319M model. Teach it short human conversation and faithful use of supplied facts before spending months chasing general intelligence.** The best near-term sequence is a small human-chat SFT pilot, grounded-response SFT, then incremental clean continued pretraining with the same post-training recipe. Preserve separate resumable base and serving branches. Better data and a reliable cooldown outrank a new architecture or elaborate self-play.

JARVIS should remain the authority for retrieval, calculations, memory, action permissions and canonical facts. The LM is the wording layer. Verified input does **not** guarantee verified output: numbers, qualifications or unsupported claims can change during paraphrase. Keep output checks and a deterministic extractive/template fallback; report fallback frequency, not just final accuracy. Nothing in this report authorizes enabling the library, changing runtime settings or deploying a checkpoint.

### The actual starting point

- Own, from-scratch decoder-only LM: 319M parameters; 24 layers; width 1,024; 16 heads; 512-token context; own 16k BPE.
- About 196M distinct mixed-corpus tokens, reportedly seen for 1–2 epochs: roughly 196–392M token exposures. Exact unique count and exposures need confirming from logs.
- Reported evaluation loss 3.21 and 1.66 bits/byte on human conversation. These are different measurements, not interchangeable scores. If 3.21 is ordinary token cross-entropy in nats, its perplexity is about 24.8; that is not “accuracy.”
- Kaggle: two T4s, 8-hour sessions, roughly 30 GPU-hours/week; CPU inference/preparation on eight cores with no GPU.
- Non-negotiable: own weights and tokenizer; no outside LLM/API, teacher model, pretrained classifier/embedding model or distillation; human-written, openly licensed training text only. The methodologies of public papers and open-source implementations are usable without taking their weights or synthetic datasets.

## Ranked top five

Ranking is estimated **near-term return for a grounded conversational voice**, not the universal importance of each method. Data auditing and a frozen evaluation set are prerequisites to all five.

**All numeric improvement figures below are proposed acceptance targets, NOT predictions, paper-derived forecasts, or measured results. No published experiment determines the loss or chat gain for this checkpoint.** The honest expected impact is directional; any pilot can fail. Hours are illustrative dual-T4 wall-clock budgets at an assumed aggregate 3,000 input tokens/sec, including a modest evaluation allowance; first measure the real rate. Two GPU-hours are consumed per wall hour if quota counts physical GPUs. See costing below.

| Rank | Method and likely impact | Concrete pilot | Approximate budget | Chosen success target; main risk |
|---|---|---|---|---|
| 1 | Human multi-turn SFT: highest immediate likelihood of better turn-taking, relevance and stopping; not new reasoning ability | 10–30k audited training windows, 5–15M processed input tokens, normally 1–2 passes; assistant-only loss | 2–4 wall hours; 4–8 physical GPU-hours | +15 percentage points on a prespecified human conversation pass rubric; risk: overfit, generic assistant style, loss of base ability |
| 2 | Context-grounded SFT: best fit to the JARVIS product; improve copying, factual restraint and abstention | 30–70k human-answer windows, 15–30M processed input tokens, including answerable/unanswerable and structured facts | 3–5 wall hours; 6–10 GPU-hours | Halve unsupported-claim rate at matched answer coverage; risk: “abstain to everything,” context copying without understanding |
| 3 | Provenance-first curation + additional base tokens: greatest long-run general-language upside, slower chat payoff | First 50–100M processed tokens from cleaned existing data plus genuinely new licensed human text; then reapply the same SFT recipe | 6–12 wall hours; 12–24 GPU-hours, split sessions; final SFT extra | 5% better frozen dialogue BPB, e.g. 1.66→1.58, without material general-domain regression; risk: contamination, licensing mistakes, dilution by book style |
| 4 | Resume correctness + AdamW cooldown/throughput: strongest size-matched optimization evidence, usually less visible than SFT | Audit resume; compare current schedule with warmup–stable–decay/cosine on two 5–10M-token branches from the same checkpoint | 2–4 wall hours; 4–8 GPU-hours | Same quality in less wall time, or at least 0.02 nats lower held-out CE at matched tokens; risk: changed LR/state confounds, T4 kernel overhead |
| 5 | Human correction loop, then human-only DPO: highly targeted personal style and recurring-error fixes; DPO benefit uncertain | Start 100–500 genuinely human-authored corrections, 0.1–1M processed tokens; later 2–5k same-prompt human/human preference pairs if available | Correction SFT under 1 wall hour; DPO roughly 1–3 hours plus human collection/evaluation | Blinded pairwise preference lower 95% confidence bound above 50%, while factual errors do not increase; risk: tiny-data overfit, sycophancy, invalid pairs |

These budgets are **separate pilots**, not all one eight-hour run. Targets are decision gates, not minimum guaranteed gains; publish null or negative results rather than repeatedly tuning on the final test set.

## 1. Human conversation SFT: run a small proof first

The model may know many local language patterns but has had little training on the actual interaction contract. SFT directly teaches who responds, what a short relevant reply looks like, how to use prior turns, and when to emit EOS. A million more book paragraphs do not teach this contract as efficiently. OpenAssistant provides human conversation trees and documents assistant-only masking, although its own published models mixed other datasets and do not establish an exact gain for this 319M model [6].

### Recipe

1. Start with the human-only, English, reviewed part of OASST1. Require `synthetic == false`, no indicated generator/model, good human quality labels/rank where present (not the pretrained `detoxify` scores), and **human provenance for every included ancestor**, not just the final answer. Exclude deleted/redacted content and obvious pasted model prose. The paper's full release contains 8,576 synthetic messages; even the human-submitted portion is not a perfect authorship guarantee. Audit samples [6].
2. Add selected Dolly-15k instruction/context examples and a modest proportion of Taskmaster's written self-dialogues [7,8]. Do not turn task-oriented “booking completed” dialogue into a claim that JARVIS actually performed an action. Remove or human-rewrite action claims unless a real controller result conditions them.
3. Split entire conversation trees, documents and near-duplicate clusters **before** extracting training windows. Preserve independent validation/test sets. Keep source identifiers and licenses through transformations.
4. Preserve the tokenizer. Use the existing delimiter convention, or ordinary text delimiters tokenized by the existing BPE; adding new vocabulary is unnecessary. Mask user/history/facts tokens and compute SFT loss on assistant replies plus EOS. Verify the label shift and padding mask manually. Pack only with explicit boundaries and masks so unrelated conversations do not masquerade as a conversation.
5. Prefer 2–6 turns that fit 512 tokens; preserve the latest user question and necessary referents rather than blindly cutting from the end. Initially favor 16–96-token replies. Include natural short, informal human language—not just polished helpdesk paragraphs.
6. Full-model fine-tuning is a reasonable default at 319M. LoRA is a memory/overfitting option, not inherently a quality upgrade. Begin with one small pilot at `3e-5` peak LR; only if needed compare `1e-5` or `1e-4` on a tiny development subset. These are starting hypotheses, not an exhaustive sweep or transferable published optimum.
7. Use AdamW, gradient clipping 1.0, effective batch initially 16k–32k **input** tokens via accumulation; try SFT weight decay 0–0.01. Warm up for 2–5% of the stage, decay over the end, evaluate at fractions of an epoch and stop on held-out chat degradation. A fresh SFT optimizer is an intentional stage change, not a forgotten resume.

A small amount of licensed base-text replay can be tested if base BPB degrades, but it changes the loss mix: report assistant loss and replay LM loss separately. Do not repeatedly cycle a tiny instruction set just to fill the Kaggle session.

## 2. Grounded generation: train the same contract inference will use

Teach the model that supplied facts override memorized associations. A short controlled interface is more plausible at this size than arbitrary agentic tool use. This report's following schema is an interface proposal, **not human-authored training prose**:

```text
FACTS:
<verified, compact context with source identifiers>
HISTORY:
<only relevant recent human dialogue/state>
USER:
<human question>
JARVIS:
<existing human-written, supported answer>
```

Use the same formatting in training and serving. Within 512 tokens, an initial budget might reserve roughly 250 for facts, 140 for history/question, 96 for the answer, and the remainder for delimiters. These are adjustable allocations, not hard facts about the tokenizer.

### Human-only sources and mixture

- **SQuAD 2.0:** human questions, extractive answer spans and human-authored adversarial unanswerables [10]. It is unusually useful for names, numbers and “the context does not say.” For answerable examples, crop around evidence without losing the answer. For unanswerables, truncation must not silently change what can be answered. Existing span text is allowed; an AI-written full-sentence expansion is not.
- **Wizard of Wikipedia:** human dialogue paired with a checked knowledge sentence, with about 201k utterances across 22k dialogues and seen/unseen-topic splits [9]. Retain the actual evidence and audit that the response does not add an unsupported fact. Gold-selected evidence is easier than real retrieval; include a held-out actual-retriever test.
- **Dolly:** human context-based answers, extraction and summarization [7].
- **Cleaned E2E NLG:** human descriptions of structured attributes; useful for slot preservation, though its restaurant domain is narrow [11].

One pilot mixture to test: 40% extractive answerable/unanswerable, 30% knowledge-grounded human dialogue, 20% structured human verbalization and 10% ordinary human chat, measured by **examples** and then inspected by tokens. Keep unanswerables roughly 20–30% overall initially, tune using coverage/precision rather than maximizing abstention. Build 30–70k windows; token count is measured with Lanner's BPE, not another model's tokenizer. Reuse counts and true unique counts must be reported separately.

Under the strict human-only rule, do not manufacture new natural-language explanations, fact-swapped replies or abstention prose with this assistant or another model. Existing human answers/spans can be selected, reformatted and masked. New counterfactual/negative examples and fixed natural-language refusal targets need human authorship. A machine-readable abstain action/EOS with controller-rendered, human-authored wording avoids a generated prose training target. Do not describe human review of generated text as human authorship.

At inference, compare names, numbers, units and structured slots to supplied facts. Exact checks catch only a subset of unsupported meaning; lexical overlap is not entailment. Important calculations and action results should bypass unconstrained paraphrasing if verification fails. Evaluate raw LM answers **and** final guarded JARVIS, including fallback/answer coverage. Do not claim a verifier makes hallucination impossible.

## 3. Better tokens, not a bigger model or endless epochs

### What the scaling evidence actually says

Chinchilla's approximate compute-optimal reference of 20 training tokens per parameter implies about **6.38B processed tokens** for 319M parameters [1]. This is a rough research reference, not an instruction to train to exactly 6B, a licensing exemption, or a threshold that suddenly produces ChatGPT. It depends on the data, tokenizer and compute objective. Deployment-optimal small models are often trained far beyond it.

The current reported 196–392M exposures are only about 0.6–1.2 tokens/parameter. Undertraining is a strong hypothesis, but the existing loss alone cannot distinguish insufficient tokens from bad labels, bad data, poor optimization or a narrow evaluation distribution.

Muennighoff et al.'s hundreds of data-constrained experiments found that up to roughly four epochs could be close to using equivalent fresh data in studied settings, followed by diminishing returns—not “more than four epochs never helps” [2]. Prefer additional diverse, relevant, legally usable text; if scarce, a second to fourth pass through an audited corpus is a reasonable controlled baseline. Repeating the same 196M tokens around 33 times does not turn it into 6.38B fresh tokens.

### Curation pipeline on eight CPU cores

1. Build a manifest: source URL/revision/date, explicit license/version, attribution, human-authorship evidence, content hash, document ID, token count and split. Treat this as a gating audit for the existing 196M corpus too. “Downloaded from Hugging Face” or an MIT data-loader repo is not proof of rights in the text.
2. Remove exact document duplicates, then near-duplicate document clusters (e.g. CPU MinHash/token shingles). Cluster before splitting. Do not remove every repeated short greeting: repetition of “thanks” is linguistically normal. Avoid boilerplate-heavy copies and train/test leakage rather than chasing a dedup percentage.
3. Use inexpensive human-inspected rules for broken encoding, scrape navigation, spam, severe repetition and inappropriate source/domain overrepresentation. Inspect retained **and rejected** samples. Educational-style filtering must not throw away casual punctuationless conversation, dialect, slang or emotional language needed by the product.
4. FineWeb supports quality/curation research, but its classifier uses synthetic annotations from Llama-3-70B and pretrained embeddings, and its web corpus database license does not establish open licensing for every underlying page [3]. Borrow ideas, **not** its classifier, teacher labels, weights or wholesale corpus by default. If a classifier becomes necessary, train a small bag-of-words/ngram filter from scratch on human labels.
5. Candidate new base text: revision-pinned Wikipedia article text with attribution and share-alike handling [28]; individually verified public-domain book editions, not the entire Gutenberg catalog [29]; explicitly licensed human-authored documentation. Historical books alone will skew chat toward literary completions. Recent web text needs special scrutiny for unmarked AI authorship.
6. A first mid-training bridge can use 50% cleaned prior corpus, 25% newly sourced expository text and 25% human dialogue/instructions by **tokens**, adjusted to available compliant data without extreme oversampling. This is an experiment proposal, not a literature-optimal ratio. Use ordinary next-token loss here; follow with assistant-masked SFT/grounding. If high-quality dialogue is scarce, lower its mix rather than repeating it dozens of times.
7. Prepare tokenized/memory-mapped shards before paid/quota-limited GPU time; shuffle reproducibly. A 2–8 CPU-hour initial preparation budget is only a placeholder depending on volume, disk and implementation. Start with a sample and record actual cost. No preparation/training jobs were run for this research.

Keep a clean resumable base checkpoint and derive serving branches from it. Continuing ordinary LM training on the only chat-tuned checkpoint may erase behavior. Compare base+the **same** SFT/grounding data against the original base+SFT/grounding to isolate whether extra base tokens helped.

## 4. Optimization: cooldown and correctness before exotic optimizers

The WSD/cooldown study is particularly relevant: experiments span 33M–360M, including a 360M model with 24 layers, width 1,024 and 16 heads [15]. Constant LR followed by cooldown can match carefully tuned cosine schedules while allowing an extendable base run. It does not guarantee a particular JARVIS loss reduction.

### Practical baseline

- Preserve working AdamW optimizer state for continued pretraining. Record the actual current LR, betas, decay, effective batch and cumulative tokens first. Starting from zero optimizer state or a heavily cooled LR is a different experiment.
- A conventional reference is AdamW betas `(0.9, 0.95)`, weight decay `0.1` excluding biases and normalization parameters, clip 1.0 [15]. Do not silently replace stable existing settings with every number in this report.
- Use warmup–stable–decay: short warmup when a new stage genuinely requires it, stable segment, then cooldown over the last 10–20% of a token block to a small floor, initially 5–10% of peak. Compare with cosine at the same peak/batch/data. Do not restart a full warmup at every eight-hour session.
- Save **pre-cooldown** base continuation and **cooled** evaluation/serving branches. If budget allows higher LR, a small 1.5× peak-LR pilot with warmup and a matched baseline is more defensible than blindly copying SmolLM2's `3e-3` from a different training setup [4].
- Checkpoint weights, optimizer, scheduler, global step/**tokens**, RNG, AMP scaler, data shard/cursor and shuffle state. Test an interrupted resume in a later approved run: no replaying initial shards and no silent LR reset. Checkpoint often enough for Kaggle interruption risk, especially before session end; choose the interval based on save cost.
- On T4, FP16 AMP with dynamic loss scaling and FP32 optimizer/master state is the natural baseline; keep numerically sensitive reductions/softmax/loss safe. Do not assume native BF16/FP8 or H100 kernels. Validate logits/loss before any precision change.
- Benchmark one vs two GPUs, microbatch sizes and accumulation. Two T4s need not yield twice the throughput; DDP communication and data loading can dominate at this size. Use a supported efficient attention kernel only after checking T4 support, masking correctness and measured benefit. Compile cost must amortize within an eight-hour session. Gradient checkpointing is a memory tradeoff, not free speed.

### Alternatives, ranked below the baseline

**Muon:** credible, useful controlled experiment, not the first switch. Use Muon only for appropriate hidden 2-D weight matrices; embeddings/output and scalar/vector parameters stay with AdamW [16]. Newton–Schulz/precision overhead and state reset matter on T4. Test numerical stability and equal-token **and equal-wall-time** quality. No warranted “1.5× faster on your model” claim. The current nanoGPT speedrun repo targets H100-class hardware and includes substantial architecture/data/kernel changes; its FineWeb loss is not comparable to this tokenizer's 3.21 [16].

**Lion:** saves one FP32 moment relative to two-moment AdamW, about 1.28GB across 319M parameters in idealized accounting—not half of total training memory. Its documented LR is usually 3–10× smaller, with 3–10× higher weight decay; swapping it in at the same LR is not a fair test [17]. Lower priority unless optimizer memory limits useful batch size.

**Z-loss:** PaLM uses `1e-4 * log(Z)^2` to stabilize softmax normalization [18]. Consider only if actual logit drift/overflow motivates it. It is not a conversation skill or guaranteed loss improvement. Report ordinary CE separately from auxiliary loss. Diagnose overflow, data and LR first.

**Curriculum/tutor:** optional after basic SFT. Start short/easy examples, then longer context/distractors, but compare to shuffled training on identical human data and token budget. BabyLM curriculum work illustrates that schedules require empirical validation rather than universal benefit [22]. The earlier unsupported tutor result at 161k parameters is negative evidence for that tested setup; it neither proves failure at 319M nor supports a new success claim. A human tutor selecting existing licensed examples is allowed. An external LLM tutor generating explanations/labels is not. Use 2–3 seeds only if affordable; one noisy run is not a discovery.

## 5. Human feedback: correction SFT first, DPO only with valid data

A web-chat thumbs-up/down is useful error triage, but is **not automatically a DPO pair**. DPO needs a chosen and rejected response to the **same prompt** [20]. Record which checkpoint/context produced an answer and distinguish “wrong fact,” “ignored context,” “too long” and “style preference.” Obtaining or enabling logging/retention requires separate approval; nothing is enabled here.

Under the present strict rule, even **Lanner's own model-generated response** cannot be used as a training target or rejected DPO response without later permission. Human approval of a generated sentence does not make it human-written. Instead:

1. Collect 100–500 independently human-authored corrections or canonical style examples; obtain explicit ownership/consent and an open license suitable for this project. Do not train on private third-party chat by default. Redact secrets and personal data.
2. SFT those human replies with a larger licensed human replay set; keep a topic/session-held-out test. Tiny correction corpora need early stopping, not many repeated epochs.
3. Only if useful same-prompt **human/human** pairs accumulate (e.g. carefully audited ranked OASST siblings, or human-written alternatives), pilot DPO on 2–5k pairs. Keep the reference as a frozen copy of the **own** SFT checkpoint; cache reference log-probabilities if useful for memory. Start with a conservative single-epoch development experiment, LR `1e-6`–`5e-6`, beta `0.1`–`0.5`; these are candidate ranges, not established optima for 319M.
4. Prefer a factual correction rubric over popularity voting. Test length bias, sycophancy, over-abstention and factual regression. Preference tuning does not create reliable truth judgments.

For opinions/personality, supply a compact human-authored canonical stance/style policy as context and use human-written examples. Do not teach invented personal experiences, secret knowledge or claims of performed actions. Keep stance preferences separate from factual evidence and permission rules.

### Rejection sampling, self-training and self-play

RAFT/reward-ranked fine-tuning samples model responses, selects high-reward ones and trains on them [21]. A deterministic JARVIS verifier could rank exact copy/arithmetic outputs without another LLM; **nevertheless, the resulting text is self-generated and violates today's human-written-only rule. Defer all such training pending explicit approval.** Generic conversation self-play is especially weak here: two copies do not manufacture reliable new knowledge.

If that constraint later changes, restrict a pilot to mechanically checkable tasks, sample 2–4 candidates, verify exact answers/units, retain human replay and manually audit selected results. Do not let a verifier reward unsupported but high-overlap text, always abstaining, or exploiting format loopholes. Using a verifier to select an inference response without training is a different technique and is not distillation, but requires latency/coverage evaluation; it is not an action authorized by this report.

## Data and licensing gates

A dataset license label is a starting point, not legal clearance for every underlying quotation, contributor, model artifact or redistributed output. Preserve attribution/notices, respect share-alike and record transformations. Whether particular trained weights trigger derivative-work obligations can be legally unsettled; obtain legal review before distribution rather than asserting “CC BY-SA has no effect on weights.” No corpus has been downloaded or cleared here.

| Source | Checked provenance/license | Default decision |
|---|---|---|
| OASST1 [6] | Apache 2.0 card; human and synthetic messages; full paper distinguishes them | Use only audited human subset and human ancestors; not all OASST indiscriminately |
| Dolly-15k [7] | CC BY-SA 3.0; human employees; generative AI explicitly forbidden during collection | Strong human SFT candidate; preserve attribution/share-alike, inspect context rights and errors |
| Taskmaster-1 [8] | CC BY 4.0; 13,215 dialogues, including 7,708 written self-dialogues | Candidate, favor written part; remove misleading action-completion behavior |
| Wizard of Wikipedia [9] | CC BY 4.0 official task license; human dialogue with checked evidence | Strong grounding candidate; retain underlying Wikipedia attribution/license information |
| SQuAD 2.0 [10] | CC BY-SA 4.0; 100k original questions plus 50k+ human unanswerables | Strong extractive/abstention candidate; preserve provenance and correct cropping |
| E2E NLG cleaned [11] | CC BY-SA 4.0; human structured-data verbalizations; 33,525 training rows | Candidate for exact slots, not general conversation |
| DailyDialog [12] | Human dialogues; card says CC BY-NC-SA 4.0; crawled original sources | Exclude by default: noncommercial restriction and underlying provenance need deliberate review |
| Reddit/ELI5/Pushshift-derived text [13] | Current Reddit terms reserve user content rights and restrict AI training absent permission | Exclude without explicit applicable rights; software/API availability is not a content license |
| FineWeb/FineWeb-Edu [3] | Web dataset/database license is not per-page open licensing; Edu classifier uses outside models | Methodology only by default; not an approved source/filter under these constraints |
| TinyStories / Cosmopedia / SmolTalk / UltraFeedback [4,5] | Synthetic stories/instructions or AI preference labels | Exclude training content and teacher/classifier weights |
| Wikipedia [28] | Article text generally CC BY-SA 4.0/GFDL with exceptions and attribution rules | Revision-pinned text candidate after human/provenance and exception audit; not all media/quotations |
| Gutenberg [29] | Many works unrestricted in the US, some copyrighted; jurisdiction/edition/trademark rules | Only individually verified eligible editions, not a blanket corpus assumption |
| OpenStax [14] | April 2026 notice: updated/new releases moving to CC BY-NC-SA, with exceptions; valid older licenses remain | Do not assume current books are CC BY; pin a clearly eligible edition or exclude |

A “no synthetic” metadata filter is not perfect provenance. Favor pre-generative-AI snapshots and curated human collection processes when possible, but do not claim that a date alone proves authorship. This report itself is AI-written research, **not approved training data**.

## Compute reality and an achievable first week

Let `r` be aggregate input-token throughput across both GPUs; raw wall hours are `processed_tokens / (3600*r)`. Input tokens include masked SFT prompts because they still cost computation; the number of assistant-loss tokens is separate. Preference learning needs additional chosen/rejected/reference passes and is not priced by ordinary LM throughput alone.

| Assumed two-T4 aggregate rate; NOT measured | Raw tokens in 8 wall hours | 50M-token block, raw wall hours |
|---|---:|---:|
| 1,000 tokens/sec | 28.8M | 13.9 |
| 3,000 tokens/sec | 86.4M | 4.6 |
| 6,000 tokens/sec | 172.8M | 2.3 |

Allow another 10–20% of session time for evaluation, checkpointing, startup/compilation and interruptions; poor kernels or data loading can make this worse. At 3,000 tokens/sec, the additional 5.99–6.18B exposures to approach the Chinchilla reference take roughly **554–573 dual-T4 wall hours before overhead**. At 30 notebook-wall-hours/week that is roughly 19 weeks; at 30 summed physical GPU-hours/week and two GPUs it is roughly 37–38 weeks. Kaggle quota accounting and the user's actual allowance must be verified; these are alternative accounting scenarios, not a claim about the current account. Faster/slower throughput changes everything proportionally.

A conservative **proposed** first-week allocation, assuming 30 summed GPU-hours: 0.5 wall hour baseline/profiling, 2.5 chat SFT, 3 grounding, 6 clean base continuation and 2 evaluation/reserve = 14 dual-GPU wall hours / 28 physical GPU-hours. Split into sessions under eight hours. Data preparation and human evaluation are extra CPU/human work. If throughput is near 1,000, reduce token budgets by two-thirds; do not extend past quota. Defer Muon, DPO and longer context until the direct chat/grounding test is informative. If the base branch helps, apply the frozen post-training recipe in a subsequent allocation rather than claiming an untested serving improvement.

## Context and architecture: what can be changed without discarding the work?

**Keep 512 for the first experiments.** Retrieval can supply compact evidence and explicit state. Training a 512→1,024 extension becomes worthwhile if measured failures arise from missing history/evidence rather than basic language quality.

- First inspect positional encoding; it is not specified in the brief. If the model already uses RoPE, positional interpolation/scaling plus continued training is an established family of methods [19]. Original paper results on 7B–65B models do not guarantee its “1,000 steps” cost or success here.
- If it uses learned absolute embeddings, merely changing `max_seq_len` cannot teach the new rows. Extending/initializing/interpolating positions needs deliberate adaptation and validation. Replacing positional encoding with RoPE is not function-preserving.
- An optional later pilot is 10–30M tokens of mixed 512/1,024 examples, perhaps 2–6 wall hours depending on the longer-context rate; preserve short-context tests. Longer context doubles sequence-length-linear work and KV memory; the attention matrix grows fourfold. Whole-model runtime is not necessarily fourfold, and per-token throughput must be measured.
- Changing width, layer count, head count, MLP activation, LayerNorm/RMSNorm or MHA→GQA is **not a free checkpoint upgrade**. MobileLLM's deep/thin structure, embedding sharing and GQA are useful next-model research, not a reason to rebuild the existing checkpoint [24]. Weight tying changes also alter the current function and require a controlled adaptation, not a config toggle.
- An old 98M checkpoint cannot simply be averaged into the 319M model. Same-architecture checkpoint averaging is a separate, low-priority experiment; it does not merge arbitrary learned abilities.

## CPU speed: useful parallel engineering, not more intelligence

No speed benchmarks or conversions were performed. First check whether inference already uses a correct **KV cache**, inference/eval mode and efficient token-by-token decoding; avoid recomputing the entire prefix for every token. Profile before choosing a quantizer.

1. Establish FP32 reference logits and fixed-prompt outputs. Benchmark prefill, time-to-first-token and decode separately at prompt lengths 64/256/512 and a fixed 64 new tokens; report p50/p95 and 1/2/4/8 threads. Eight threads are not automatically best.
2. Try supported CPU INT8 linear quantization (current torchao exposes dynamic activation/weight INT8 and CPU overflow safeguards [27]); kernel support depends on CPU ISA, tensor shapes and installed versions. FP16 storage is smaller but CPU arithmetic can be slower than FP32. Do not assume the eight-core box has AVX-512/AMX.
3. For a compatible implementation, compare GGUF Q8, then Q5/Q4 only after quality checks [25]. A custom tokenizer/architecture may need a converter and runtime graph work [30]; do not claim llama.cpp will automatically load this checkpoint. Establish pre-quantization conversion logits parity first.
4. Ideal raw weight payloads: FP32 1.276GB; FP16 0.638GB; INT8 0.319GB; INT4 0.160GB (decimal). Actual RAM includes scale/metadata, runtime buffers, embeddings left unquantized and KV cache. With ordinary full MHA and FP16 KV, 24 layers × 512 positions × 1,024 × K/V gives about 50MB KV per sequence, double at 1,024; implementation dtype/layout may differ.
5. A sensible **target**, not a forecast, is at least 1.5× decode speed without a significant grounding/BPB regression. Measure end-to-end controller/verifier latency too. Quantization cannot improve the model's underlying knowledge.

Speculative decoding preserves the target distribution with the correct accept/reject algorithm [26], but reported 2–3× results from a much larger target on different hardware do not establish a CPU gain here. A draft must be another **own** model with compatible tokenizer and high acceptance. A weak 98M book-trained draft could slow a 319M CPU target; do KV cache/quantization first. No outside draft weights.

## What small-model references imply—and do not imply

| Reference | Relevant evidence | Honest interpretation for this project |
|---|---|---|
| Pythia-410M [23] | 24 layers, width 1,024, 16 heads; about 405M total/302M non-embedding parameters; 300B training tokens | Close architectural analogue, vastly more token exposure; base-LM benchmarks are not chat or factual reliability. Do not import weights or compare CE across tokenizers. |
| SmolLM2-360M [4] | 4T pretraining tokens; 135M version 2T; 1.7B version 11T; data mixing and cooldown study | Small models benefit from much more data and suitable post-training, but their synthetic instruction mixes violate this project's rules. No claim that a 10M-token SFT recreates its quality. |
| TinyStories [5] | Very small models can produce coherent restricted-domain stories | Narrow-domain competence is possible; the dataset is GPT-generated and excluded. Story fluency is not robust conversation or reasoning. |
| MobileLLM [24] | Sub-billion architecture research and benchmark gains at 125M/350M | Useful for a future architecture only; benchmark improvements are not a drop-in continued-training recipe. |
| nanoGPT speedruns [16] | Highly optimized training experiments with changing methods/hardware | Borrow tested engineering ideas selectively. Hardware records and FineWeb CE are not performance predictions for two T4s and this BPE. |

**Ceiling:** a 319M model on this budget should not be expected to match ChatGPT's general knowledge, robust multi-step reasoning, long-context tracking or nuanced open-ended conversation. A narrower voice that gives short relevant replies, preserves supplied facts, asks for missing information and abstains gracefully is a realistic engineering objective—but must be demonstrated on held-out human evaluation. Better retrieval does not repair every comprehension failure.

## Evaluation and promotion protocol

Do this before large token expenditure; no external LLM judge or teacher.

- Freeze independent, **human-authored** evaluation: for example 200 multi-turn conversations and 200 answerable + 100 unanswerable grounding cases, with held-out topics/entities and human-created counterfactual/fact-swap controls. These are proposed sample counts, not datasets created here. Keep final test items unseen while tuning. Existing visible regression examples are valuable red flags, not evidence of generalization.
- Compare: current base; current base+human SFT; plus grounding; clean continued base+**identical** SFT/grounding; and actual JARVIS rule-only fallback. Keep prompt format, decoding, seeds, context limits and evaluation data constant. Save exact model/code/data hashes and exposure counts. Base loss does not substitute for generated chat testing.
- Conversation: human 0–2 relevance/coherence rubric, correct references to prior turns, topic changes, unnecessary verbosity, repetition and EOS behavior. Use blinded paired comparisons and report wins/ties/losses with sample sizes and confidence intervals, not only cherry-picked transcripts.
- Grounding: exact match/F1 for spans, names/numbers/units/slot error, human supported-claim precision, confident-wrong count, unanswerable precision/recall and answer coverage. Match coverage when comparing hallucination rates; otherwise always-abstain can appear “safe.” Counterfactual controls test whether answers follow supplied facts rather than memorized priors. Evaluate actual retrieval noise and irrelevant instructions inside retrieved documents.
- BPB: fixed UTF-8 bytes, identical conditioning/masks and the same held-out corpus. CE comparisons require the same tokenizer and tokenization/preprocessing. Report domain losses separately so improvements on books cannot hide a chat regression.
- Performance: raw LM and final guarded-system quality, fallback rate, latency, CPU RAM and training tokens/sec. Quantized/unquantized tests must use the same prompts and decoding.
- Promote only after the prespecified target and critical regression gates pass on the actual build, with no observed increase in confident factual errors. This is a practical gate, not statistical proof of safety: zero errors on 100 cases still permits roughly a 3% upper 95% error bound by the rule of three. Results here remain **unmeasured**.

## Evidence register and checked links

Primary paper/project/card links below were opened during this research on November 9, 2026 unless explicitly described otherwise. Dataset counts refer to their cited releases, not the usable English/human subset after filtering. Repository main branches and licenses can change; record commit/revision/license snapshots before future use. The report distinguishes literature findings from proposed JARVIS-specific recipes; it has not replicated any paper.

1. Hoffmann et al., **Training Compute-Optimal Large Language Models (Chinchilla)**, 2022. https://arxiv.org/abs/2203.15556 — compute-optimal scaling; 20× parameter reference is approximate.
2. Muennighoff et al., **Scaling Data-Constrained Language Models**, 2023, revised 2025. https://arxiv.org/abs/2305.16264 — repeated epochs, diminishing returns and data/compute tradeoffs across hundreds of runs.
3. Penedo et al., **The FineWeb Datasets**, 2024. https://arxiv.org/abs/2406.17557 — filtering/dedup ablations and FineWeb-Edu teacher/classifier provenance; results at larger training budgets do not transfer numerically.
4. Allal et al., **SmolLM2**, 2025. https://arxiv.org/html/2502.02737 — small-model training scale, cooldown and post-training mixtures; excluded synthetic components.
5. **TinyStories dataset card**, authors' repository. https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/README.md — explicitly GPT-3.5/GPT-4 generated; not eligible. Paper bibliographic pointer: https://arxiv.org/abs/2305.07759 (search checked).
6. **OASST1 card:** https://huggingface.co/datasets/OpenAssistant/oasst1/blob/main/README.md and Köpf et al., **OpenAssistant Conversations**, https://arxiv.org/html/2304.07327v2 — Apache 2.0, human/synthetic distinction, tree fields and SFT masking. Card's ready subset has 84,437 train + 4,401 validation messages; these are messages, not conversations. Full paper reports 161,443 messages, 8,576 synthetic.
7. **Dolly-15k card.** https://huggingface.co/datasets/databricks/databricks-dolly-15k/blob/main/README.md — human employee collection, generative-AI exclusion and CC BY-SA 3.0.
8. **Taskmaster-1 official README/license.** https://raw.githubusercontent.com/google-research-datasets/Taskmaster/master/TM-1-2019/README.md — written/spoken collection and CC BY 4.0.
9. **Wizard of Wikipedia project:** https://parl.ai/projects/wizard_of_wikipedia/ ; official task license: https://raw.githubusercontent.com/facebookresearch/ParlAI/main/parlai/tasks/wizard_of_wikipedia/README.md — human evidence-grounded dialogue, CC BY 4.0.
10. **SQuAD official site.** https://rajpurkar.github.io/SQuAD-explorer/ — human extractive and adversarial-unanswerable questions, CC BY-SA 4.0.
11. **Cleaned E2E NLG card.** https://huggingface.co/datasets/tuetschek/e2e_nlg_cleaned/blob/main/README.md — structured slots/human references and CC BY-SA 4.0.
12. **DailyDialog card.** https://huggingface.co/datasets/li2017dailydialog/daily_dialog/blob/main/README.md — CC BY-NC-SA 4.0; original project URLs returned 404 during checking, so use the card for the stated caveat, not an assumption that original rights were reverified.
13. **Reddit Data API Terms**, revised July 20, 2026. https://redditinc.com/policies/data-api-terms — user content rights and AI-training permission restrictions; not a substitute for reviewing a particular dataset's permissions.
14. **OpenStax licensing update**, April 22, 2026. https://openstax.org/blog/openstax-licensing — new/updated releases moving to CC BY-NC-SA with exceptions; legacy licenses remain applicable to qualifying old editions.
15. Hägele et al., **Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations**, 2024. https://arxiv.org/html/2405.18392 — constant LR + cooldown, 33M–360M; especially relevant model dimensions.
16. **Muon official repo:** https://raw.githubusercontent.com/KellerJordan/Muon/master/README.md ; **modded-nanogpt:** https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/README.md — parameter grouping, implementation and hardware-specific speedrun context; do not infer T4 gains.
17. **Lion official implementation/README.** https://raw.githubusercontent.com/google/automl/master/lion/README.md — optimizer memory and LR/decay conversion guidance.
18. Chowdhery et al., **PaLM**, 2022. https://arxiv.org/abs/2204.02311 — section 5 auxiliary z-loss coefficient and stability rationale; not a small-chat-model efficacy experiment.
19. Chen et al., **Extending Context Window of Large Language Models via Positional Interpolation**, 2023. https://arxiv.org/abs/2306.15595 — RoPE context adaptation, studied on substantially larger models.
20. Rafailov et al., **Direct Preference Optimization**, 2023. https://arxiv.org/abs/2305.18290 — paired preferences and reference policy; original generated-text/judge pipelines are not approved training data here.
21. Dong et al., **RAFT: Reward rAnked FineTuning**, 2023. https://arxiv.org/abs/2304.06767 — own-policy sampling + reward selection is still generated-text training; deferred.
22. **BabyLM Challenge: Curriculum learning based on sentence complexity approximating language acquisition**, Oba et al., BabyLM/CoNLL, 2023. https://aclanthology.org/2023.conll-babylm.25/ — limited curriculum evidence, not a universal result or endorsement of LLM-simplified data.
23. **Pythia-410M official card.** https://huggingface.co/EleutherAI/pythia-410m — model dimensions and 300B-token training reference. No unverifiable benchmark numbers reproduced.
24. Liu et al., **MobileLLM**, ICML 2024. https://proceedings.mlr.press/v235/liu24ce.html — sub-billion architecture evidence; not checkpoint-compatible upgrades.
25. **llama.cpp quantization documentation.** https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/quantize/README.md — quantization/evaluation workflow and accuracy tradeoff.
26. Leviathan et al., **Fast Inference from Transformers via Speculative Decoding**, ICML 2023. https://proceedings.mlr.press/v202/leviathan23a.html — distribution-preserving algorithm; reported speedups are hardware/target-specific.
27. **torchao INT8 configuration reference.** https://docs.pytorch.org/ao/main/api_reference/generated/torchao.quantization.Int8DynamicActivationInt8WeightConfig.html — dynamic INT8 linear quantization, granularities and reduced range for CPUs without VNNI; API/hardware support must be checked at implementation time.
28. **Wikipedia copyright/reuse rules.** https://en.wikipedia.org/wiki/Wikipedia:Copyrights — attribution, share-alike, non-free exceptions, source-specific issues.
29. **Project Gutenberg license guidance.** https://www.gutenberg.org/policy/license.html — individual-book and jurisdiction caveats; some books are restricted.
30. **llama.cpp: add a new model architecture.** https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/development/HOWTO-add-model.md — conversion, tokenizer/tensor mapping and graph support can be required for a custom model.

## Decision

Approve small, measurable human-only experiments before a long continuation run. Recommended research outcome: **human chat SFT → grounded SFT → clean token expansion → reliable cooldown/resume → human correction/preferences**. Keep generation short and the rule/retrieval system authoritative. No recommendation here requires another model's weights, answers, teacher labels or APIs; several fashionable alternatives are explicitly excluded or deferred for that reason.
