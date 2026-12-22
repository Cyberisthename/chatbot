# Human-dialogue data: licensing and provenance review

Reviewed November 9, 2026, America/New_York (ET). This is a plan, not a downloaded training corpus or a legal opinion. No SFT examples were generated or used, and no training was started.

| Candidate | Evidence opened this turn | Decision |
|---|---|---|
| Taskmaster-1 | Official Google README explicitly licenses data CC BY 4.0 and describes 5,507 human Wizard-of-Oz and 7,708 human-written self-dialogues (13,215 total). | Strong initial candidate; preserve author attribution and license. Treat all role-play actions as fiction; remove successful booking/payment claims without real tool evidence from JARVIS-style targets. |
| Taskmaster-2 | Official README explicitly licenses data CC BY 4.0; 17,289 dialogues, crowdsourced human user + human assistant, even though assistant text was spoken with TTS. | Strong initial candidate. Human-written text remains human-written when delivered by TTS. Remove/mark outdated factual details and action claims. |
| OpenAssistant OASST1 | Official dataset card says Apache 2.0 and describes a human-generated conversation corpus, **but its schema and example explicitly include `synthetic: true` and `model_name`**. | Use only explicitly `synthetic == false`, empty/null `model_name`, nondeleted, accepted, English, high-quality turns. Reconstruct whole trees and require every retained ancestor and target to be human, not just the final answer. Exclude unknown provenance. Preserve Apache notice. General description alone does NOT guarantee every message is human-authored. |
| DailyDialog | Dataset card: human-written dialogues; license **CC BY-NC-SA 4.0**; 11,118 train, 1,000 dev, 1,000 test dialogues. | Research/noncommercial candidate only; preserve attribution and share-alike conditions. Not permissive for unrestricted commercial release. Prefer keeping it separate or exclude from a broadly deployable first model until intended use and obligations are resolved. |
| PersonaChat | Original ParlAI task README and dataset card identify paired crowdworkers pretending assigned personas. The opened variant does **not** show a clear data license. | **Not cleared for training yet.** Verify original data's specific license/terms (not just ParlAI code's license) before ingestion. Use human transcript only, no retrieved candidates or model-generated self-chat. Avoid teaching JARVIS that fictional biographies are its real identity. |
| JARVIS persona/style set | User's requested identity and behavior specification can be written as design documentation now. | Under the no-distillation constraint, training responses must be authored by Lanner/another human, or receive separate explicit permission for bot-generated training text. “A persona set we write” must not silently become another model's synthetic assistant responses. We created no such corpus in this assessment. |

## Existing local material: do not silently reuse

- `bundle_medium/meta.json` describes **195,999,745 total training tokens in a mixture**, not 196M tokens exclusively from FineWeb-Edu. Other inputs include legacy chatbot training JSONs, brain-adapter QA, knowledge passages and oversampled casual chat.
- Existing prep code reads `brain_adapter_pkg/dataset/eval.jsonl` along with train/all_qa. A file being called “eval” does not make it held out after ingestion. Exclude all current evaluation records and split new corpora by document/conversation/tree BEFORE tokenization, oversampling and packing.
- Existing splits are suffixes of concatenated token streams. Chat examples are copied before the split. Document overlap and duplicates are not audited. Existing bundle loss should not be sold as independent generalization evidence.
- Existing `scripts/distill_chat.py` loads a Qwen teacher; a historical `logs/distill_chat.log` records an attempted run ending with EXIT 143. **Neither was run in this assessment.** The present `distill/chat_sft.jsonl` and `cot_errorfix.jsonl` each have 1,065 rows with provenance `teacher: programmatic` / `programmatic-fact-template`, not Qwen outputs. The old log does not prove those current files contain teacher output, nor prove that the assessed checkpoint used teacher text.
- The visible pretraining loader does not directly ingest `distill/`, but provenance of inherited legacy JSONs and casual-chat examples is not fully established. Do not promise that historical training data was exclusively human-authored without auditing it.
- Keep all these files intact; exclude unapproved/unknown synthetic sources from any future human-only SFT. Do not load pretrained weights or copy another model's answers. Programmatically generated math/template examples are also excluded from the first human-only chat mixture unless separately agreed.
- FineWeb-Edu's dataset-level ODC-By declaration is not a blanket warranty of the rights to every scraped underlying webpage. Preserve attribution and audit intended uses. Institutional/Harvard restricted books stay out of uploaded datasets.

## Sources opened

- https://raw.githubusercontent.com/google-research-datasets/Taskmaster/master/TM-1-2019/README.md
- https://raw.githubusercontent.com/google-research-datasets/Taskmaster/master/TM-2-2020/README.md
- https://huggingface.co/datasets/OpenAssistant/oasst1/blob/main/README.md
- https://huggingface.co/datasets/daily_dialog/blob/main/README.md
- https://raw.githubusercontent.com/facebookresearch/ParlAI/main/parlai/tasks/personachat/README.md
- https://huggingface.co/datasets/bavard/personachat_truecased/blob/main/README.md
- https://parl.ai/projects/convai2/
