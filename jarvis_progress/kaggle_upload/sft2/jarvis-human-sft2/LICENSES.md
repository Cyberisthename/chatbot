# Licenses and human provenance — jarvis-human-sft2 (round 2). Preserve with any derived copy.

Selected/reformatted HUMAN-written text only. No pretrained model, classifier, embedding, teacher/API, synthetic paraphrase,
generated persona, or assistant-written target was used. Selection used only regexes, lexical overlap and the owned BPE tokenizer.
Files in this dataset are CHANGED relative to the originals (selected turns, reformatted into FACTS/HISTORY/USER/JARVIS, tokenized).

- **OpenAssistant OASST2 (LAION / OpenAssistant contributors; 2023-11-05 ready trees): Apache-2.0.** Card: OASST2_README.md; license text: APACHE_2_0.txt.
  Target AND every ancestor: synthetic=false, empty model_name, English, review_result=true, deleted=false. Targets: quality>=0.5, rank 0/unspecified,
  spam/pii/not_appropriate = 0. Messages already used in round 1 (OASST1) are excluded; trees keep their round-1 split. https://huggingface.co/datasets/OpenAssistant/oasst2
- **Topical-Chat (Gopalakrishnan et al., 2019; Copyright Amazon.com, Inc. or its affiliates): CDLA-Sharing-1.0.** Full agreement: TOPICALCHAT_DATALICENSE.txt; README: TOPICALCHAT_README.md.
  Human-human MTurk conversations; only opening/closing exchanges are used; reading sets (Washington Post / Reddit / Wikipedia) were NOT built or used.
  CDLA-Sharing: if this data or enhanced data is published it must stay under CDLA-Sharing-1.0 with attribution and notice of changes. https://github.com/alexa/Topical-Chat
- **Wizard of Wikipedia (Dinan et al., ICLR 2019; Facebook/Meta ParlAI): CC-BY-4.0.** License: WOW_LICENSE_DOCUMENTATION.txt; README: WOW_README.md.
  The knowledge sentences are Wikipedia text (Wikipedia editors and contributors, CC BY-SA). Archive sha256 2a549627a83fea745efa2076a41d1c0078ad002ab2b54eae6a4e3d3d66ae24b7 matches ParlAI build.py.
  https://parl.ai/projects/wizard_of_wikipedia/
- **EmpatheticDialogues (Rashkin et al., ACL 2019; Facebook/Meta), as distributed by ParlAI: CC-BY-4.0** per ParlAI's task README and LICENSE_DOCUMENTATION (ED_README.md, ED_LICENSE_DOCUMENTATION.txt);
  Meta's ParlAI maintainers stated in Dec 2021 that they relicensed several datasets under more liberal (commercial-use) terms. **CAUTION: the original GitHub repo (facebookresearch/EmpatheticDialogues) still carries CC BY-NC 4.0.**
  Archive sha256 56f234d77b7dd1f005fd365bb17769cfe346c3c84295b69bc069c8ccb83be03d matches ParlAI build.py. Human MTurk listener replies only. If Lanner prefers to avoid the ambiguity, rebuild with SFT2_USE_ED=0.
- **Round-1 replay** comes from the separately attached, unchanged `lanneryen/jarvis-human-sft` (OASST1 Apache-2.0, Taskmaster-1 CC-BY-4.0, Dolly-15k CC-BY-SA-3.0, SQuAD2 CC-BY-SA-4.0).

Mixed licenses incl. share-alike (CC BY-SA via Wikipedia text, CDLA-Sharing): keep the Kaggle dataset PRIVATE and label it Other/mixed — not CC0/Apache-only.
No legal clearance of derived weights is asserted. EXCLUDED: ESConv (CC BY-NC), DailyDialog (CC BY-NC-SA), PersonaChat/BlendedSkillTalk (unclear),
any synthetic corpora (SODA, SmolTalk, UltraChat…), JARVIS logs and all model outputs.
