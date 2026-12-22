# JARVIS human SFT pilot

Prepared locally; not uploaded and not trained. Own 16k tokenizer only; 512-token model context. Inputs are uint16 token arrays of width 513 and boolean assistant-target masks. The trainer shifts IDs/masks once to predict next tokens. User, facts, history and padding have zero loss; only the unchanged human answer and EOS have loss. Audit every retained answer in examples.jsonl.gz; SHA-256/source IDs/license travel with each row.

Serialization: FACTS: <retained source text, otherwise empty> / optional HISTORY: <human prior turns> / USER: <human question> / JARVIS: <unchanged human target>. Headings/role renaming/EOS are mechanical structure, NOT a synthetic response. Entire trees/conversations/articles are split before windows; long exact duplicate input components are kept together. Semantic near-duplicate clustering is not claimed. Target length caps are 192 tokens for OASST, 96 for others; complete answers only, no chopped targets.

Human persona/style targets: NONE available, NONE invented. Unanswerable target prose: NONE invented; SQuAD unanswerables excluded in this pilot. Grounding is answerable/extractive, not a guarantee of factual restraint. Transaction confirmations, obvious outside-model identities, URLs/emails/long digit strings and other flagged sensitive text are filtered. Curation is not a comprehensive safety or authorship audit.
