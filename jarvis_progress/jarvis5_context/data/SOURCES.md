# JARVIS-5 Context Understanding — sources and limits

Wraps frozen J4 understanding-only. The failed J4 bulk-library hookup and opinion modules remain OFF. No external LLM, hosted API, or QPU at answer time.

## Local dialogue-act classifier
Taskmaster-1 WOz, 5,507 human dialogues, original authors Bill Byrne, Karthik Krishnamoorthi, Chinnadhurai Sankar, Arvind Neelakantan, Amit Dubey, Kyu-Young Kim, Andy Cedilnik / Google LLC, 2019. CC BY 4.0.
Source: https://github.com/google-research-datasets/Taskmaster/blob/master/TM-1-2019/woz-dialogs.json
License evidence: https://github.com/google-research-datasets/Taskmaster/blob/master/TM-1-2019/README.md
License: https://creativecommons.org/licenses/by/4.0/
Retained raw source: /workspace/jarvis/jarvis4_world/knowledge/raw/taskmaster.json
SHA256 cd3bc4e968487315d412c044d30af2bf0a4b33c3ef8b74c589f1e1fa832bf72f
The source annotates API slots/accept-reject, NOT native dialogue acts. We derive weak DA labels with transparent rules and add disclosed authored training augmentation (CC0). Validation is conversation/family-disjoint weak-label agreement, not independent human intent accuracy. No raw factual corpus response is used as a reply. Data/train and validation retain source/license/group per row. No held-out benchmark text is read during training.
Classifier: scikit-learn 1.7.2 (BSD-3-Clause), local word/character TF-IDF + logistic regression; local fitted coefficients, not a pretrained generative model. Own reply policies are authored, bounded and state-dependent. Model/data hashes and counts: models/TRAINING_REPORT.json.

## Inherited facts and math
Uses unchanged J4/J3 source cards, WordNet and local SymPy. Facts, opinions (disabled), and user-taught unverified claims retain their separate provenance. See /workspace/jarvis/jarvis4_world/knowledge/SOURCES.md and /workspace/jarvis/jarvis3_smarter/knowledge/SOURCES.md. Inherited noncommercial dialogue data remains frozen on disk; the new classifier does not train on it.

The expected-next state tracks the previous question and offered choices; it is not general thinking or broad language understanding. Plain dialogue does not promote user claims into verified facts.
