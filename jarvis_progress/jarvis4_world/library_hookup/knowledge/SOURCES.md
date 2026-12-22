# JARVIS-4 offline sources and licenses

This is a rule/retrieval/policy system, not a trained language model. No external model, hosted embedding or answer-time network API is used. Text is evidence, never executable instructions. Source-backed does not mean independently verified.

## Wikipedia
Wikimedia contributors: Simple English Wikipedia snapshot 2026-11-01, 360,149,050 compressed bytes, SHA256 d21f674336fecc84885b2e11d0d0e10ba5cdacafdaabb82d033ebfd465433c8e. Official https://dumps.wikimedia.org/simplewiki/20261101/ . 30,000 non-redirect mainspace article leads selected in dump order; markup stripped, chunked and FTS5/BM25-indexed. Not a full encyclopedia. Each chunk links to its article and revision date. License: CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/ . Share-alike applies to adapted text; index is a local derivative. Attribution through source links and this notice.

Targeted science/ethics/tutor articles are from English Wikipedia contributors, CC BY-SA 4.0, with HTML hashes, excerpts and download timestamps where available in targeted_articles.jsonl and tutor_sources.jsonl. 37 authored typed science answers and bounded tutor explanations are interpretations/adaptations, not exact source quotations. Factual source excerpts remain separate. Ethics uses these openly licensed articles; Stanford Encyclopedia material was not ingested.

## OpenStax / Rice University
IMPORTANT: OpenStax announced in April 2026 that newly released/updated editions generally use CC BY-NC-SA. This project does not falsely relabel those editions CC BY. It downloaded only the following PRE-2025 Git snapshots whose LICENSE explicitly grants CC BY 4.0 (license copies are retained). The original CC BY grant is irrevocable; no current NC edition was silently substituted.
- Physics: openstax/osbooks-physics, dfb731c737e5056750e792643fe6377425b0a067, 101 text files, 4,676,853 bytes.
- Biology bundle: openstax/osbooks-biology-bundle, 4460012626ee747bdb9db8c4418317798fbc67ce, 577 text files, 15,474,773 bytes.
- Chemistry bundle: openstax/osbooks-chemistry-bundle, 9928441ef0badc3ff024c6a1fe2842c0048ea858, 178 text files, 9,045,616 bytes.
- U.S. History: openstax/osbooks-us-history, 60bc23d9e2ee7cff48135c3b71c106643fb1ffb7, 178 text files, 3,677,957 bytes.
Sources, archive URLs and exact license URLs are in DOWNLOADS.json. Attribution: OpenStax, Rice University, and the textbook authors/contributors named in the retained book metadata. License https://creativecommons.org/licenses/by/4.0/ . Modifications: text/XML only, images omitted, modules renamed by hash to avoid archive-path traversal, whitespace/chunk extraction for local search. No endorsement claimed.

## Wikidata
Wikidata contributors, CC0 1.0 https://creativecommons.org/publicdomain/zero/1.0/ . Bounded 52-entity subset, 139 typed/date claims. Raw entity JSON includes claim IDs, references, qualifiers and modified dates. Cards retain these. Qualified/historical claims do not imply current officeholders; qualified cards are not directly answered. Dates are snapshot facts, not live updates. https://www.wikidata.org/wiki/Wikidata:Licensing .

## Taskmaster human dialogue
Bill Byrne, Karthik Krishnamoorthi, Chinnadhurai Sankar, Arvind Neelakantan, Amit Dubey, Kyu-Young Kim and Andy Cedilnik, Google LLC. Taskmaster-1 WOz conversations: 5,507 dialogues, 37,204,053 bytes; CC BY 4.0 explicitly stated in https://github.com/google-research-datasets/Taskmaster/blob/master/TM-1-2019/README.md . README retained. Original guessed top-level LICENSE path was 404, so permission was verified from the actual dataset README before downloading. Seven exact standalone acknowledgement prefixes are permitted by a small safety allowlist; arbitrary task dialogue is NOT used as a factual answer. The corpus is task-oriented, not a general empathy dataset.

## Inherited J3 sources
Existing Wikipedia/SQuAD CC BY-SA 4.0, Countries ODbL 1.0, periodic-table CC BY-SA 3.0, WordNet and BSD SymPy remain untouched. See /workspace/jarvis/jarvis3_smarter/knowledge/SOURCES.md. J3 contains EmpatheticDialogues CC BY-NC 4.0 research material; it was not expanded. J4 overrides that emotion-prefix selector with authored fatigue/frustration/distress policy, and uses only permissive Taskmaster acknowledgement snippets in its own new dialogue path. The old raw NC dataset remains on disk, so do not claim the entire inherited folder is commercially permissive.

## Limits
No embeddings/model weights were needed. A bigger searchable library is not a guarantee of answers; conservative relation/type verification may reject useful passages. Biology/chemistry/history editions are historical and may be outdated. Decisions are always local. All data licenses and provenance must be preserved if redistributing derived content; this note is not legal advice.


# Library hookup derivative
New index reuses the frozen Simple English Wikipedia 2026-11-01 dump, historical OpenStax CC-BY-4.0 commits, CC0 Wikidata snapshots, and Taskmaster CC-BY-4.0 acknowledgements above. It does not ingest any new book edition.
SimpleWiki: first 30,000 accepted mainspace nonredirect articles, bounded 24,000 raw characters/article, full sections where retained; sentence-boundary paragraphs. Article source/revision attached to every passage; CC-BY-SA-4.0 attribution and share-alike remain applicable.
OpenStax: all retained text-module paragraphs plus explicit XML term/meaning glossary pairs; teacher prompts/assessments/examples excluded. Title, module UUID, source commit and license retained. Excerpts remain CC-BY-4.0; author credit available in retained original module metadata.
Structured country capital/currency/language fields also come from existing J3 mledoze/countries countries.json snapshot, ODbL-1.0, copyright contributors; see original retained countries.LICENSE. This derivative database is not relicensed to CC0. Original file is under /workspace/jarvis/jarvis3_smarter/knowledge/raw/.
Wikidata typed claims preserve source IDs, modified dates, qualifiers, references. Missing labels are resolved only during offline ingestion and recorded in knowledge/wikidata_labels/RECEIPTS.json when available; unresolved entities are skipped.
Every library reply cites its actual source and license. No outside model or API runs at answer time. Generic BM25 scores cannot establish a fact. Normal and strict modes are preregistered before evaluation. Opinions remain disabled.
