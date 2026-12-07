# Japanese/English Corpus Acquisition Register

Status: planning only. No corpus from this register has been downloaded or added to
PECP. Each item must pass a work-level license and provenance check before
ingestion. This document is not legal advice.

## Candidate sources

| Source | Scale / value | Current disposition |
|---|---|---|
| Aozora Bunko | Japanese public-domain literature; useful for literary Japanese and long-form syntax | Candidate only. Include only works explicitly marked as copyright-expired. Exclude works whose copyright remains active unless the rights holder's license expressly permits the intended training and commercial use. Preserve author, translator, source edition, inputter, proofreader, and source URL. |
| NINJAL BCCWJ | Balanced contemporary Japanese corpus, approximately 104.3 million words across multiple genres | High-value candidate for modern Japanese. NINJAL states that commercial-use requests are reviewed individually; obtain written approval for the exact training and deployment use before acquisition. |
| Project Gutenberg | Large English literary collection | Candidate only after item-by-item rights review under Japanese law. Its own terms warn that non-US users must check local copyright status. Do not bulk-download from the main website; follow its mirror/offline-catalog guidance. |
| JParaCrawl | 22 million English-Japanese sentence pairs in v3.0; web-crawled and automatically aligned | Not approved for ingestion. Confirm dataset-specific terms, rights in source pages, and redistribution/training permissions before use. Parallel translation pairs are not a substitute for natural dialogue data. |

| Common Corpus (PleIAs) | Dataset card reports 2.27 trillion tokens across 45 languages, explicitly including Japanese and English; per-document license/provenance metadata | Strong candidate for a filtered JP/EN subset. The publisher states that the corpus is permissively licensed for commercial and non-commercial use. Do not mirror the full dataset: the repository currently reports multiple terabytes. Filter by language and an explicit per-record license allowlist, preserve original identifiers and provenance, and retain only the subset needed for PECP. The dataset card is a source-level statement; the individual record's license field remains authoritative for ingestion. |

## Required ingestion record

Every document must have:
- stable document ID and content SHA-256;
- original publisher, exact source URL, author/translator when available;
- access date, language, document type, and source version;
- exact license or rights basis, including attribution and share-alike duties;
- explicit permission for model training and intended commercial deployment;
- whether redistribution of raw text is allowed (separate from training permission);
- train/validation/test assignment made by source/document family;
- duplicate and near-duplicate cluster IDs.

A source being freely readable, downloadable, or described as an open corpus
does not automatically authorize commercial model training. Corpus-level
copyright clearance also does not remove the need to respect the license of
each source item where the corpus provider requires it.

## Training relevance

General literature and encyclopedic prose can improve lexical coverage and
written-language modeling, but they do not by themselves teach natural
multi-turn dialogue. PECP must separately evaluate licensed conversational
examples for:
- acknowledgements whose polarity depends on the previous turn (e.g. 「ええ」);
- yes/no versus open questions;
- corrections, disagreement, uncertainty, and clarification;
- ellipsis, pronoun/coreference, topic shifts, and long-range references;
- Japanese/English code-switching and register changes.

Do not automatically add live user chats, browser history, server journals, or
private memories to the training corpus. Explicit authorization for each
document and a separate held-out evaluation split remain mandatory.

## References

- Aozora Bunko file-handling rules: https://www.aozora.gr.jp/guide/kijyunn.html
- NINJAL BCCWJ overview and commercial-use notice: https://clrd.ninjal.ac.jp/bccwj/en/
- Project Gutenberg terms: https://www.gutenberg.org/policy/terms_of_use.html
- Project Gutenberg permission guidance: https://www.gutenberg.org/policy/permission.html
- JParaCrawl project page: https://www.kecl.ntt.co.jp/icl/lirg/jparacrawl/
- Common Corpus dataset card and provenance fields: https://huggingface.co/datasets/PleIAs/common_corpus
