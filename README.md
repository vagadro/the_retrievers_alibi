# The Retriever's Alibi

Code and results for the paper **"The Retriever's Alibi: A Mechanism-Based Taxonomy for Diagnosing Context-Relevance Failures in RAG"** by Deepak Rawat.

The paper was accepted at [FIRE 2026](https://fire.irsi.org.in/fire/2026/home), the Forum for Information Retrieval Evaluation (Indian Statistical Institute, Kolkata, 17 to 20 December 2026), in the conference track after double-blind peer review. The proceedings are published by ACM in the International Conference Proceedings Series, and the paper will be available in the ACM Digital Library once the proceedings are out.

## The idea

A RAG retriever can score well on precision and recall and still get a low context-relevance score once it sits inside a full pipeline. The usual reaction is to retune the retriever. This project asks what actually went wrong in those cases, and whether the answer can be sorted into a small set of mechanisms.

The pipeline is held fixed throughout: dense retrieval with `text-embedding-3-small` (top 20), cross-encoder reranking with `ms-marco-MiniLM-L-6-v2` (top 5), and generation with `gpt-4o-mini`. Everything else happens in the diagnostic layer:

1. Every question is scored twice for context relevance, once with RAGAS and once with DeepEval (both judged by `gpt-4.1-mini`), alongside plain title-overlap precision and recall.
2. A "gap case" is a question with the best possible retrieval (both gold paragraphs in the final five) but a RAGAS score of 0.5 or lower.
3. Each gap case is sorted into one of five categories by an LLM classifier that walks an ordered checklist and stops at the first step that applies:

| Step | Category | Question asked |
|-|-|-|
| 1 | Judge disagreement | Does a single retrieved passage already fully answer the question? |
| 2 | Fragmentation | Do two or more passages together give a complete answer? |
| 3 | Source defect | Does the question's premise contradict the evidence, or confuse two entities with similar names? |
| 4 | Incomplete evidence | Is some relevant evidence present, but not enough to answer fully? |
| 5 | None of the above | Is nothing in the context relevant at all? |

Reranker demotion (a gold passage retrieved but cut by the reranker) and base-retrieval misses are detected separately, with no LLM, by comparing the logged title lists before and after reranking.

## Results

On 1,000 HotpotQA questions:

| Group | Count |
|-|-|
| Reranker demotion | 179 |
| Base-retrieval miss only | 154 |
| Dev: good retrieval, good relevance | 480 |
| Dev: good retrieval, low relevance (gap cases) | 46 |
| Holdout: good retrieval, kept for validation | 141 |

Taxonomy distribution over the 46 dev gap cases:

| Category | Count | Share |
|-|-|-|
| Incomplete evidence | 28 | 60.9% |
| Fragmentation | 15 | 32.6% |
| Judge disagreement | 2 | 4.3% |
| None of the above | 1 | 2.2% |
| Source defect | 0 | 0.0% |

Agreement between the classifier and hand labels:

| Round | Cases | Agreement | Cohen's kappa |
|-|-|-|-|
| 1, development batch (holdout) | 18 | 88.9% | 0.806 |
| 2, classifier frozen, disjoint batch (dev) | 46 | 89.1% | 0.810 |
| Pooled | 64 | 89.1% | 0.826 |

Other findings:

* The choice of judge decides what counts as a failure. On the same 526 good-retrieval rows, a DeepEval-based gate would flag 86 to 97% of them, against 8.7% for RAGAS.
* RAGAS 0.2.15 defines two differently worded prompts for `ContextRelevance` but calls the same one twice, so its intended two-prompt average is never computed. See `ContextRelevance._single_turn_ascore` in `ragas/metrics/_nv_metrics.py`.
* Base-retrieval misses are mostly bridge entities. 84.3% of missed gold titles have zero lexical overlap with the question; the missed passage is usually about an entity that only appears inside another retrieved passage.

## What's in the repo

```
src/              retrieval, reranking and generation pipeline
evals/            scoring, flagging and classification scripts
evals/results/    every output used in the paper
golden_dataset/   questions, gold answers and gold passage titles
```

The files that matter for the paper:

| File | What it does |
|-|-|
| `src/hotpot_data.py` | Samples 1,000 HotpotQA questions and builds the pooled corpus and gold labels |
| `src/retriever.py`, `src/reranker.py` | Dense retrieval and cross-encoder reranking |
| `src/generator.py` | The generator prompt |
| `src/rag_pipeline.py` | The full retrieve, rerank and generate pipeline |
| `evals/build_analysis_dataset.py` | Runs the pipeline once per question and scores it with both judges |
| `evals/flag_gap_cases.py` | Flags gap cases in the dev and holdout splits |
| `evals/flag_reranker_demotion.py` | Detects reranker demotion and base-retrieval misses |
| `evals/classify_taxonomy.py` | The ordered-checklist taxonomy classifier |
| `evals/results/analysis_dataset.json` | All 1,000 questions with retrieved passages, answers and scores |
| `evals/results/gap_cases.json` | The 46 dev gap cases |
| `evals/results/taxonomy_classifications.json` | Classifier output for the dev gap cases |
| `evals/results/holdout_gap_cases.json` | The 18 holdout gap cases with Round 1 hand labels |
| `evals/results/holdout_taxonomy_classifications.json` | Classifier output for the holdout gap cases |
| `evals/results/reranker_demotion_cases.json` | The 179 reranker-demotion cases |

`evals/results/pilot_200_backup/` holds an earlier 200-question pilot run on a smaller corpus. It is kept for reference and is not used for any number in the paper. The `deepeval_*.py`, `ragas_rag_pipeline.py`, `deterministic_retriever.py`, `regenerate_answers_v2.py` and `retry_faithfulness_answer_relevancy.py` scripts are standalone checks and helpers from building the pipeline.

## Setup

You need Python 3.11 and [uv](https://github.com/astral-sh/uv).

```bash
uv sync
echo "OPENAI_API_KEY=your-key-here" > .env
```

## Reproducing the results

All results are already in `evals/results/`, so the main numbers can be checked without any API calls.

This prints the reranker demotion and base-retrieval miss counts:

```bash
uv run python -m evals.flag_reranker_demotion
```

This prints the gap-case cutoffs and counts for both splits:

```bash
uv run python -m evals.flag_gap_cases
```

**Careful:** `flag_gap_cases` rewrites `evals/results/holdout_gap_cases.json` with the hand labels left blank. Back that file up first, or restore it afterwards with `git checkout evals/results/holdout_gap_cases.json`.

To rerun the classifier on the gap cases:

```bash
uv run python -m evals.classify_taxonomy
uv run python -m evals.classify_taxonomy evals/results/holdout_gap_cases.json evals/results/holdout_taxonomy_classifications.json
```

To rebuild everything from scratch:

```bash
uv run python -m src.hotpot_data
uv run python -m src.retriever
uv run python -m evals.build_analysis_dataset
```

A few things to know before you do:

* These call the OpenAI API. Embeddings use `text-embedding-3-small`, generation uses `gpt-4o-mini`, and both judges and the classifier use `gpt-4.1-mini`.
* `build_analysis_dataset.py` is resumable. If `evals/results/analysis_dataset.json` exists, it only fills in what is missing, so move that file away first if you want a clean run. A full run takes several hours because of rate limits.
* LLM judges are not perfectly consistent, so a rerun will give slightly different scores.
* RAGAS is pinned to 0.2.15, the version analysed in the paper.

## Data

Questions and passages come from [HotpotQA](https://hotpotqa.github.io/) (distractor setting, dev split), released under CC BY-SA 4.0. The files in `golden_dataset/` and `evals/results/` contain text from HotpotQA and fall under that license. The code is under the MIT license (see `LICENSE`).

## Contact

Questions, ideas or collaboration: Deepak Rawat, deepakrawat0711@gmail.com. For problems with the code, you can also open an issue on this repository.

## Citation

```bibtex
@inproceedings{rawat2026alibi,
  title     = {The Retriever's Alibi: A Mechanism-Based Taxonomy for Diagnosing Context-Relevance Failures in {RAG}},
  author    = {Rawat, Deepak},
  booktitle = {Proceedings of the 18th Annual Meeting of the Forum for Information Retrieval Evaluation (FIRE 2026)},
  publisher = {ACM},
  year      = {2026}
}
```
