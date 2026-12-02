"""
evals/build_analysis_dataset.py
================================
One pass over the goldens that produces everything the later gap-case /
taxonomy analysis needs, per question, joined by HotpotQA's own `id`:

  - deterministic precision/recall WITH reranker (post-rerank titles vs.
    gold_titles) and WITHOUT reranker (top-k of the pre-rerank candidate
    pool vs. gold_titles) side by side, per question. This lets gap-case
    flagging and reranker-demotion analysis both read straight off one row
    instead of recomputing from title lists. The without-reranker fields
    cost nothing to add/backfill: pre_rerank_titles is already logged, so
    this is pure set math, no extra pipeline run or LLM call.
  - pre-rerank candidate titles + post-rerank titles (for Reranker demotion)
  - final context + generated answer
  - deepeval ContextualRelevancy / Faithfulness / AnswerRelevancy (score + reason)
  - RAGAS ContextRelevance
  - a seeded dev/holdout split tag (holdout reserved for hand-labeling later,
    never touched while tuning gap-case thresholds)

The pipeline (retrieve -> rerank -> generate) runs exactly ONCE per question;
all three scorers are computed on that same output, instead of each eval
script re-invoking the pipeline separately.

RESUMABLE: if OUTPUT_PATH already exists, existing rows are reused as-is:
the pipeline is only re-run for ids missing entirely, and each judge is only
called for rows still missing (or NaN) that judge's score. This matters
because both judges can hit OpenAI's tokens-per-minute rate limit at 200
questions and drop some results; re-running the whole script cheaply patches
exactly those, instead of paying for the whole batch again.

CHECKPOINTED + VISIBLE: at 1000-question scale a single run takes hours, so
the pipeline loop and both judges now print per-item/per-chunk progress and
write OUTPUT_PATH to disk after every chunk (CHUNK_SIZE questions), not just
once at the very end. `tail -f` the log to watch it live. This also bounds
how much work a crash or a kill can lose to one chunk instead of the whole
run. The earlier 1000-question run had no incremental output at all, so a
kill mid-run would have lost every already-completed generation call.

LIMIT below controls how many goldens to run. Start small (10), confirm the
output looks right, then raise it to the full sample.

    python -m evals.build_analysis_dataset
"""

import sys
import types

# ragas unconditionally imports langchain_community.chat_models.vertexai, a
# submodule that no longer ships in modern langchain-community. We don't use
# Vertex AI, so stub it out before ragas is imported anywhere.
_stub = types.ModuleType("langchain_community.chat_models.vertexai")
_stub.ChatVertexAI = object
sys.modules["langchain_community.chat_models.vertexai"] = _stub

import hashlib
import json
import math

from dotenv import load_dotenv

from deepeval import evaluate as deepeval_evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    AnswerRelevancyMetric,
)
from deepeval.evaluate.configs import AsyncConfig, ErrorConfig

from ragas import evaluate as ragas_evaluate, SingleTurnSample, EvaluationDataset
from ragas.metrics import ContextRelevance
from ragas.run_config import RunConfig
from langchain_openai import ChatOpenAI

from src.rag_pipeline import RagPipeline

load_dotenv()

GOLDEN_PATH = "golden_dataset/retriever_goldens.json"
OUTPUT_PATH = "evals/results/analysis_dataset.json"
JUDGE_MODEL = "gpt-4.1-mini"
THRESHOLD = 0.7
HOLDOUT_FRAC = 0.2
SPLIT_SEED = 42

LIMIT = 1000  # full 1000-question scale-up, corpus rebuilt fresh

# Kept low deliberately: at max_concurrent=5/throttle=1 (the earlier default),
# 200 questions x 3 deepeval metrics blew past the org's 200k-tokens/min cap
# on gpt-4.1-mini and silently lost ~1/3 of the results. Slower but complete.
DEEPEVAL_ASYNC_CONFIG = AsyncConfig(max_concurrent=1, throttle_value=10)
RAGAS_RUN_CONFIG = RunConfig(max_workers=2, max_wait=90)

CHUNK_SIZE = 25            # judge batches this size (progress + checkpoint after each)
PIPELINE_CHECKPOINT_EVERY = 20  # save to disk every N questions during retrieve/generate


def save_rows(rows):
    with open(OUTPUT_PATH, "w") as f:
        json.dump(list(rows.values()), f, indent=2)


# 1. SPLIT: dev/holdout assignment, one id at a time via a stable hash
#    (not random.sample over the whole population) so a question's bucket
#    never changes when the sample later grows (e.g. 200 -> 500 questions).
def assign_split(all_ids, holdout_frac=HOLDOUT_FRAC, seed=SPLIT_SEED):
    cutoff = int(holdout_frac * (1 << 32))
    split = {}
    for i in all_ids:
        digest = hashlib.md5(f"{seed}:{i}".encode()).hexdigest()
        split[i] = "holdout" if int(digest, 16) % (1 << 32) < cutoff else "dev"
    return split


# 2. DETERMINISTIC SCORE: plain title-set overlap, no LLM.
def score_retrieval(post_rerank_titles, gold_titles):
    retrieved = set(post_rerank_titles)
    gold = set(gold_titles)
    hits = retrieved & gold
    precision = len(hits) / len(retrieved) if retrieved else 0.0
    recall = len(hits) / len(gold) if gold else 0.0
    return precision, recall


def is_missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


# A deepeval metric entry is a dict even on failure ({"score": None, "error": ...}),
# so is_missing() alone would treat a captured error as "already scored" and
# never retry it. Needs retry if the row never got an entry, or got one with no score.
def deepeval_needs_retry(entry):
    return entry is None or entry.get("score") is None


def main():
    with open(GOLDEN_PATH) as f:
        goldens = json.load(f)

    split_by_id = assign_split([g["id"] for g in goldens])
    run_goldens = goldens[:LIMIT]

    # RESUME: reuse rows from a previous run (pipeline output is
    # unaffected by judge rate-limiting, no need to redo retrieval/generation).
    rows = {}
    try:
        with open(OUTPUT_PATH) as f:
            for r in json.load(f):
                rows[r["id"]] = r
    except FileNotFoundError:
        pass

    # 3. RUN THE PIPELINE only for ids we don't already have output for.
    to_run = [g for g in run_goldens if g["id"] not in rows]
    if to_run:
        print(f"[pipeline] {len(to_run)} questions need retrieve/rerank/generate")
    rag = None
    for i, g in enumerate(to_run, 1):
        if rag is None:
            rag = RagPipeline()
        result = rag.invoke(g["query"], trace=True)
        precision, recall = score_retrieval(result["post_rerank_titles"], g["gold_titles"])
        no_rerank_precision, no_rerank_recall = score_retrieval(
            result["pre_rerank_titles"][:len(result["post_rerank_titles"])], g["gold_titles"]
        )

        rows[g["id"]] = {
            "id": g["id"],
            "query": g["query"],
            "split": split_by_id[g["id"]],
            "gold_titles": g["gold_titles"],
            "pre_rerank_titles": result["pre_rerank_titles"],
            "post_rerank_titles": result["post_rerank_titles"],
            "final_context": result["context"],
            "generated_answer": result["answer"],
            "deterministic_precision": precision,
            "deterministic_recall": recall,
            "deterministic_precision_no_rerank": no_rerank_precision,
            "deterministic_recall_no_rerank": no_rerank_recall,
            "deepeval_contextual_relevancy": None,
            "deepeval_faithfulness": None,
            "deepeval_answer_relevancy": None,
            "ragas_context_relevance": None,
            "deepeval_excluded": False,
            "deepeval_excluded_reason": None,
        }

        print(f"[pipeline] {i}/{len(to_run)} done (id={g['id']})")
        if i % PIPELINE_CHECKPOINT_EVERY == 0:
            save_rows(rows)
            print(f"[pipeline] checkpoint saved ({i}/{len(to_run)})")

    if to_run:
        save_rows(rows)
        print(f"[pipeline] all {len(to_run)} done, checkpoint saved")

    run_ids = [g["id"] for g in run_goldens]
    query_to_id = {rows[rid]["query"]: rid for rid in run_ids}

    # BACKFILL: rows written before the without-reranker fields existed
    # already have pre_rerank_titles/post_rerank_titles/gold_titles stored,
    # so this is free set math, not a pipeline re-run or a new LLM call.
    backfilled = 0
    for rid in run_ids:
        row = rows[rid]
        if "deterministic_precision_no_rerank" not in row:
            no_rerank_precision, no_rerank_recall = score_retrieval(
                row["pre_rerank_titles"][:len(row["post_rerank_titles"])], row["gold_titles"]
            )
            row["deterministic_precision_no_rerank"] = no_rerank_precision
            row["deterministic_recall_no_rerank"] = no_rerank_recall
            backfilled += 1
    if backfilled:
        print(f"[backfill] added without-reranker precision/recall to {backfilled} pre-existing rows")

    # 4. DEEPEVAL: only (re)score rows still missing a result. Rows marked
    #    deepeval_excluded gave up after repeated persistent RateLimitErrors
    #    and are skipped for good, so scaling up later doesn't keep re-paying
    #    for calls that are known to fail (see evals/results/analysis_dataset.json).
    needs_deepeval = [
        rid for rid in run_ids
        if not rows[rid].get("deepeval_excluded") and deepeval_needs_retry(rows[rid]["deepeval_contextual_relevancy"])
    ]
    excluded_count = sum(1 for rid in run_ids if rows[rid].get("deepeval_excluded"))
    if excluded_count:
        print(f"[deepeval] skipping {excluded_count} rows previously marked deepeval_excluded")
    if needs_deepeval:
        num_chunks = math.ceil(len(needs_deepeval) / CHUNK_SIZE)
        print(f"[deepeval] {len(needs_deepeval)} questions need scoring, in {num_chunks} chunks of {CHUNK_SIZE}")

        for chunk_num, start in enumerate(range(0, len(needs_deepeval), CHUNK_SIZE), 1):
            chunk_ids = needs_deepeval[start:start + CHUNK_SIZE]
            test_cases = [
                LLMTestCase(
                    input=rows[rid]["query"],
                    actual_output=rows[rid]["generated_answer"],
                    retrieval_context=rows[rid]["final_context"],
                )
                for rid in chunk_ids
            ]

            deepeval_result = deepeval_evaluate(
                test_cases=test_cases,
                metrics=[
                    ContextualRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
                    FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
                    AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
                ],
                async_config=DEEPEVAL_ASYNC_CONFIG,
                error_config=ErrorConfig(ignore_errors=True),
            )

            seen_ids = set()
            for test_result in deepeval_result.test_results:
                row_id = query_to_id.get(test_result.input)
                if row_id is None:
                    print(f"[deepeval] WARNING: couldn't map result back to a question: {test_result.input!r}")
                    continue
                seen_ids.add(row_id)

                for metric_data in test_result.metrics_data or []:
                    entry = {"score": metric_data.score, "reason": metric_data.reason, "error": metric_data.error}
                    if metric_data.name == "Contextual Relevancy":
                        rows[row_id]["deepeval_contextual_relevancy"] = entry
                    elif metric_data.name == "Faithfulness":
                        rows[row_id]["deepeval_faithfulness"] = entry
                    elif metric_data.name == "Answer Relevancy":
                        rows[row_id]["deepeval_answer_relevancy"] = entry

            still_missing = [rid for rid in chunk_ids if rid not in seen_ids]
            if still_missing:
                print(f"[deepeval] WARNING: chunk {chunk_num}/{num_chunks}, {len(still_missing)}/{len(chunk_ids)} questions got NO result back: {still_missing}")

            save_rows(rows)
            print(f"[deepeval] chunk {chunk_num}/{num_chunks} done, {min(start + CHUNK_SIZE, len(needs_deepeval))}/{len(needs_deepeval)} scored, checkpoint saved")
    else:
        print("[deepeval] nothing to do, all rows already scored")

    # 5. RAGAS: only (re)score rows still missing/NaN.
    needs_ragas = [rid for rid in run_ids if is_missing(rows[rid]["ragas_context_relevance"])]
    if needs_ragas:
        num_chunks = math.ceil(len(needs_ragas) / CHUNK_SIZE)
        print(f"[ragas] {len(needs_ragas)} questions need scoring, in {num_chunks} chunks of {CHUNK_SIZE}")

        for chunk_num, start in enumerate(range(0, len(needs_ragas), CHUNK_SIZE), 1):
            chunk_ids = needs_ragas[start:start + CHUNK_SIZE]
            samples = [
                SingleTurnSample(
                    user_input=rows[rid]["query"],
                    response=rows[rid]["generated_answer"],
                    retrieved_contexts=rows[rid]["final_context"],
                )
                for rid in chunk_ids
            ]
            dataset = EvaluationDataset(samples=samples)
            ragas_result = ragas_evaluate(
                dataset=dataset,
                metrics=[ContextRelevance()],
                llm=ChatOpenAI(model=JUDGE_MODEL, temperature=0),
                run_config=RAGAS_RUN_CONFIG,
            )
            ragas_df = ragas_result.to_pandas()

            if len(ragas_df) != len(chunk_ids):
                print(f"[ragas] WARNING: chunk {chunk_num}/{num_chunks}, got {len(ragas_df)} rows back, expected {len(chunk_ids)}")

            ragas_seen = set()
            for r in ragas_df.to_dict("records"):
                row_id = query_to_id.get(r["user_input"])
                if row_id is None:
                    print(f"[ragas] WARNING: couldn't map result back to a question: {r['user_input']!r}")
                    continue
                if not is_missing(r["nv_context_relevance"]):
                    ragas_seen.add(row_id)
                    rows[row_id]["ragas_context_relevance"] = r["nv_context_relevance"]

            still_missing = [rid for rid in chunk_ids if rid not in ragas_seen]
            if still_missing:
                print(f"[ragas] WARNING: chunk {chunk_num}/{num_chunks}, {len(still_missing)}/{len(chunk_ids)} questions got NO result back: {still_missing}")

            save_rows(rows)
            print(f"[ragas] chunk {chunk_num}/{num_chunks} done, {min(start + CHUNK_SIZE, len(needs_ragas))}/{len(needs_ragas)} scored, checkpoint saved")
    else:
        print("[ragas] nothing to do, all rows already scored")

    # 6. WRITE: final safety-net save (every chunk/checkpoint above already
    #    persisted along the way, so this is a no-op in the common case).
    save_rows(rows)
    print(f"Wrote {len(rows)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
