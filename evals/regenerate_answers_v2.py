"""
evals/regenerate_answers_v2.py
===============================
One-off migration: regenerate `generated_answer` for every row in
evals/results/analysis_dataset.json using the CURRENT generator prompt
(v2, src/generator.py: narrows the faithfulness constraint to allow
reasoning about retrieved entities without inventing unretrieved facts).
Reuses already-retrieved context, no retrieval re-run.

The old (v1) answer is preserved as `generated_answer_v1` for comparison.

Only Faithfulness and AnswerRelevancy get rescored; those are the two
RAG-triad edges that touch the answer. deepeval's ContextualRelevancy and
RAGAS's ContextRelevance both look only at (query, context), never the
answer, so they're untouched by this run.

    python -m evals.regenerate_answers_v2
"""

import json
from dotenv import load_dotenv

from deepeval import evaluate as deepeval_evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.evaluate.configs import AsyncConfig, ErrorConfig

from src.generator import generate

load_dotenv()

DATA_PATH = "evals/results/analysis_dataset.json"
JUDGE_MODEL = "gpt-4.1-mini"
THRESHOLD = 0.7
ASYNC_CONFIG = AsyncConfig(max_concurrent=1, throttle_value=10)


def main():
    with open(DATA_PATH) as f:
        rows = json.load(f)

    # 1. REGENERATE: v2 prompt, same stored context, preserve v1 answer.
    for i, r in enumerate(rows):
        if "generated_answer_v1" not in r:
            r["generated_answer_v1"] = r["generated_answer"]
        r["generated_answer"] = generate(r["query"], r["final_context"])
        if (i + 1) % 20 == 0:
            print(f"  regenerated {i + 1}/{len(rows)}")

    with open(DATA_PATH, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Regenerated {len(rows)} answers under v2 prompt, wrote {DATA_PATH}")

    # 2. RESCORE: Faithfulness + AnswerRelevancy against the new answers.
    query_to_row = {r["query"]: r for r in rows}
    test_cases = [
        LLMTestCase(input=r["query"], actual_output=r["generated_answer"], retrieval_context=r["final_context"])
        for r in rows
    ]

    result = deepeval_evaluate(
        test_cases=test_cases,
        metrics=[
            FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
            AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        ],
        async_config=ASYNC_CONFIG,
        error_config=ErrorConfig(ignore_errors=True),
    )

    seen = set()
    for test_result in result.test_results:
        row = query_to_row.get(test_result.input)
        if row is None:
            print(f"WARNING: couldn't map result back to a question: {test_result.input!r}")
            continue
        seen.add(test_result.input)
        for metric_data in test_result.metrics_data or []:
            entry = {"score": metric_data.score, "reason": metric_data.reason, "error": metric_data.error}
            if metric_data.name == "Faithfulness":
                row["deepeval_faithfulness"] = entry
            elif metric_data.name == "Answer Relevancy":
                row["deepeval_answer_relevancy"] = entry

    missing = [r["query"] for r in rows if r["query"] not in seen]
    if missing:
        print(f"WARNING: {len(missing)}/{len(rows)} rows got no faithfulness/answer-relevancy result")

    with open(DATA_PATH, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Rescored faithfulness/answer_relevancy for {len(seen)}/{len(rows)} rows")


if __name__ == "__main__":
    main()
