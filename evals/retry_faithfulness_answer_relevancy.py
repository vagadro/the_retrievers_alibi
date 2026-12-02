"""
evals/retry_faithfulness_answer_relevancy.py
==============================================
Targeted retry for rows still missing Faithfulness/AnswerRelevancy after
evals/regenerate_answers_v2.py (rate-limit dropouts). Only touches rows
that need it; does not regenerate answers or touch context relevance.

    python -m evals.retry_faithfulness_answer_relevancy
"""

import json
from dotenv import load_dotenv

from deepeval import evaluate as deepeval_evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.evaluate.configs import AsyncConfig, ErrorConfig

load_dotenv()

DATA_PATH = "evals/results/analysis_dataset.json"
JUDGE_MODEL = "gpt-4.1-mini"
THRESHOLD = 0.7
ASYNC_CONFIG = AsyncConfig(max_concurrent=1, throttle_value=10)


def needs_retry(entry):
    return entry is None or (isinstance(entry, dict) and entry.get("score") is None)


def main():
    with open(DATA_PATH) as f:
        rows = json.load(f)

    todo = [r for r in rows if needs_retry(r["deepeval_faithfulness"]) or needs_retry(r["deepeval_answer_relevancy"])]
    print(f"{len(todo)}/{len(rows)} rows still need faithfulness/answer_relevancy")
    if not todo:
        return

    query_to_row = {r["query"]: r for r in todo}
    test_cases = [
        LLMTestCase(input=r["query"], actual_output=r["generated_answer"], retrieval_context=r["final_context"])
        for r in todo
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
            continue
        seen.add(test_result.input)
        for metric_data in test_result.metrics_data or []:
            entry = {"score": metric_data.score, "reason": metric_data.reason, "error": metric_data.error}
            if metric_data.name == "Faithfulness":
                row["deepeval_faithfulness"] = entry
            elif metric_data.name == "Answer Relevancy":
                row["deepeval_answer_relevancy"] = entry

    still_missing = [r["id"] for r in todo if r["query"] not in seen]
    if still_missing:
        print(f"WARNING: {len(still_missing)} still missing after retry: {still_missing}")

    with open(DATA_PATH, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Retried {len(seen)}/{len(todo)}, wrote {DATA_PATH}")


if __name__ == "__main__":
    main()
