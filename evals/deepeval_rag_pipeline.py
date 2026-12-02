import json
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)
from deepeval.evaluate.configs import AsyncConfig, ErrorConfig

from src.rag_pipeline import RagPipeline

load_dotenv()

GOLDEN_PATH = "golden_dataset/retriever_goldens.json"   # reuse the queries
JUDGE_MODEL = "gpt-4.1-mini"
THRESHOLD = 0.7


# 1. LOAD queries (we only need the queries; context comes from the pipeline now)
with open(GOLDEN_PATH) as f:
    goldens = json.load(f)


# 2. RUN THE FULL PIPELINE per query, build a test case from LIVE output
rag = RagPipeline()
test_cases = []
for g in goldens:
    result = rag.invoke(g["query"])          # retrieve → rerank → generate

    test_cases.append(
        LLMTestCase(
            input=g["query"],
            actual_output=result["answer"],       # what the generator produced
            retrieval_context=result["context"],  # what the RETRIEVER returned
        )
    )


# 3. THE THREE TRIAD METRICS
metrics = [
    ContextualRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
]


# 4. EVALUATE: python -m evals.deepeval_rag_pipeline
evaluate(
    test_cases=test_cases,
    metrics=metrics,
    async_config=AsyncConfig(max_concurrent=5, throttle_value=1),
    error_config=ErrorConfig(ignore_errors=True),
    hyperparameters={
        "retriever": "reranked",
        "embedding_model": "text-embedding-3-small",
        "generator_model": "gpt-4o-mini",
        "corpus": "hotpotqa_distractor_dev_pooled_200q",
        "judge_model": JUDGE_MODEL,
        "golden_set": GOLDEN_PATH,
    },
)