import json

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from deepeval.evaluate.configs import AsyncConfig, ErrorConfig

from src.reranker import RerankingRetriever, CANDIDATE_K, FINAL_K, CROSS_ENCODER_MODEL

load_dotenv()

GOLDEN_PATH = "golden_dataset/retriever_goldens.json"
JUDGE_MODEL = "gpt-4.1-mini"
THRESHOLD = 0.7


# 1. LOAD the golden set: generated from a fixed 200-question HotpotQA sample
with open(GOLDEN_PATH) as f:
    goldens = json.load(f)


# 2. RUN THE RERANKING RETRIEVER on each question to fill retrieval_context,
#    then build one test case per golden.
retriever = RerankingRetriever()

test_cases = []

for g in goldens:
    retrieved = retriever.invoke(g["query"])
    retrieval_context = [doc.page_content for doc in retrieved]

    test_cases.append(
        LLMTestCase(
            input=g["query"],
            expected_output=g["ideal_answer"],
            retrieval_context=retrieval_context,
            actual_output="(generator not evaluated in this run)",
        )
    )


# 3. THE METRICS: recall (did we miss?) and precision (ranked well?), LLM-judged
metrics = [
    ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
]


# 4. EVALUATE: every metric on every case, throttled to stay under the
#    judge model's rate limit (400 calls total: 200 questions x 2 metrics)
#    python -m evals.deepeval_retriever_reranker
evaluate(
    test_cases=test_cases,
    metrics=metrics,
    async_config=AsyncConfig(max_concurrent=5, throttle_value=1),
    error_config=ErrorConfig(ignore_errors=True),
    hyperparameters={
        "retriever": "reranked",
        "embedding_model": "text-embedding-3-small",
        "candidate_k": CANDIDATE_K,
        "top_k": FINAL_K,
        "cross_encoder_model": CROSS_ENCODER_MODEL,
        "corpus": "hotpotqa_distractor_dev_pooled_200q",
        "judge_model": JUDGE_MODEL,
        "golden_set": GOLDEN_PATH,
    },
)
