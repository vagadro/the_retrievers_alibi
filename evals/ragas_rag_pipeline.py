import sys
import types

# ragas unconditionally imports langchain_community.chat_models.vertexai, a
# submodule that no longer ships in modern langchain-community (Vertex AI
# support moved to its own package). We don't use Vertex AI, so we register a
# harmless stand-in before ragas is imported anywhere.
_stub = types.ModuleType("langchain_community.chat_models.vertexai")
_stub.ChatVertexAI = object
sys.modules["langchain_community.chat_models.vertexai"] = _stub

import json
from dotenv import load_dotenv

from ragas import evaluate, SingleTurnSample, EvaluationDataset
from ragas.metrics import ContextRelevance
from langchain_openai import ChatOpenAI

from src.rag_pipeline import RagPipeline

load_dotenv()

GOLDEN_PATH = "golden_dataset/retriever_goldens.json"   # reuse the queries
JUDGE_MODEL = "gpt-4.1-mini"


# 1. LOAD queries (we only need the queries; context comes from the pipeline now)
with open(GOLDEN_PATH) as f:
    goldens = json.load(f)


# 2. RUN THE FULL PIPELINE per query, build a ragas sample from LIVE output
rag = RagPipeline()
samples = []
for g in goldens:
    result = rag.invoke(g["query"])          # retrieve → rerank → generate

    samples.append(
        SingleTurnSample(
            user_input=g["query"],
            response=result["answer"],            # what the generator produced
            retrieved_contexts=result["context"],  # what the RETRIEVER returned
        )
    )

dataset = EvaluationDataset(samples=samples)


# 3. THE METRIC: ragas's own reference-free context relevance, run
#    alongside deepeval's ContextualRelevancyMetric (see evals/deepeval_rag_pipeline.py)
#    on the same pipeline output, so the two judges can be compared.
metrics = [ContextRelevance()]


# 4. EVALUATE: python -m evals.ragas_rag_pipeline
result = evaluate(
    dataset=dataset,
    metrics=metrics,
    llm=ChatOpenAI(model=JUDGE_MODEL, temperature=0),
)

print(result)
