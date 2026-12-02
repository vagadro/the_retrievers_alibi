import json

from dotenv import load_dotenv

from src.retriever import build_retriever
from src.reranker import RerankingRetriever

load_dotenv()

GOLDEN_PATH = "golden_dataset/retriever_goldens.json"


# 1. LOAD the golden set: generated from a fixed 200-question HotpotQA sample
with open(GOLDEN_PATH) as f:
    goldens = json.load(f)


# 2. SCORE: plain title-set overlap against gold_titles. No LLM judge,
#    no API cost: retrieved chunk titles vs. HotpotQA's own ground truth.
def score_retriever(retriever, goldens):
    precisions, recalls = [], []

    for g in goldens:
        retrieved = retriever.invoke(g["query"])
        retrieved_titles = {doc.metadata["title"] for doc in retrieved}
        gold_titles = set(g["gold_titles"])
        hits = retrieved_titles & gold_titles

        precisions.append(len(hits) / len(retrieved_titles) if retrieved_titles else 0.0)
        recalls.append(len(hits) / len(gold_titles) if gold_titles else 0.0)

    avg_precision = sum(precisions) / len(precisions)
    avg_recall = sum(recalls) / len(recalls)
    return avg_precision, avg_recall


# 3. RUN: compare base retrieval against reranked retrieval, side by side.
#    python -m evals.deterministic_retriever
if __name__ == "__main__":

    base_precision, base_recall = score_retriever(build_retriever(), goldens)
    print(f"[base]     precision: {base_precision:.3f}  recall: {base_recall:.3f}  (over {len(goldens)} Qs)")

    reranked_precision, reranked_recall = score_retriever(RerankingRetriever(), goldens)
    print(f"[reranked] precision: {reranked_precision:.3f}  recall: {reranked_recall:.3f}  (over {len(goldens)} Qs)")
