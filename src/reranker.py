from sentence_transformers import CrossEncoder

from src.retriever import load_store

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATE_K = 20
FINAL_K = 5


# 1. WRAP: pull a wider candidate pool from the base retriever, rerank
#    with a cross-encoder, keep the top FINAL_K.
class RerankingRetriever:
    def __init__(self, fetch_k=CANDIDATE_K, top_k=FINAL_K):
        self.top_k = top_k
        self.base_retriever = load_store().as_retriever(search_kwargs={"k": fetch_k})
        self.model = CrossEncoder(CROSS_ENCODER_MODEL)

    def invoke(self, query):
        candidates, ranked = self._rerank(query)
        return ranked[:self.top_k]

    # candidates (pre-rerank pool) + full reranked order, both needed to
    # diagnose Reranker demotion later (was a gold chunk in the pool but
    # pushed out of the final top_k?).
    def invoke_with_trace(self, query):
        candidates, ranked = self._rerank(query)
        return {"candidates": candidates, "reranked": ranked[:self.top_k]}

    def _rerank(self, query):
        candidates = self.base_retriever.invoke(query)

        pairs = [(query, doc.page_content) for doc in candidates]
        scores = self.model.predict(pairs)

        ranked = [doc for _, doc in sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)]
        return candidates, ranked


# 2. TRY IT: python -m src.reranker
if __name__ == "__main__":

    retriever = RerankingRetriever()

    results = retriever.invoke("Which magazine was started first, Arthur's Magazine or First for Women?")

    for r in results:
        print(f"[{r.metadata['title']}] {r.page_content[:150]}...\n")
