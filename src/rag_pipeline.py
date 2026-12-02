from src.reranker import RerankingRetriever
from src.generator import generate


class RagPipeline:
    def __init__(self):
        # one retriever instance; loads the store + reranker model once
        self.retriever = RerankingRetriever()

    def invoke(self, query: str, trace: bool = False) -> dict:
        # 1. RETRIEVE: over-fetch then rerank down to top_k Documents. trace=True
        #    also keeps the pre-rerank candidate pool, for reranker-demotion analysis.
        if trace:
            info = self.retriever.invoke_with_trace(query)
            candidates, docs = info["candidates"], info["reranked"]
        else:
            candidates, docs = None, self.retriever.invoke(query)

        # 2. UNPACK: generator wants list[str], the triad wants the same strings
        context = [doc.page_content for doc in docs]

        # 3. GENERATE: grounded answer from the retrieved context
        answer = generate(query, context)

        # return all three legs of the triad so the eval harness can score them
        result = {
            "query": query,
            "context": context,
            "answer": answer,
        }
        if trace:
            result["pre_rerank_titles"] = [doc.metadata["title"] for doc in candidates]
            result["post_rerank_titles"] = [doc.metadata["title"] for doc in docs]
        return result


# quick manual smoke test: python -m src.rag_pipeline
if __name__ == "__main__":
    
    rag = RagPipeline()
    result = rag.invoke("Which magazine was started first, Arthur's Magazine or First for Women?")
    print("QUERY:  ", result["query"])
    print("ANSWER: ", result["answer"])
    print("\nCONTEXT CHUNKS:")
    for i, chunk in enumerate(result["context"]):
        print(f"  [{i}] {chunk[:120]}...")