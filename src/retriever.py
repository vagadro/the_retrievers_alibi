import os

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

from src.hotpot_data import load_sample, build_corpus

load_dotenv()  #load the openai key in the .env file

DB_DIR = "chroma_store"


# 1. BUILD: pool the HotpotQA sample into a corpus, embed once, and keep
#    it on disk so we don't re-embed. Each paragraph is already one chunk.
def load_store():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    if os.path.exists(DB_DIR):
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    sample = load_sample()
    docs = build_corpus(sample)

    return Chroma.from_documents(docs, embeddings, persist_directory=DB_DIR)


def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": 5})


# 2. TRY IT: python -m src.retriever
if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke("Which magazine was started first, Arthur's Magazine or First for Women?")

    for r in results:
        print(f"[{r.metadata['title']}] {r.page_content[:150]}...\n")
