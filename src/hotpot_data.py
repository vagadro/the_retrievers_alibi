import json

from datasets import load_dataset
from langchain_core.documents import Document

SEED = 42
SAMPLE_SIZE = 1000
GOLDEN_PATH = "golden_dataset/retriever_goldens.json"
FAITHFULNESS_GOLDEN_PATH = "golden_dataset/faithfulness_dataset.json"


# 1. SAMPLE: N random questions from the HotpotQA distractor dev split.
def load_sample(n=SAMPLE_SIZE, seed=SEED):
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    return dataset.shuffle(seed=seed).select(range(n))


# 2. POOL: one Document per unique paragraph title across all sampled
#    questions' context bundles (2 gold + 8 distractor each). No further
#    text-splitting: the paragraph is already the dataset's native unit.
def build_corpus(sample):
    seen_titles = set()
    docs = []
    for example in sample:
        titles = example["context"]["title"]
        sentences = example["context"]["sentences"]
        for title, sents in zip(titles, sentences):
            if title in seen_titles:
                continue
            seen_titles.add(title)
            text = f"{title}\n\n{' '.join(sents)}"
            docs.append(Document(page_content=text, metadata={"title": title, "sentences": sents}))
    return docs


# 3. GOLDENS: id + query + ideal_answer + gold_titles, derived from
#    supporting_facts (cross-referenced against context.title, not assumed
#    to be "the first 2 context entries"). The id is HotpotQA's own row id,
#    kept so a later, bigger sample can be checked against it and appended
#    rather than re-derived from scratch.
def build_goldens(sample):
    goldens = []
    for example in sample:
        gold_titles = sorted(
            set(example["supporting_facts"]["title"]) & set(example["context"]["title"])
        )
        goldens.append({
            "id": example["id"],
            "query": example["question"],
            "ideal_answer": example["answer"],
            "gold_titles": gold_titles,
        })
    return goldens


def save_goldens(goldens, path=GOLDEN_PATH):
    with open(path, "w") as f:
        json.dump(goldens, f, indent=2)


# 4. FAITHFULNESS GOLDENS: query + ideal_context, for evaluating the
#    GENERATOR in isolation (feed it known-good context, check if it makes
#    things up). ideal_context is the actual TEXT of the gold paragraphs
#    (same gold_titles as above), not just their titles.
def build_faithfulness_goldens(sample):
    goldens = []
    for example in sample:
        gold_titles = set(example["supporting_facts"]["title"]) & set(example["context"]["title"])
        titles = example["context"]["title"]
        sentences = example["context"]["sentences"]

        ideal_context = [
            " ".join(sents) for title, sents in zip(titles, sentences) if title in gold_titles
        ]

        goldens.append({
            "query": example["question"],
            "ideal_context": ideal_context,
        })
    return goldens


# 5. TRY IT: python -m src.hotpot_data
if __name__ == "__main__":

    sample = load_sample()
    corpus = build_corpus(sample)
    print(f"Sampled {len(sample)} questions -> pooled corpus of {len(corpus)} unique paragraphs")

    goldens = build_goldens(sample)
    save_goldens(goldens)
    print(f"Wrote {len(goldens)} goldens to {GOLDEN_PATH}")

    faithfulness_goldens = build_faithfulness_goldens(sample)
    save_goldens(faithfulness_goldens, path=FAITHFULNESS_GOLDEN_PATH)
    print(f"Wrote {len(faithfulness_goldens)} goldens to {FAITHFULNESS_GOLDEN_PATH}")
