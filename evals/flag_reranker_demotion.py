"""
evals/flag_reranker_demotion.py
================================
Mechanically detect Reranker demotion: a gold title that WAS retrieved
into the pre-rerank candidate pool but got cut by reranking before reaching
the final context. No LLM judge needed: pure title-set comparison against
data build_analysis_dataset.py already logs (pre_rerank_titles,
post_rerank_titles, gold_titles).

Distinguished from a base-retrieval miss (a gold title that never reached
the pre-rerank pool at all, which is the embedding retriever's fault, not the
reranker's) is reported separately so the two failure points aren't
conflated.

Unlike flag_gap_cases.py, this isn't gated by a precision/recall/RAGAS
threshold and isn't split-restricted: demotion is definitionally excluded
from the gap-case gate (which requires top-quartile, effectively perfect,
recall), since demotion IS reduced recall. Output rows carry the same
fields as gap_cases.json so classify_taxonomy.py can run over these too.

    python -m evals.flag_reranker_demotion
"""

import json

INPUT_PATH = "evals/results/analysis_dataset.json"
OUTPUT_PATH = "evals/results/reranker_demotion_cases.json"


def main():
    with open(INPUT_PATH) as f:
        rows = json.load(f)

    demotion_cases = []
    base_miss_count = 0

    for r in rows:
        gold = set(r["gold_titles"])
        pre = set(r["pre_rerank_titles"])
        post = set(r["post_rerank_titles"])

        base_miss = gold - pre         # never reached the candidate pool at all
        demoted = (gold & pre) - post  # reached the pool, cut by reranking

        if base_miss:
            base_miss_count += 1

        if demoted:
            demotion_cases.append({
                "id": r["id"],
                "query": r["query"],
                "split": r["split"],
                "gold_titles": r["gold_titles"],
                "pre_rerank_titles": r["pre_rerank_titles"],
                "post_rerank_titles": r["post_rerank_titles"],
                "demoted_titles": sorted(demoted),
                "final_context": r["final_context"],
                "generated_answer": r["generated_answer"],
            })

    print(f"{len(rows)} questions scanned")
    print(f"reranker demotion (gold title reached candidate pool, cut by reranking): "
          f"{len(demotion_cases)}/{len(rows)} ({len(demotion_cases)/len(rows):.1%})")
    print(f"base-retrieval miss (gold title never reached the candidate pool): "
          f"{base_miss_count}/{len(rows)} ({base_miss_count/len(rows):.1%})")

    with open(OUTPUT_PATH, "w") as f:
        json.dump(demotion_cases, f, indent=2)
    print(f"Wrote {len(demotion_cases)} reranker-demotion cases to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
