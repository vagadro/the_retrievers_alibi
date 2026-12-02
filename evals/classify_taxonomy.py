"""
evals/classify_taxonomy.py
============================
Methodology step 6: for each flagged gap case, assign a taxonomy category.

Query drift and Reranker demotion are structurally excluded from the
checklist (see reachable_categories()): Query drift needs query rewriting
(not built) and Reranker demotion needs recall < 1.0, impossible under the
gap-case gate (every gap case has recall == 1.0 by construction). These are
computed and removed in code rather than described as "ruled out" in the
prompt: an LLM instructed to self-exclude a category can still pick it
anyway, so the safer design is to never offer it as an option at all.

Design: an explicit, ORDERED elimination checklist, not a flat menu of five
independent category descriptions. The model walks the steps in sequence
and stops at the first one that applies:
    1. Does a SINGLE chunk, alone, already fully answer the question?
       -> Judge disagreement (RAGAS's low score doesn't match the content).
    2. Else: do TWO OR MORE chunks, combined, fully and definitively
       answer it (name the specific chunks/facts)? -> Fragmentation.
    3. Else: does the question's premise conflict with a chunk, or is a
       real-world name being confused between two different entities?
       -> Source defect.
    4. Else: is at least ONE genuinely relevant claim present, just not
       enough to fully answer? -> Incomplete evidence.
    5. Else (nothing relevant at all): None of the above.
These are mutually exclusive by construction (each step's "else" carries
into the next), which avoids the failure mode of comparing five
independent descriptions and picking "whichever sounds closest". An
ordered elimination forces the model to actually rule earlier, more
specific categories out before reaching a broader one, rather than
pattern-matching to whichever category happens to be worded most crisply.

Category notes:
- Judge disagreement is checked first and is content-based: does a single
  chunk already answer the question, independent of what any other judge
  score says. RAGAS is the gate that flags a case as a "gap" in the first
  place, so when a single chunk turns out to be sufficient, RAGAS's score
  was simply wrong about that specific chunk.
- Incomplete evidence sits between Fragmentation and None of the above: at
  least one genuine, relevant claim exists, but even combining everything
  retrieved doesn't produce a complete answer. This is different from
  Fragmentation (where combining chunks WOULD fully resolve it) and from
  None of the above (where nothing relevant exists anywhere).

Includes whether the generator abstained: abstention is strongly
downstream of the same mechanism that produces low context relevance in
most cases, so it's real evidence for several categories, not a separate
signal to ignore.

    python -m evals.classify_taxonomy
    python -m evals.classify_taxonomy evals/results/holdout_gap_cases.json evals/results/holdout_taxonomy_classifications.json
"""

import json
import sys
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

INPUT_PATH = "evals/results/gap_cases.json"
OUTPUT_PATH = "evals/results/taxonomy_classifications.json"
JUDGE_MODEL = "gpt-4.1-mini"

# Query drift and Reranker demotion are excluded structurally (see
# reachable_categories()) and never appear in the checklist below.
CHECKLIST_CATEGORIES = [
    "Judge disagreement",
    "Fragmentation",
    "Source defect",
    "Incomplete evidence",
    "None of the above",
]

prompt = ChatPromptTemplate.from_template(
    """You are diagnosing why a RAG pipeline's CONTEXT RELEVANCE score (RAGAS)
was low for a specific question, despite the retriever finding the right
documents (precision/recall were both in the top quartile for this
pipeline). {excluded_note}

Work through these steps IN ORDER. Stop at the first one that applies --
do not compare all five as if picking from a menu; each step assumes the
previous ones already failed.

STEP 1 -- Judge disagreement: Does ONE single chunk in the final context,
read completely on its own with every other chunk ignored, already fully
and directly answer the question? If yes, RAGAS's low score is simply
wrong given that one chunk -- category is "Judge disagreement". Quote the
one chunk. If no single chunk alone suffices, go to step 2.

STEP 2 -- Fragmentation: Do TWO OR MORE chunks, when their facts are
combined, produce a COMPLETE, definitive answer -- nothing left missing or
approximate? You must name the specific fact from each of the two (or
more) chunks. Two valid shapes: (a) multiple facts about the same subject
spread across chunks, or (b) two DIFFERENT, correctly-identified entities
(no name collision) each with their own chunk, where combining both fully
resolves the question (e.g. one entity's chunk confirms a property and the
other's chunk is silent on it, and for a yes/no comparison that silence
is itself enough to answer definitively). If combining chunks would still
leave something unconfirmed, this step does NOT apply -- go to step 3.

STEP 3 -- Source defect: Does the question's own premise directly
CONTRADICT a fact plainly stated in a chunk about the correct, unambiguous
entity (e.g. question attributes an action to X, but X's chunk says
someone else did it; or the question combines two true facts about two
different subjects as if they were one)? OR is there a real entity-name
collision -- two DIFFERENT real-world entities sharing a near-identical
name, where the question/gold-label intends one but the chunks are about
the other? (A name that only coincidentally appears in an unrelated
distractor chunk does NOT count -- only the entities the question is
actually about.) If neither applies, go to step 4.

STEP 4 -- Incomplete evidence: Is there at least ONE genuinely relevant
claim present in the retrieved chunks -- even if it's only a partial
match, addresses only one side of a comparison, or answers a narrower
version of the question -- such that SOME real evidence exists but even
combining everything retrieved still does not produce a complete,
definitive answer? If yes, category is "Incomplete evidence". If truly
nothing relevant exists anywhere in the retrieved text, go to step 5.

STEP 5 -- None of the above: Nothing in the retrieved chunks is genuinely
relevant to the question, not even partially.

QUESTION: {query}

GOLD (ground-truth) TITLES: {gold_titles}
PRE-RERANK CANDIDATE TITLES (top 20, before reranking): {pre_rerank_titles}
FINAL TITLES (top 5, after reranking, what the generator saw): {post_rerank_titles}

FINAL CONTEXT (the actual chunk text handed to the generator, numbered):
{final_context}

GENERATED ANSWER: {generated_answer}
DID THE GENERATOR ABSTAIN (say "I don't have enough information")?: {abstained}

deepeval's context relevancy score: {deepeval_score} -- reason: {deepeval_reason}
RAGAS's context relevancy score: {ragas_score}

Respond with JSON only, in this exact shape:
{{"step_reached": <1-5, the step number that fired>,
  "category": "<the category name from that step, exactly as written>",
  "justification": "<2-4 sentences, quoting the specific chunk(s)/evidence that made this step fire, and briefly why the earlier steps did NOT apply>"}}
"""
)

llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0)
chain = prompt | llm | JsonOutputParser()


def reachable_categories(case: dict) -> list[str]:
    """Structurally exclude categories this case cannot be, instead of
    listing them and trusting the model to self-exclude (see module
    docstring; that failed on a real case). Reranker demotion needs a
    gold title missing from the final context, which is impossible when every
    gold title made it through (recall == 1.0, which every gap case has
    by construction of the top-quartile gate). Query drift needs query
    rewriting, which doesn't exist in this pipeline, so it is always excluded."""
    return list(CHECKLIST_CATEGORIES)


def classify(case: dict) -> dict:
    deepeval = case.get("deepeval_contextual_relevancy")
    abstained = "don" in case["generated_answer"].lower() and "enough information" in case["generated_answer"].lower()
    cats = reachable_categories(case)

    numbered_context = "\n\n".join(
        f"[{i + 1}] {chunk}" for i, chunk in enumerate(case["final_context"])
    )

    result = chain.invoke({
        "excluded_note": (
            "Query drift and Reranker demotion have already been ruled out "
            "mechanically for this case -- do not consider them."
        ),
        "query": case["query"],
        "gold_titles": case["gold_titles"],
        "pre_rerank_titles": case["pre_rerank_titles"],
        "post_rerank_titles": case["post_rerank_titles"],
        "final_context": numbered_context,
        "generated_answer": case["generated_answer"],
        "abstained": abstained,
        "deepeval_score": deepeval["score"] if deepeval else "N/A (rate-limit excluded)",
        "deepeval_reason": deepeval["reason"] if deepeval else "N/A",
        "ragas_score": case["ragas_context_relevance"],
    })

    # Defense in depth: don't silently trust the model stayed inside the
    # checklist's five categories (a flat-menu version failed this once).
    if result.get("category") not in cats:
        result["off_menu"] = True
        print(f"  WARNING: model picked '{result.get('category')}', not in allowed set {cats}")

    return result


def main():
    # Optional CLI overrides, e.g. to run over holdout_gap_cases.json instead
    # of the default dev-derived gap_cases.json, without touching that file:
    #     python -m evals.classify_taxonomy evals/results/holdout_gap_cases.json evals/results/holdout_taxonomy_classifications.json
    input_path = sys.argv[1] if len(sys.argv) > 1 else INPUT_PATH
    output_path = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_PATH

    with open(input_path) as f:
        gap_cases = json.load(f)

    results = []
    for i, case in enumerate(gap_cases):
        result = classify(case)
        result["id"] = case["id"]
        result["query"] = case["query"]
        results.append(result)
        step = result.get("step_reached", "?")
        print(f"[{i + 1}/{len(gap_cases)}] step {step}: {result['category']:20s} | {case['query'][:55]}")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {len(results)} classifications to {output_path}")

    from collections import Counter
    dist = Counter(r["category"] for r in results)
    print("\nDistribution:")
    for cat, n in dist.most_common():
        print(f"  {cat}: {n}/{len(results)} ({n/len(results):.1%})")


if __name__ == "__main__":
    main()
