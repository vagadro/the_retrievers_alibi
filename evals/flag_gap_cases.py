"""
evals/flag_gap_cases.py
========================
Flag "gap cases": questions where standalone retrieval looked good
(deterministic precision/recall in the top quartile) but pipeline-level
context relevance was still bad.

Thresholds are computed ONLY from the `dev` split (not `holdout`), so the
later hand-labeling validation is a genuine test of the automated pipeline,
not something the thresholds were tuned on. RAGAS is used as the gate (not
deepeval): deepeval's per-statement scoring runs low on whole-paragraph
chunks even for good retrieval, so it's kept as diagnostic evidence for the
taxonomy step instead.

RAGAS_CUTOFF is a fixed value, not a literal percentile: 75.7% of dev
questions score a perfect 1.0 on RAGAS's ContextRelevance, so a literal
bottom-quartile percentile also computes to 1.0 and flags every row (a
no-op gate). 0.5 matches the actual break in the observed score histogram
(RAGAS only takes values in {0, 0.5, 0.75, 1.0} on this pilot); scores of
0.5 and 0.0 together are ~21% of dev, close to a real bottom-quartile-sized
group and a meaningfully "not fully relevant" bucket.

HOLDOUT: this script also applies the exact same dev-derived cutoffs (never
recomputed from holdout) to the holdout split, writing a separate
`holdout_gap_cases.json` with a blank `hand_label` field per row. Holdout's
cases are never used to shape the RAGAS cutoff, the precision/recall
cutoffs, or the taxonomy category definitions/classifier prompt, so
hand-labeling them (before running classify_taxonomy.py on them) gives an
unbiased kappa validation sample instead of re-testing the method on the
data used to build it.

    python -m evals.flag_gap_cases
"""

import json

INPUT_PATH = "evals/results/analysis_dataset.json"
OUTPUT_PATH = "evals/results/gap_cases.json"
HOLDOUT_OUTPUT_PATH = "evals/results/holdout_gap_cases.json"
TOP_QUARTILE = 0.75
RAGAS_CUTOFF = 0.5


def percentile(values, q):
    values = sorted(values)
    idx = round(q * (len(values) - 1))
    return values[idx]


def main():
    with open(INPUT_PATH) as f:
        rows = json.load(f)

    dev_rows = [r for r in rows if r["split"] == "dev"]
    holdout_count = len(rows) - len(dev_rows)

    precision_cutoff = percentile([r["deterministic_precision"] for r in dev_rows], TOP_QUARTILE)
    recall_cutoff = percentile([r["deterministic_recall"] for r in dev_rows], TOP_QUARTILE)

    print(f"dev: {len(dev_rows)} questions, holdout (untouched): {holdout_count} questions")
    print(f"precision top-quartile cutoff (>=):  {precision_cutoff:.3f}")
    print(f"recall top-quartile cutoff (>=):     {recall_cutoff:.3f}")
    print(f"RAGAS fixed cutoff (<=):             {RAGAS_CUTOFF:.3f}")

    good_retrieval = [
        r for r in dev_rows
        if r["deterministic_precision"] >= precision_cutoff and r["deterministic_recall"] >= recall_cutoff
    ]
    print(f"good-retrieval rows (top quartile P and R): {len(good_retrieval)}/{len(dev_rows)} ({len(good_retrieval)/len(dev_rows):.1%})")

    gap_cases = [r for r in good_retrieval if r["ragas_context_relevance"] <= RAGAS_CUTOFF]
    print(f"gap cases flagged: {len(gap_cases)}/{len(good_retrieval)} of good-retrieval rows")

    no_deepeval = sum(1 for r in gap_cases if r.get("deepeval_excluded"))
    if no_deepeval:
        print(f"  ({no_deepeval}/{len(gap_cases)} gap cases have no deepeval diagnostic scores, rate-limit excluded)")

    with open(OUTPUT_PATH, "w") as f:
        json.dump(gap_cases, f, indent=2)
    print(f"Wrote {len(gap_cases)} gap cases to {OUTPUT_PATH}")

    # HOLDOUT: same cutoffs computed above, never recomputed from holdout itself.
    holdout_rows = [r for r in rows if r["split"] == "holdout"]
    holdout_good_retrieval = [
        r for r in holdout_rows
        if r["deterministic_precision"] >= precision_cutoff and r["deterministic_recall"] >= recall_cutoff
    ]
    holdout_gap_cases = [r for r in holdout_good_retrieval if r["ragas_context_relevance"] <= RAGAS_CUTOFF]

    print()
    print(f"holdout: {len(holdout_rows)} questions (same dev-derived cutoffs applied, not recomputed)")
    print(f"holdout good-retrieval rows: {len(holdout_good_retrieval)}/{len(holdout_rows)}")
    print(f"holdout gap cases flagged: {len(holdout_gap_cases)}/{len(holdout_good_retrieval)} of good-retrieval rows")

    holdout_output = []
    for r in holdout_gap_cases:
        row = dict(r)
        row["hand_label"] = None
        holdout_output.append(row)

    with open(HOLDOUT_OUTPUT_PATH, "w") as f:
        json.dump(holdout_output, f, indent=2)
    print(f"Wrote {len(holdout_output)} holdout gap cases to {HOLDOUT_OUTPUT_PATH} (hand_label left blank)")


if __name__ == "__main__":
    main()
