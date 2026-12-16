# Model card: Halden complaint desk router (classical)

**Model:** TF-IDF (unigrams, sublinear tf) + logistic regression, C=10, no class weights. Chosen from 5 runs by held-out macro-F1 (`b1_C_10`).

**Intended use:** suggest one of eight desks for a free-text consumer complaint so a coordinator can confirm it. Best used with a confidence threshold that sends unsure complaints to a person or the LLM.

**Data:** 20,000 real CFPB complaints (Sep 2023 - Mar 2024) with CFPB product mapped to a desk; 60% Credit reporting, 1.5% Other lending. Narratives are scrubbed (85% contain `XXXX`). Duplicate texts were removed, but 5,174 narratives share an opening with another one.

**Metrics (stratified 80/20 held-out, seed 42):** accuracy 0.861, macro-F1 0.744. Always-Credit-reporting scores 0.604 accuracy. Grouped re-split (baseline params): accuracy 0.873, macro-F1 0.710. Drift window (Nov-Dec 2025): accuracy 0.816, macro-F1 0.698. Eval-40 (balanced, n=40): accuracy 0.700, macro-F1 0.634.

**Known failure modes:** Vehicle loan (0/5 on eval-40) and Other lending (1/5): small desks lose to the big ones. Credit reporting vs Debt collection and Cards are confused because the same words appear in both (see `docs/b2_error_analysis.md`). Complaints that never name the product cannot be routed correctly by any text model. Scores fall when the mix shifts (drift check).

**Must never be used for:** deciding anything about a customer (credit, collections action, complaint validity or priority by customer); fully automatic routing with no re-route path; routing legal, fraud or hardship complaints without a human reading them; any product or lender outside the eight desks; use on data that is not CFPB-style narratives without re-evaluation.

# Drift check (A3)

| | Held-out (Sep23-Mar24) | Drift (Nov-Dec 2025) |
|---|---|---|
| Accuracy | 0.861 | 0.816 |
| Macro-F1 | 0.744 | 0.698 |
| Median narrative length | 790 | 965 |
| Share with XXXX | 85.0% | 81.9% |
| Credit reporting share | 60.4% | 53.6% |
| Bank and transfers share | 9.9% | 14.4% |
| Student loan F1 | 0.894 | 0.696 |
| Other lending F1 | 0.400 | 0.276 |

**Finding:** things did change. Accuracy fell 4.5 points and macro-F1 4.6 points, most of it in the small desks (Student loan F1 -0.20, Other lending -0.12). Only 0.5% of drift tokens are unseen in the training vocabulary and retraining on the full sample gives the same score (0.8165), so the cause is a shift in desk mix and how complaints read (longer narratives), not missing vocabulary. Student loan has about 28 drift complaints, so that single figure is noisy.

**What I would monitor weekly:** per-desk share and per-desk recall on an audited sample of about 200 complaints, macro-F1 (not accuracy), the share of complaints under the confidence threshold, median length, and the re-route rate by desk. Retrain or switch to the LLM first if macro-F1 on the audit falls below 0.65.
