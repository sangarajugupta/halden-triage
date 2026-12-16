# B2 error analysis

All numbers from `src/01_classical.py` (baseline TF-IDF + LR, stratified 80/20, seed 42, 4,000 held-out rows). The 5 misrouted examples per pair that I read are in `outputs/b2_misroutes_to_read.md`.

## Three most confused desk pairs

| Pair | Misroutes (both directions) | Likely cause |
|---|---|---|
| Credit reporting <-> Debt collection | 200 | Credit-report disputes quote collection vocabulary. Several "Credit reporting" complaints paste a bureau tradeline ("Account Type: Collection Agency/Attorney", "Payment After Charge off/Collection") or a collector's letter, and cite the FDCPA while asking for removal from a report. The words are collection words but the ask is a report correction. |
| Credit reporting <-> Cards | 87 | Two kinds of overlap: card complaints whose problem is a hard inquiry or a card account on the report ("who ran a hard copy of my report? SYNCB"), and credit-reporting complaints about an unrequested card that appeared in the report (identity theft). The product label depends on where the customer first noticed the problem. |
| Cards <-> Bank and transfers | 48 | The same institutions sell both products. Card-desk complaints name banks (Wells Fargo, Bank of America, Navy Federal) and talk about deposits, returned-check fees or a stolen debit card; the prepaid-card product sits under Cards but reads like a checking account. |

## Leakage re-split (rows sharing the first 60 characters kept on one side)

| Split | Accuracy | Macro-F1 |
|---|---|---|
| Stratified (C2 baseline) | 0.863 | 0.729 |
| Grouped by first 60 characters | 0.873 | 0.710 |

- 5,174 of 20,000 narratives share their first 60 characters with another narrative (15,807 distinct openings overall). The biggest groups are template letters ("In accordance with the Fair Credit Reporting act. The List o..." appears 400 + 188 times).
- In the stratified split, 940 of 4,000 held-out complaints (23.5%) have an opening that also occurs in the training set.
- Macro-F1 fell by about 0.02 under the grouped split, which is the direction leakage predicts: near-copies of training complaints were helping the stratified score.
- Accuracy rose by 0.01, but the grouped test set is 64.0% Credit reporting against 60.4% overall, and Credit reporting is the easiest desk, so that rise comes from the changed class mix, not better modelling.
- What it tells me: the first split was slightly optimistic for the small desks, but the effect is modest and from one seed, so I would claim no more than "slightly inflated". I would report the grouped numbers.
