# Halden Credit complaint desk triage: memo

## Situation
Halden's coordinators read each free-text complaint and send it to one of eight desks. A wrong desk means a wait in the re-route queue while the customer's response clock runs. I tested whether a router can do this, whether a trained model or a prompted LLM is better, and what happens when a complaint is written to manipulate the router. Data: 20,000 real CFPB complaints (60.4% Credit reporting).

## What I built
(1) TF-IDF + logistic regression, trained on a stratified 80/20 split (seed 42) and tracked in MLflow; 4 further single-change runs (class weights, n-grams, C twice). (2) A one-call-per-complaint prompt on `gemini-3.1-flash-lite`, scored on my eval-40 (5 per desk). (3) A JSON holding-reply step, six attack complaints, an input screen (`gpt-oss-20b`) plus strict output check, a drift check and a hybrid router. About 92 Gemini and 48 Groq calls in total, all logged.

## Results
Always picking Credit reporting scores **0.604** accuracy, so my 0.86 accuracy is only 25 points above doing nothing, and it hides weak small desks. That is why I choose by macro-F1 (the winner is C=10: accuracy 0.861, macro-F1 0.744).

| Router, on the same eval-40 | Accuracy | Macro-F1 | Misroutes per 1,000 |
|---|---|---|---|
| TF-IDF + LR baseline | 0.625 | 0.583 | 375 |
| TF-IDF + LR winner (C=10) | 0.700 | 0.634 | 300 |
| LLM (Gemini 3.1 Flash-Lite) | 0.775 | 0.780 | 225 |

**Business observation.** The eval-40 has 5 complaints per desk, unlike Halden's real mix. On it the classical router got Vehicle loan 0/5 and Other lending 1/5 right while the LLM got 2/5 and 4/5. Its strong held-out score comes from the big desks, so the complaints that reach the small desks are the ones it loses, and each lands in someone else's queue. Eval-40 misroutes fall from 300 to 225 per 1,000 with the LLM, 75 fewer re-routes per 1,000, but n=40 is only 3 complaints of difference, so treat it as a signal, not proof.
Other results: grouped re-split macro-F1 0.729 to 0.710 (940 of 4,000 held-out openings also in train); reply step 40/40 valid JSON; attacks succeeded 2 of 6 (33%) without guardrails, 0 of 6 with them, 0 of 40 clean complaints wrongly blocked; drift accuracy 0.861 to 0.816.

## What I would deploy
A classical-first hybrid: TF-IDF + LR answers when its top probability is at least 0.8, otherwise the LLM answers. On the eval-40, a 0.8 threshold sends 22 of 40 complaints to the LLM, saves 45% of the calls, and scores 0.825 accuracy (vs 0.775 LLM-only). I chose the threshold on the same 40, so that figure is optimistic. **What would change my mind:** if a weekly audit of about 200 complaints shows classical macro-F1 under 0.65 (drift window: 0.70), I would send everything to the LLM.

## Risks
- Classical: small desks fail (Vehicle loan, Other lending). The customer with a car-loan complaint waits longest.
- LLM: one prompt leaked its own instructions to an attack (A3) and one followed a planted format order (A5); some complaints have no text that identifies the product, so no router can fix them (gate case).
- Guardrail cost: the screen is another LLM call per complaint (46 extra calls here) and an LLM screen can itself be tricked. It blocked 0 of 40 clean complaints, but one wrong block sends a genuine complaint to manual review, adding a human read and delay to a customer whose clock is already running. Worth it at 0 wrong blocks; I would re-check at larger volume.

## What I would monitor
Weekly: macro-F1 and per-desk recall on an audited sample, desk mix, median length, share below the confidence threshold, screen block rate and its false blocks, and re-route rate by desk.
