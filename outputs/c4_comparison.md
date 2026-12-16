| router                        |   accuracy |   macro_f1 |   misroutes_per_1000 |
|:------------------------------|-----------:|-----------:|---------------------:|
| TF-IDF + LR baseline (C2)     |      0.625 |      0.583 |                  375 |
| TF-IDF + LR winner (C=10, B1) |      0.7   |      0.634 |                  300 |
| LLM (gemini-3.1-flash-lite)   |      0.775 |      0.78  |                  225 |