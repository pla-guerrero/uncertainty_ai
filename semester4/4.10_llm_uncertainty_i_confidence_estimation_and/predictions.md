# Predictions — Week 4.10

Commit your numbers before opening the lab. A small transformer is trained on a synthetic corpus of facts; about 60 % of its answers are right. AUROC is for detecting wrong answers.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Four meanings with probabilities 0.5, 0.3, 0.15, 0.05: bias of the plug-in entropy from ten samples, and after Miller–Madow | | |
| 2 | 40 equally likely meanings, ten samples: bias of the plug-in entropy (the entropy is 3.69) | | |
| 3 | Mean semantic entropy for facts absent from the corpus (40 possible values) | | |
| 4 | Mean exact entropy of the strings against that of the meanings, on the test questions | | |
| 5 | Share of its answers the model declares "certain", when the corpus says "certain" in 85 % of such statements | | |
| 6 | AUROC of semantic entropy when correctness is judged by meaning | | |
| 7 | AUROC of the answer's length, by meaning and by ROUGE-L against a two-word reference | | |
| 8 | Semantic entropy minus length, under the lexical metric: sign and size | | |
| 9 | AUROC of semantic entropy for misconceptions against known facts | | |
| 10 | The same for P(True) and for a probe that was trained on correctness labels | | |
