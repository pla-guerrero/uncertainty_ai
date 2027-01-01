# Logs

Three small files, ten minutes a week. They are what makes the hour estimates honest and the review schedule work.

| File | What goes in | When |
|---|---|---|
| `hours.csv` | actual hours per activity code, and your confidence (0–1) that you could reproduce the week's derivation cold | end of each week |
| `errors.md` | every miss, typed (concept, assumption, algebra, incomplete), with the card you made from it | when marking |
| `progress.yaml` | the date each week was finished; `make due` reads it | end of each week |

Weeks 0–2 are the pilot. After Week 1.2, compare logged hours with the time budgets in the READMEs. If the ratio is far from 1, scale every later budget by it, or cut stretch items, before going on.

At each gate, the Brier score of the confidences in `hours.csv` against the gate results measures your own calibration.
