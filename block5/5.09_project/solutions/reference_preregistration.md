# Reference pre-registration — Project 5

A worked example of form. **It proves nothing about foresight.** The author wrote the simulator, knew Week 5.4's result and had run planner and pattern against each other before sealing; field 2 lists those runs. Only the machine-readable half, `CHOICES`, was sealed before the held-out fields were flown, and it was not changed afterwards. **This written half was typed after the first execution**, so fields 10 and 11 are a reconstruction. In your project that order would fail gate G2.

| | Field | Entry |
|---|---|---|
| 1 | Date, commit, who | 2 January 2027; course author; fingerprint in `preregistration.json` |
| 2 | Runs seen so far | Week 5.4: planner better by 0.62 points of area, no shared errors. With this simulator, planner minus pattern in decision cost: 40 fields, +0.0153 ± 0.0165; 150 fields without tilt, +0.0026 ± 0.0080; the same without any displacement, −0.0006 ± 0.0078; the pilot of M3, 40 fields, −0.0082 ± 0.0128. None resolved, signs mixed. No setting of planner or field was changed because of them; the number of 300 fields was chosen with them and the running time in view |
| 3 | Question and population | Simulated fields of 120 m from the believed world, 240 s, the assumed vehicle, camera and costs |
| 4 | Unit | The field: its plots share offset, displacement and path. 300 for the primary comparison, 100 for each secondary case, 99 for calibration |
| 5 | The opponent | The best of 33 lawnmowers by expected cost before take-off. Climb, stops and turns on the clock of both; the return flight for neither |
| 6 | The planner | Greedy, one leg ahead, expected decision cost per second, 97 way-points at three altitudes; believes the world of M1 |
| 7 | Primary analysis | Realised decision cost per plot; two-sided paired *t* test over fields, 5 %; the planner is adopted if it is better and its area interval covers at least 0.85 |
| 8 | Secondary analyses | Ablation, family of four; nine cases, one family; Holm in each. Stopping rule: two differences, exploratory, not corrected |
| 9 | Intervals | 90 %; factors from 99 simulated fields; four wrong worlds: patch size, noise law, offset, displacement, one for each assumption of the reading and the kernel |
| 10 | Expectation | A small advantage of the planner, below 0.01, perhaps not resolved. A difference below 5 % of the cost would not pay for the added complexity (judgement) |
| 11 | What would change my mind | Pattern kept if the difference is not resolved. Map distrusted if the area interval covers less than 0.85 in the believed world |
| 12 | Reported whatever happens | The primary difference, every case, coverage in every world, the runs of field 2 |

**Deviations:** none in the sealed choices. After the seal: a printed line and a field of the datasheet were added, and the notebook was executed again with identical numbers; the comparison was repeated on 1500 new fields (`solutions/replication.py`). That repetition is not part of the sealed analysis and is reported beside it.
