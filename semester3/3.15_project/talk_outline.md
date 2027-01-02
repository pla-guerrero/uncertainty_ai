# Talk outline — 15 minutes

Audience: your research group. They have seen the budget and the three intervals. Several of them would like to train a network on their own flights. The talk has one message:

> "The network beats our standard retrieval in flights like those it was trained on. Two fitted coefficients beat the network. Neither knows when it is outside its range, and the labels do not tell us everything."

Change the message if your numbers say something else. Give the talk to at least one listener, or record it and listen once. Questions come after the fifteen minutes and are not part of them.

## Slides and minutes

| # | Slide | Content | Minutes |
|---|---|---|---|
| 1 | A test error of 0.05 | The same network: error on held-out patches and error in new flights. Ask the listeners which one they usually report | 1 |
| 2 | What a network could add | The budget; its largest row is a drift with a known cause | 1.5 |
| 3 | The rule, fixed beforehand | Lower interval score than the FLD, and coverage of at least 85 %, in new flights | 1 |
| 4 | Four retrievals | FLD, two coefficients, hybrid, direct, in one picture; the learned correction | 2 |
| 5 | **Where the uncertainty comes from** | Spread, learned noise, budget: three bars within the flights and in new ones | 2.5 |
| 6 | The verdict | Scores with intervals; the repair beside the network; number of training flights | 2 |
| 7 | Three shifts | Late, low sun, haze: what is seen, what is done | 2 |
| 8 | **What no label shows** | Apparent and true coverage side by side | 2 |
| 9 | What I would do | The retrieval for now, the flights to label next, the decision then | 1 |

The minutes add up to fifteen. Slides 5 and 8 carry the talk: if time runs short, cut from 2, 4 and 7, never from 5 and 8.

## Rules

- One statement per slide, written as its title: "The ensemble agrees and is wrong", not "Ensemble results".
- Every number comes with its flights: training, new, shifted.
- Say for every number whether it was simulated, and put "synthetic data" in a corner of every slide where it applies.
- No loss function on a slide. "It learns a correction and the scatter around it" is enough.
- Show the repaired FLD as prominently as the network.
- Rehearse once with a clock. Over 16 minutes costs points on the rubric.

## Questions to prepare for

1. Should we use the network on the next campaign?
2. Why not train on all flights, and test on random patches?
3. Would a larger network or a larger ensemble close the gap?
4. If two coefficients do as well, why did you train a network?
5. How would you notice in the field that a flight is outside the range?
6. The coverage on injected labels is above 90 %. What is missing?
7. How many labelled flights would change your answer?

Write a three-sentence answer to each before the talk. Question 1 is always asked.

## After the talk

Note in `log/README.md` how many listeners had been reporting errors on random patches, and the question you could not answer. Both are entries for `log/errors.md`.
