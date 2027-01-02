# Talk outline — 15 minutes

Audience: your research group. They have seen the budget of Project 1. Most of them read every error bar as "the truth is in here with 90 % probability". The talk has one message:

> "Three 90 % intervals, three different promises. For our maps I would deliver this one, with this sentence beside it."

Give it to at least one listener, or record it and listen once. Questions come after the fifteen minutes and are not part of them.

## Slides and minutes

| # | Slide | Content | Minutes |
|---|---|---|---|
| 1 | One plot, three intervals | The same plot with its GUM, Bayesian and conformal interval. Ask the listeners to write down what each promises | 1 |
| 2 | Where the numbers come from | The retrieval in one line; the budget from Project 1; the leading row per plot is the time since the reference, and it is assumed | 1.5 |
| 3 | GUM: the promise | Repetitions in which every listed effect is drawn again | 1.5 |
| 4 | Bayes: the promise | $F$ given the data, the prior and the model. With and without the error of the band depth: one picture with two widths | 2 |
| 5 | Conformal: the promise | Rank of a new score among the old ones, drawn on a line. What a label is here | 2 |
| 6 | **Each one failing** | Three panels: missing row; learned band depth; panel in the centre of the frame. One number each | 3 |
| 7 | How many calibration flights | Scores from one flight, from twenty. More plots per flight change little. We have … flights | 1 |
| 8 | **The statement table** | Reduced to three rows and three columns: assumes, averages over, broken by | 2 |
| 9 | What I would deliver | The interval, the sentence beside it, the labels to collect next | 1 |

The minutes add up to fifteen. Slides 6 and 8 carry the talk: if time runs short, cut from 2, 3 and 7, never from 6 and 8.

## Rules

- One statement per slide, written as its title: "A panel in the centre says nothing about the corners", not "Conformal results".
- Each time you say "90 %", say of what.
- Say for every number whether it was simulated, and put "synthetic data" in a corner of every slide where it applies.
- No proof in the talk. The rank argument takes one drawing.
- Do not present a winner. The methods answer different questions.
- Rehearse once with a clock. Over 16 minutes costs points on the rubric.

## Questions to prepare for

1. Which of the three would you put on a map, and why not the others?
2. The GUM and the Bayesian interval are the same. Why do both?
3. You have thousands of pixels with labels. Why is that not enough for a conformal interval?
4. Conformal prediction needs no model. Why do you still need the budget?
5. Your labels come from a panel. What do they say about a canopy?
6. What would you see in the data if the scale of the spectrometer were wrong by 6 %?
7. How many flights would change your recommendation?

Write a three-sentence answer to each before the talk. Question 1 is always asked.

## After the talk

Compare what the listeners wrote on slide 1 with the statement table. Note in `log/README.md` which promise was misread most often, and the question you could not answer. Both are entries for `log/errors.md`.
