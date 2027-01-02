# Talk outline — 15 minutes

Audience: your research group. They know the instrument and the FLD; most of them have not seen an effects table. The talk has one message, and it is the answer to the project's question:

> "Per pixel the uncertainty of $F$ is … and is set by …; per plot it is … and is set by …; and this is how I know."

Give it to at least one listener, or record it and listen once. Questions come after the fifteen minutes and are not part of them.

## Slides and minutes

| # | Slide | Content | Minutes |
|---|---|---|---|
| 1 | The question | One sentence and one picture of the instrument over a field. What is being measured, at which two scales | 1 |
| 2 | Why it is hard | $F$ is about 2 % of the radiance in the band and 1 % of it on the continuum: the retrieval is a small difference of large numbers. One line of arithmetic: a relative error between the bands is amplified by about 100 | 1.5 |
| 3 | The measurement model | From digital numbers to $F$: calibration line per camera, band depth from the reference or from an irradiance. Both routes on one slide, as a diagram, not as equations only | 1.5 |
| 4 | The effects table | Table 1, reduced to five or six rows. Explain the columns once, on one row: why "common between pixels" and "independent between pixels" lead to different plot means | 2 |
| 5 | Calibration | What was fitted; the two numbers that matter: common mode and differential mode of the gains. The spectrometer's percent figure and why it is not the problem | 1.5 |
| 6 | Propagation | Law of propagation and Monte Carlo through the same function; one plot showing that they agree; one sentence on the tolerance of that agreement | 1 |
| 7 | **The budget** | Figure 5. Per pixel and per plot side by side. Name the three largest bars at each scale. Say which bars are measured and which are assumed | 2.5 |
| 8 | With and without a reference | The two routes on the same axis: what the reference buys, in numbers | 1 |
| 9 | **Validation** | Figure 6 and the two or three numbers of Table 4. One failure you met and what it taught. What no test has checked | 2 |
| 10 | What I would do next | The weakest assumption and how far the result moves with it. The one measurement that would shrink the plot-level uncertainty most | 1 |

The minutes add up to fifteen. Slides 7 and 9 carry the talk: if time runs short, cut from 2, 5 and 6, never from 7 and 9.

## Rules

- One statement per slide, written as its title: "Per plot, noise no longer matters", not "Results".
- Every number on a slide has a unit and says whether it is per pixel or per plot, and whether it is measured or assumed.
- No table with more than six rows. No equation that you do not explain.
- Say "standard uncertainty" once, define it, and then use it consistently. If you show an interval, say its coverage.
- If the numbers are from the stand-in, every such slide says "synthetic data" in a corner.
- Rehearse once with a clock. Over 16 minutes costs points on the rubric.

## Questions to prepare for

1. Which single number in your budget do you trust least, and what would it take to measure it?
2. Your per-pixel coverage is 95 %. Why is that not enough to trust a plot mean?
3. The spectrometer is calibrated to 2 %. Why is the uncertainty of $F$ not 2 %?
4. What does the null test on the reference not tell you about vegetation?
5. If you flew the same field four times, which part of the uncertainty of the mean would not shrink?
6. Why did you need a Monte Carlo at all, if the first-order result was the same?
7. What would change in the budget with a camera of twice the field of view?

Write a three-sentence answer to each before the talk. Question 1 is always asked.

## After the talk

Note in `log/README.md`: the question you could not answer, and the slide where the listeners were lost. Both are entries for `log/errors.md`.
