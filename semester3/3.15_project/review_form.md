# Review form — a learned retrieval under shift

**For the reviewer.** Thank you for reading this report. It asks whether a small neural network should replace the standard retrieval of fluorescence from a two-camera system, and what can be claimed for it in a flight it has not seen. You do not need to check the arithmetic; the code is tested. What cannot be tested by code is whether the comparison is fair and whether a reader knows when not to use the result. Please allow 45 to 60 minutes, read it once as you would a paper, and fill in this page. Blunt answers help most.

Report title: ........................................ Author: ........................ Date received: ............

Reviewer: ........................................ Role (supervisor, colleague, other): ........................

## A. After one reading (answer without looking back)

1. Is the learned retrieval worth using? Under which conditions, and compared with what? ............................................
2. What does each component measure?
   Network spread: ............................................
   Learned noise: ............................................
   Propagated budget: ............................................
3. Name one change between flights that the program notices and one that it does not. ............................................
4. Which errors would remain undetected with any number of injected labels? ............................................

*If you cannot answer one of these, the report has failed at that point; please say which.*

## B. Judgement

Tick one box per line: **yes** / **partly** / **no**.

| | | yes | partly | no |
|---|---|---|---|---|
| 1 | The decision rule is sensible, and I believe that it was fixed before the results | ☐ | ☐ | ☐ |
| 2 | The baseline was given a fair chance | ☐ | ☐ | ☐ |
| 3 | For every error and coverage I know on which flights and against which label it was computed | ☐ | ☐ | ☐ |
| 4 | Training, calibration, test and the choice of settings use different flights, and the report shows it | ☐ | ☐ | ☐ |
| 5 | I understand why some rows of the budget are added to the learned noise and others are not | ☐ | ☐ | ☐ |
| 6 | For each shift the report says what to do, not only what happens | ☐ | ☐ | ☐ |
| 7 | The list of errors that the labels do not contain is complete as far as I know | ☐ | ☐ | ☐ |
| 8 | It is always clear whether a number comes from a simulation, from synthetic frames or from measurements | ☐ | ☐ | ☐ |
| 9 | The recommendation follows from the results, including those that speak against the network | ☐ | ☐ | ☐ |
| 10 | I would accept this section in a thesis or a paper with minor changes | ☐ | ☐ | ☐ |

## C. In your words

The claim I trust least, and why: ............................................................................................

A change between flights that happens in practice and is not in the report: ............................................

The sentence or figure I had to read twice: ....................................................................................

One thing to cut, one thing to add: ..............................................................................................

Date: ................ Signature: ................

---

**For the author.** Commit the returned form as `review_<name>.md`. Below it, answer every "partly" and "no" of part B and every entry of part C in one or two sentences each: what you changed, or why you did not. Compare part A, question 2, with your component table: each difference is a sentence to rewrite. Half a page in total.
