# Uncertainty Quantification in AI

A self-study graduate programme: from probability foundations to the state of the art in uncertainty quantification (UQ) and explainability for AI, with UAV remote sensing as the running application and two elective blocks: robotics, and PyTorch for uncertainty work.

> **Status: all entries are written** (four semesters, the robotics block and the PyTorch elective). Every lab runs on synthetic stand-in data; nothing has been run on real flights yet. The [README](README.md) lists the entries. References: the 95 arXiv identifiers and the repository paths of the second draft were checked and corrected; identifiers added later were opened by the reviewer who proposed them or are still unverified, and CI runs a link check.

---

## 1. Programme at a glance

The course grew from 30 to {{ALL_WEEKS}} weeks. It is now four semesters plus two elective blocks, each semester being 14 content weeks, one consolidation week and a two-week project.

| | Focus | Ends with |
|---|---|---|
| **Semester 1** | Probability, frequentist and Bayesian inference, the instrument and the retrieval, computation | Project 1: the instrument budget |
| **Semester 2** | Gaussian processes and spatial statistics, simulators and inverse problems, calibration and conformal prediction, validation | Project 2: the retrieval budget, three ways |
| **Semester 3** | Deep-learning UQ, generative models, scientific ML | Project 3: a learned retrieval under shift |
| **Semester 4** | Explainability, mechanistic interpretability, LLMs and foundation models, standards | Capstone |
| **Block 5 (elective)** | Robotics under uncertainty: estimate, map, plan, act | Robotics capstone |
| **Block 6 (elective)** | PyTorch and Lightning as tools (6.1–6.2, before Week 2.1), then the methods of Semesters 2–3 through the PyTorch libraries (6.3 after Week 3.6, 6.4 after Week 3.9) | A tested harness of your own |

**Three ways through it** (this repository follows the third)

| Path | What | Weeks |
|---|---|---|
| Fast path | Only the weeks marked ◆, plus consolidation and projects | {{FAST_WEEKS}} ({{FAST_CONTENT}} content weeks) |
| Full programme | Semesters 1–4 | {{REQ_WEEKS}} ({{REQ_CONTENT}} content weeks) |
| Full programme plus both electives | Semesters 1–4, Block 5 (robotics, 11 weeks) and Block 6 (PyTorch, 4 weeks) | {{ALL_WEEKS}} ({{CONTENT}} content weeks) |

With a one- to two-week break between semesters, the full programme takes about a year and a half, and about two years with the robotics block. A diagnostic at the start of each part lets you run a week you already know in sprint mode (5 h), which shortens this.

**Load.** 10 h per week of course work. Reading and video are on top and are not counted. Each week's `notes.md` is self-contained, so problems and labs never depend on the outside reading.

**Running case study.** One problem is carried through the whole programme: retrieving sun-induced fluorescence by Fraunhofer line discrimination from a UAV narrow-band stereo camera. A synthetic generator with known truth ships with the repository; your own calibration and flight data enter through the own-data parts of the labs.

**Learning outcomes.** At the end you can:

1. Derive from first principles the main UQ frameworks (GUM, frequentist, Bayesian, Gaussian-process, conformal) and state precisely what each guarantees and assumes.
2. Characterise an instrument, build its uncertainty budget with correlation structure, and propagate it analytically, by Monte Carlo and through a learned model.
3. Validate an uncertainty statement against imperfect references and under spatial dependence and distribution shift.
4. Implement and critically evaluate the main deep-learning UQ methods, and say where current epistemic estimates are incomplete.
5. Apply and evaluate explanation methods, quantify the uncertainty of an explanation, and explain the sources of a model's uncertainty.
6. Read the current literature on UQ for foundation models and LLMs and identify open research questions for Earth observation and robotics.

---

## 2. What is theory and what is practice

### 2.1 Activity types

| Code | Activity | Counts as |
|---|---|---|
| R | Retrieval: flashcards, re-derivations that are due, cumulative problems | Theory |
| T1 | Working through the week's notes | Theory |
| T2 | Derivation or proof by hand | Theory |
| T3 | Problem set | Theory |
| C | Explaining: a 300-word explanation or a short talk | Theory |
| P1 | Implementation from scratch | Practice |
| P2 | Use of a library | Practice |
| P3 | Application to your own data | Practice |
| P4 | Reproduction of a published result | Practice |
| P5 | Project | Practice |

Reading a paper and writing notes on it is outside the 10 h, like all other reading.

### 2.2 A default week

| Block | Hours | What happens |
|---|---|---|
| R | 1.0 | About 10 minutes a day on the card deck, plus any re-derivation that is due |
| T1 | 1.5 | Notes, with the "why is this step legal?" prompts answered in writing |
| T2 + T3 | 1.5–2.5 | The week's derivation closed-book, then the problem set |
| C | 0.5 | `explain.md`: the week's idea for a first-year PhD student |
| P | 4.5–6.5 | Lab: predictions committed first, then from scratch, then library, then own data |

### 2.3 Hours by semester

{{OVERVIEW}}

The split moves on purpose: derivation-heavy at the start (about 55 : 45 in the foundations), lab-heavy at the frontier (about 35 : 65), where reproducing and stress-testing published methods is the real skill. Every content week still keeps one derivation by hand. Project weeks are almost all practice; consolidation weeks are review and assessment and are counted separately.

In the semester tables, **T h** and **P h** are that week's theory and practice hours, **Practice types** uses the codes above, and **+ own data** marks a lab with a part on your own data.

---

## 3. How the course is taught

The first draft relied on good intentions: try closed-book, then read the solution. The teaching review found that this fails for a lone part-time learner in predictable ways, so the design now builds the following into the repository.

**Before the week**
- **Week 0.** Run the whole case-study pipeline end to end with libraries, take a 30-item concept inventory, and log your hours. Weeks 0–2 are a pilot: the hour estimates for every later week are rescaled from what these actually took.
- **Diagnostic per part.** Ten questions, 20 minutes. At 80% or more you take that part's known weeks in sprint mode: bare problems and the lab, no worked examples.

**During the week**
- **Problem zero.** Thirty minutes on the week's central problem before reading the notes. The point is to find out what you are missing, not to solve it.
- **Predict, then verify.** Numerical predictions are committed to `predictions.md` before the lab runs.
- **Fading worked examples.** The notes carry one full example; the first problem is a completion problem, the second gives goal and hint, the third is bare.
- **Cumulative problems.** About 40% of each problem set is unlabelled problems from earlier weeks, including "which interval, which guarantee?" questions, so choosing the method is practised and not only executing it.
- **Solution lock.** `make reveal WEEK=n` refuses to open the solutions until an attempt is committed. Rule of thumb: spend twice the suggested time before looking, then read only the missing step.
- **Graded before revealed.** An AI grader marks the committed attempt against a rubric before the solution is opened. A Socratic tutor prompt gives hints in three levels instead of answers.

**After the week**
- **Spaced retrieval.** Each week adds at most ten atomic cards and one integrative card to a single deck.
- **Re-derivation ladder.** Each key derivation comes back at one, four and twelve weeks, and at the gate. Each week's README lists what is due.
- **Error log.** Every miss is typed and turned into a card. Confidence per objective is logged and scored with the Brier score at each gate, so your own calibration is measured too.

**At the gates**
- **Consolidation week** in the middle of each semester: catch-up, drills drawn from the error log, a 60-minute written exam generated fresh from a specification, and a 20-minute oral with an AI examiner graded against a rubric. Below 80% means remediation before moving on.
- **One human review per semester.** A supervisor or colleague reads the project report. An AI grader can be lenient; this is the check on that.
- **Teach-back.** A 15-minute talk per part, and one talk per semester to a real audience.

**When life intervenes**
- **Minimum viable week.** Each README defines a 5 h version: the key derivation, the core of the lab, the cards.
- **Shift, never stack.** Miss one week and the consolidation week absorbs it. Miss more and the calendar moves. Weeks are never doubled up and gates are never skipped.
- **Breaks.** One to two weeks between semesters, and a longer pause during the flight-campaign season.

**Known limits.** The notes and solutions will be AI-written. They are guarded by numerical verification tests in CI, a textbook cross-reference for every derivation, and an `ERRATA.md`, but an expert human reading parts of them remains worth arranging.
