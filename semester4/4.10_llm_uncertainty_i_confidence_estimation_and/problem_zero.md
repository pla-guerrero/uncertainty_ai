# Problem zero — Week 4.10

Thirty minutes, before you read the notes.

You ask a language model "Which oxygen band is used for the retrieval?" ten times at temperature 1. You get: "O2-A" four times, "the O2-A band" twice, "the A band at 760 nm" once, "O2-B" twice, "a water vapour band" once.

1. Compute the entropy of the ten strings. Then compute the entropy that you think measures the model's uncertainty about the band. Which is larger, and can it ever be the other way round?
2. You repeat the experiment with a hundred samples. Do you expect the second entropy to go up, go down or stay the same on average? What is the largest value it can take with ten samples?
3. All ten samples say "O2-B". The entropy is zero. What do you know about the probability that the answer is right?
4. A colleague finds that the *number of words* in the answer predicts hallucinations almost as well as your entropy. Correctness was scored by word overlap with a two-word reference answer. What do you suspect?
5. The model adds "I am 95 % sure". Where could this number come from? Name an experiment that would tell you whether to believe it.

Write your attempt at the top of `attempt.md`. Then read the notes.
