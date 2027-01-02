# Problem zero — Week 3.5

Thirty minutes, before you read the notes.

Five networks are trained on the same 150 pixels from different random initial weights. Their mean is the retrieval and their spread is reported as its uncertainty.

1. At one pixel the members give 1.42, 1.60 and 1.48 (take three of them), and the truth is 1.60. Compare the squared error of the mean with the average squared error of the members. Is the relation you find specific to these numbers?
2. All five networks saw the same 150 pixels with the same noise. Which parts of the error of the mean would remain if you trained a thousand networks instead of five? Does the spread contain those parts?
3. Two colleagues each issue rain probabilities that are perfectly calibrated, from different instruments. You average the two numbers. Is the average calibrated? Try an extreme case.
4. After training has converged you keep running SGD at a constant step and record the weights after every epoch. Someone calls the cloud of weights "samples from the posterior". In which directions does the cloud spread, and in which does a posterior?
5. You have the computing time to train one network for 300 epochs. What would you do with it: one network, five networks for 60 epochs each, or something else? What would you need to know to decide?

Write your attempt at the top of `attempt.md`. Then read the notes.
