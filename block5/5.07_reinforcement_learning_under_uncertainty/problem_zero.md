# Problem zero — Week 5.7

Thirty minutes, before you read the notes.

1. Your controller from the master's thesis reports a value of 7 for a state. Name two different reasons why the next episode from that state may return 4. Which of the two disappears if you train ten times longer in the same simulator, and which if you drive a thousand more episodes on the real vehicle?
2. Two people guess the distribution of the return in every state. Both guesses are then improved by one Bellman backup with the true rewards and transitions of a fixed policy. Are the improved guesses closer together than the original ones? In what sense of "closer", and what changes if the backup uses the best action instead of a fixed policy?
3. A model of the vehicle was fitted to data. You search for the policy with the highest value in the model. Is that value an unbiased estimate of what the policy will achieve? In which direction is it off, and why?
4. You have a log of driving data and no vehicle. Would you rather have data from a good driver, from a bad driver, or from random inputs? Does your answer depend on what you do with the log?
5. An agent is curious: it goes where its prediction of the next observation is least certain. There is a screen showing random noise in the room. What happens, and what should the agent have measured instead?

Write your attempt at the top of `attempt.md`. Then read the notes.
