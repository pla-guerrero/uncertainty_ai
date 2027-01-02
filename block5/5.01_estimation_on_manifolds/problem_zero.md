# Problem zero — Week 5.1

Thirty minutes, before you read the notes.

A UAV carries a camera that looks straight down from 30 m. Its satellite positioning is good to 2 cm. Its attitude is known to 0.3° in roll and pitch and to 0.5° in heading.

1. How well do you know where on the ground the central pixel looks? And a pixel at the edge of the image, 13 m from the centre? Which of the instruments would you improve?
2. Attitude errors are three angles and the position error is three lengths. Write down what "the covariance of the pose" could mean, and say what has to be agreed before two people can compare their matrices.
3. Someone knows the pose of the UAV with covariance $\Sigma_1$ and the pose of a target relative to the UAV with covariance $\Sigma_2$. Is the covariance of the target's pose in the world $\Sigma_1 + \Sigma_2$? Find a case in which that is badly wrong.
4. A filter fuses the sensors and states an uncertainty for the pose. You have no ground truth. What could you check, and what kind of error would pass your check?
5. A range to one known beacon tells you how far you are from it, not on which side. What is "your position" and what is its standard deviation?

Write your attempt at the top of `attempt.md`. Then read the notes.
