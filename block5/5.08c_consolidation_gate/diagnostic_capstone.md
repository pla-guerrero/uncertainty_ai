# Diagnostic for the robotics capstone — uncertainty-aware adaptive mapping

20 minutes, closed-book, ten items, one point each. Answers in `solutions/diagnostic_capstone_answers.md`. Eight or more: start the capstone. Five or fewer: read the prerequisite pointers in the answers first. All values are invented.

1. A plot has prior variance 1. It is read once from 20 m with noise of standard deviation 0.8. Give the posterior variance. Do you need the reading?
2. Two plots have prior variance 1 and correlation 0.6. Plot 1 is read with noise variance 0.5. Give the posterior variance of plot 2.
3. An image from 10 m reads one plot with noise variance 0.25, an image from 20 m reads four plots with 1.25 each. The plots are independent with prior variance 1. Which image has the larger total precision, and which removes more variance?
4. The map states $m = 1.3$ and a variance of 0.04 for a plot; the threshold is 1.0. How probable is the wrong label? Another plot has its mean at the threshold: what is its expected error after looks that halve the variance?
5. Kernel and noise are known. Can replanning in flight improve (i) the mean posterior variance, (ii) the number of wrong labels? What changes for (i) if the length-scale has to be learned?
6. A greedy planner picks three looks of equal cost. Which share of the information of the best five is guaranteed? Does this hold for waypoints on a path with a time budget?
7. Readings have independent noise of 0.5 and an error of 0.15 that is shared by the flight. What is the standard uncertainty of a plot after 25 readings, and its limit?
8. Two planners fly the same 40 simulated fields. The paired difference of the error has a mean of $-0.8$ points and a standard deviation of 2.4. Give the standard error and the ratio. How many fields would detect 0.5 points with 80 % power at the 5 % level (factor 7.85)?
9. Nominal 90 % intervals cover 84 % of the plots, over 40 simulated fields of 100 plots; the coverage of single fields scatters with a standard deviation of 0.10. Is this undercoverage? Which standard error would a user of a binomial interval over all plots have stated?
10. You want intervals that cover *all* plots of a new field at once with probability 90 %, from simulated fields of the same kind. Which score does a field receive, how many fields are the minimum, and which order statistic do you take with 40?
