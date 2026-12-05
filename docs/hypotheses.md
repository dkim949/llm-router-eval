# Hypotheses

Reward is `quality - λ cost` with λ = 1 unless a result says otherwise. The logging propensity π_b is treated as known. The target router π_e is a function of the query only.

## H1. Known propensities identify the target router's value

On a fixed table of potential outcomes, IPS and doubly robust estimation are unbiased for

`V(π_e) = mean_i Σ_a π_e(a | x_i) r_i(a)`

when π_b(a | x) > 0 for every action π_e can take. SNIPS is consistent and biased at finite n. The direct method is unbiased only when the outcome model matches E[r | x, a]. Switch-DR drops the importance-weight correction past a threshold, which cuts variance and adds bias.

Week 1 checks H1 on a synthetic table by redrawing the log and comparing each estimator to the full table. A two-action case with a deliberately wrong outcome model checks that DR stays on the truth when the direct method does not. On the reported synthetic table, IPS and DR with a constant outcome model sit on the full-table value, and that direct method is biased by the gap between the logging policy and the target. RouterBench is the same check on published potential outcomes. It is not run in this revision because the dataset is not redistributed.

H1 is false if the mean of IPS or of DR-with-correct-propensities stays away from the full-table value after the Monte Carlo error is small, or if a correct propensity and a wrong outcome model still leave a large DR bias.

## H2. The same estimators recover a target router on RouterBench

Hide one logged model per query under a behavior policy with full support. The full RouterBench table is the truth. IPS and DR should be nearly unbiased. DR should have lower error than IPS when a simple outcome model is even roughly right. Switch-DR should win on RMSE only when some importance weights are large.

H2 is false if, under logged propensities and overlap, DR's error on a held-out RouterBench slice is no smaller than the direct method's error when the outcome model is misspecified, or if the bias stays large as the log grows.

## H3. A query-level effect of "large versus small" is enough to route

The conditional average treatment effect of choosing the large model instead of the small one, given query features, is predictable. A rule that chooses large only when the predicted quality gain exceeds λ times the extra cost should beat the logging policy on the scalar reward.

Week 1 checks the fitting step on a linear effect: a T-learner recovers the slope. It does not yet run the router against the logging policy on RouterBench. X-learner and DR-learner are not implemented.

H3 is false if, on held-out queries with known potential outcomes, the cost-threshold router does not beat the logging policy on `quality - λ cost`, or if the T-learner ranking of queries is no better than chance against the true quality gap.
