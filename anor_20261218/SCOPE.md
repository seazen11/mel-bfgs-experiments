# What the experiments test

The question is whether an accurate solution of a partially smoothed subproblem provides an accurate **recovered pair** for the original L-BFGS model. All statements below refer to one fixed symmetric positive definite metric H. The trial point is z = prox_{αh}(w) and its paired subgradient is u = (w − z)/α. The code checks the original residual at z before deciding to change α.

## Relation to prior results

- The gap decomposition follows from the proximal primal–dual gap in [Barré, Taylor and Bach, Section 2](https://arxiv.org/pdf/2006.06041) after changing the metric. [Bonettini et al., Section 5](https://arxiv.org/pdf/1506.00385) use dual information in a variable-metric proximal calculation. [Böhm and Wright, Section 3](https://arxiv.org/pdf/2003.07612) transfer stationarity to a nearby point in a smoothing scheme.
- The two supporting planes used for compatibility are an instance of [Taylor, Hendrickx and Glineur, Theorem 1](https://arxiv.org/pdf/1502.05666). [Ryu et al., Section 2.3](https://arxiv.org/pdf/1812.00146) develop two-point operator interpolation. These results supply the interpolation argument.
- [Song et al., Section 5, equations (5.2)–(5.8)](https://www.jmlr.org/papers/volume27/25-0632/25-0632.pdf) preserve the model via an equality-constrained split and a dual SSN solve. Partial smoothing changes the effective metric of the returned point to (H⁻¹ + αI)⁻¹.

The specific result under study combines a sharp spectral estimate for multiplier error, a joint bound for the multiplier and step, and a computable choice of a single replacement parameter. It predicts whether the limiting pair can meet the original relative residual criterion and gives a sufficient second-stage accuracy. The prediction concerns the induced pair. A different intermediate pair can still pass. We make no priority claim for the gap, interpolation, proximal recovery or compact Newton linear algebra.

## From the analysis to the scripts

| Statement | Check in this directory |
| --- | --- |
| Theorem 1, original gap | `Model.check` in `model.py` tests the H⁻¹ norm of g + H(z − x) + u against σ times the H norm of z − x. `audit.py` recomputes the gap by two-loop recursion and checks the true error against it. |
| Theorem 2, compatible multipliers and joint error | `spectral_check.py` evaluates the full spectral coefficient and constructs equality cases. `Model.smooth` uses the endpoint formula only in the tested small-parameter regime. `reference_check.py` compares the predicted error with a separate solve in the effective metric. |
| Theorem 3, switching | `Model.anchor` computes a lower bound on the unknown step length. `Model.smooth` implements the acceptance, exclusion and budget tests, caps the replacement at half the first parameter and restarts at z + βu. Reset and Wait each allow a single switch. |
| Outer behavior | `experiments.py` uses an original-objective line search. `audit.py` and `followup.py` check terminal results. A model gap and a full-problem gap measure different quantities. |

The switching proof assumes a proper closed convex penalty, an exact Euclidean proximal map, a positive definite metric with a spectral upper bound L, 0 < σ < 1, αL ≤ 1/2 and convergence of each continued stage in exact arithmetic. The outer rate adds strong convexity, a Lipschitz gradient and uniform metric bounds. The code has finite budgets and allows roundoff slack in the inner line search. The theorem gives no time or Newton iteration guarantee for those capped runs.

## Reading the evidence

At αL = 0.5 the 60 development probes reached a maximum relative smoothed residual below 4 × 10⁻¹². Their median original relative residual was 0.02693. The full archive includes the probes that failed at smaller smoothing levels.

Reset exhausted its budget on 3 of 120 development combinations. This motivated the Wait heuristic. The replay on those models is kept separate from testing on fresh seeds. Reset failed twice on the fresh batch. Wait passed all 120 combinations using 1,085 Newton directions versus 1,306 for Geom. Direct residual Newton used 417 and was faster on all 120 in the recorded timings. A simpler ratio rule matched the work counts in the post hoc comparisons. These comparisons provide no evidence of a separate speed benefit from the exclusion test.

The sample covers three types of proximal maps, moderate dimensions and a single small public dataset. Cases share metrics and seeds. The observations describe this implementation and environment. They do not establish general speed superiority, an independent reproduction on different hardware or priority over every possible result on operator sensitivity.
