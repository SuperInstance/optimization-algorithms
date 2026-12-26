# Changelog

## 0.1.1

- Particle swarm and Nelder-Mead reported `converged` far from a minimum. Both now check before saying so. Swarm defaults are now the constriction values (w 0.7298, c1 = c2 = 1.49618).
- Barrier method rejects an infeasible start. Penalty and barrier use BFGS inside (the fixed-step inner loop diverged) and report `converged` only at a KKT point.
- A NaN constraint counts as a violation. A NaN objective no longer panics Nelder-Mead.
- NSGA-II crowding distance went to the wrong solutions.
- Logarithmic cooling is now t0 / ln(k + e).
- `stochastic_gradient_descent` judges convergence on the full gradient, not sample 0.
- Empty or impossible input no longer panics or loops forever (L-BFGS with no memory, golden section, annealing with `iter_per_temp` 0, and others).
- Licence is now MIT.
