# optimization-algorithms

Every optimization algorithm you learned in grad school, in Rust.

## What's inside

| Algorithm | Module |
|-----------|--------|
| Gradient descent (full, stochastic, mini-batch, momentum, Nesterov) | `gradient_descent` |
| Conjugate gradient (Fletcher–Reeves, Polak–Ribière) | `conjugate_gradient` |
| Quasi-Newton (BFGS, L-BFGS) | `quasi_newton` |
| Nelder-Mead simplex | `nelder_mead` |
| Simulated annealing | `simulated_annealing` |
| Particle swarm optimization | `particle_swarm` |
| Line search (golden section, backtracking, Wolfe) | `line_search` |
| Multi-objective (Pareto front, NSGA-II) | `multi_objective` |
| Constraint handling (penalty, barrier) | `constraints` |
| Hyperparameter tuning | `hyperparameter` |
| Test functions (Rosenbrock, Rastrigin, Ackley, …) | `test_functions` |

## Quick start

```toml
[dependencies]
optimization-algorithms = "0.1.1"
```

```rust
use nalgebra::DVector;
use optimization_algorithms::test_functions::{rosenbrock, rosenbrock_grad};
use optimization_algorithms::quasi_newton::lbfgs;

let result = lbfgs(
    &rosenbrock,
    &rosenbrock_grad,
    &DVector::from_vec(vec![-1.0, 1.0]),
    &Default::default(),
);
println!("Minimum at {:?}, f = {}", result.x, result.f_x);
```

## What `converged` means

- Gradient, conjugate gradient and BFGS methods: the gradient is small. That does not say minimum or maximum for a non-convex function.
- Penalty and barrier: the constraints hold and the KKT stationarity condition holds, to a tolerance. A local claim unless the problem is convex.
- Nelder-Mead and particle swarm: the points have collapsed together and no small step along any axis is lower. This is evidence, not proof, and says nothing about other minima.
- Simulated annealing makes no convergence claim.
- `strong_wolfe` and `wolfe_conditions` give no success flag. Check the conditions yourself if you depend on them.

## Version history

| Version | Released | Changes |
|---|---|---|
| 0.1.1 | see crates.io | No more false `converged`. Barrier, penalty and crowding distance fixed. MIT licence. |
| 0.1.0 | see crates.io | First release. |

## Limitations

This is a 0.x research-grade crate: the API may change between minor versions, and it has not been independently audited. Where results are numerical, they are computed in floating point with tolerances, so validate against your own references before relying on them in production.

## Links

- API docs: https://docs.rs/optimization-algorithms
- crates.io: https://crates.io/crates/optimization-algorithms

## License

MIT
