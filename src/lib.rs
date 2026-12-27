//! # optimization-algorithms
//!
//! General optimization algorithms for finding minima of objective functions.
//!
//! ## Modules
//! - **line_search**: Golden section, backtracking Armijo, Wolfe conditions
//! - **gradient_descent**: SGD, mini-batch, momentum, Nesterov
//! - **conjugate_gradient**: Fletcher-Reeves, Polak-Ribiere
//! - **quasi_newton**: BFGS, L-BFGS
//! - **nelder_mead**: Derivative-free simplex method
//! - **simulated_annealing**: Probabilistic global optimization
//! - **particle_swarm**: PSO metaheuristic
//! - **multi_objective**: Pareto fronts, NSGA-II basics
//! - **constraints**: Penalty and barrier methods
//! - **hyperparameter**: Agent configuration tuning
//!
//! # Example
//!
//! ```
//! //! Basic example for `optimization-algorithms`, from the README quick-start (verified as a doctest where the crate includes it).
//! #![allow(unused_variables, unused_mut)]
//!
//! use nalgebra::DVector;
//! use optimization_algorithms::quasi_newton::lbfgs;
//! use optimization_algorithms::test_functions::{rosenbrock, rosenbrock_grad};
//!
//! fn main() {
//!     let result = lbfgs(
//!         &rosenbrock,
//!         &rosenbrock_grad,
//!         &DVector::from_vec(vec![-1.0, 1.0]),
//!         &Default::default(),
//!     );
//!     println!("Minimum at {:?}, f = {}", result.x, result.f_x);
//! }
//! ```
//!

pub mod conjugate_gradient;
pub mod constraints;
pub mod gradient_descent;
pub mod hyperparameter;
pub mod line_search;
pub mod multi_objective;
pub mod nelder_mead;
pub mod particle_swarm;
pub mod quasi_newton;
pub mod simulated_annealing;

pub mod test_functions;

use nalgebra::DVector;

/// No point one step `h` away along any axis (inside `bounds`) is finite and
/// lower than `x`, and none is NaN. A cheap check against claiming
/// convergence where the function still goes down.
fn no_better_neighbour<F: Fn(&DVector<f64>) -> f64>(
    f: &F,
    x: &DVector<f64>,
    steps: &[f64],
    bounds: Option<(&[f64], &[f64])>,
) -> bool {
    let best = f(x);
    if !best.is_finite() {
        return false;
    }
    let slack = 1e-12 * (1.0 + best.abs());
    (0..x.len()).all(|i| {
        [-steps[i], steps[i]].iter().all(|&h| {
            let mut y = x.clone();
            y[i] += h;
            if let Some((lower, upper)) = bounds {
                y[i] = y[i].clamp(lower[i], upper[i]);
            }
            let value = f(&y);
            !value.is_nan() && value >= best - slack
        })
    })
}
