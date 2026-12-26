//! Constraint handling: penalty methods and barrier methods.

use crate::gradient_descent::GradientDescentConfig;
use crate::quasi_newton::{bfgs, BFGSConfig};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Constraint types.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Constraint {
    /// Inequality: g(x) <= 0.
    Inequality { g: String },
    /// Equality: h(x) = 0 (approximated as |h(x)| <= epsilon).
    Equality { h: String },
}

/// A constraint function.
pub type ConstraintFn = Box<dyn Fn(&DVector<f64>) -> f64>;

/// Penalty method configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PenaltyConfig {
    /// Initial penalty parameter.
    pub mu_init: f64,
    /// Penalty growth factor.
    pub mu_factor: f64,
    /// Maximum penalty iterations.
    pub max_outer_iter: usize,
    /// Inner optimization config.
    pub inner_config: GradientDescentConfig,
    /// Tolerance for constraint satisfaction.
    pub constraint_tol: f64,
}

impl Default for PenaltyConfig {
    fn default() -> Self {
        Self {
            mu_init: 1.0,
            mu_factor: 10.0,
            max_outer_iter: 50,
            inner_config: GradientDescentConfig {
                learning_rate: 0.01,
                max_iter: 5000,
                tolerance: 1e-8,
                ..Default::default()
            },
            constraint_tol: 1e-6,
        }
    }
}

/// Result of constrained optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstrainedResult {
    pub x: DVector<f64>,
    pub f_x: f64,
    pub constraint_violation: f64,
    pub outer_iterations: usize,
    pub converged: bool,
}

/// Central-difference gradient of a constraint.
fn constraint_gradient(c: &ConstraintFn, x: &DVector<f64>) -> DVector<f64> {
    DVector::from_fn(x.len(), |i, _| {
        let h = 6e-6 * x[i].abs().max(1.0);
        let (mut xp, mut xm) = (x.clone(), x.clone());
        xp[i] += h;
        xm[i] -= h;
        (c(&xp) - c(&xm)) / (xp[i] - xm[i])
    })
}

/// Minimize the penalty or barrier function with BFGS. The fixed step of
/// plain gradient descent diverges once the weight grows.
fn inner_minimize<F, G>(f: &F, grad: &G, x: &DVector<f64>, config: &PenaltyConfig) -> DVector<f64>
where
    F: Fn(&DVector<f64>) -> f64,
    G: Fn(&DVector<f64>) -> DVector<f64>,
{
    let bfgs_config = BFGSConfig {
        max_iter: config.inner_config.max_iter,
        tolerance: config.inner_config.tolerance,
        ..Default::default()
    };
    bfgs(f, grad, x, &bfgs_config).x
}

/// Is the gradient of the Lagrangian small next to the gradient of `f`?
fn stationary(residual: &DVector<f64>, grad_f: &DVector<f64>) -> bool {
    residual.norm() <= 1e-4 * (1.0 + grad_f.norm())
}

fn valid(x0: &DVector<f64>, config: &PenaltyConfig) -> bool {
    !x0.is_empty()
        && x0.iter().all(|v| v.is_finite())
        && config.mu_init > 0.0
        && config.mu_factor > 1.0
        && config.constraint_tol > 0.0
}

/// Quadratic penalty method for constrained optimization.
///
/// `converged` means the constraints hold to `constraint_tol` and the KKT
/// stationarity condition holds. For a convex problem that is the minimum;
/// otherwise it is a stationary point. `inner_config.learning_rate` and the
/// momentum settings are not used.
pub fn quadratic_penalty_method<F, G>(
    f: &F,
    grad_f: &G,
    x0: &DVector<f64>,
    inequality_constraints: &[ConstraintFn],
    equality_constraints: &[ConstraintFn],
    config: &PenaltyConfig,
) -> ConstrainedResult
where
    F: Fn(&DVector<f64>) -> f64,
    G: Fn(&DVector<f64>) -> DVector<f64>,
{
    let mut x = x0.clone();
    let mut mu = config.mu_init;
    let mut converged = false;
    let mut outer_iterations = 0;

    while valid(x0, config) && outer_iterations < config.max_outer_iter && !converged {
        outer_iterations += 1;
        let penalized_f = |x: &DVector<f64>| -> f64 {
            let mut val = f(x);
            for c in inequality_constraints {
                let cv = c(x);
                if cv.is_nan() || cv > 0.0 {
                    val += 0.5 * mu * cv * cv;
                }
            }
            for c in equality_constraints {
                let cv = c(x);
                val += 0.5 * mu * cv * cv;
            }
            val
        };
        let penalized_grad = |x: &DVector<f64>| -> DVector<f64> {
            let mut g = grad_f(x);
            for c in inequality_constraints {
                let cv = c(x);
                if cv.is_nan() || cv > 0.0 {
                    g += constraint_gradient(c, x) * (mu * cv);
                }
            }
            for c in equality_constraints {
                g += constraint_gradient(c, x) * (mu * c(x));
            }
            g
        };

        x = inner_minimize(&penalized_f, &penalized_grad, &x, config);

        // At x the multipliers are mu * max(0, g) and mu * h, so the gradient
        // of the Lagrangian is the gradient of the penalized function.
        converged = compute_violation(&x, inequality_constraints, equality_constraints)
            < config.constraint_tol
            && stationary(&penalized_grad(&x), &grad_f(&x));
        mu *= config.mu_factor;
    }

    ConstrainedResult {
        f_x: f(&x),
        constraint_violation: compute_violation(&x, inequality_constraints, equality_constraints),
        x,
        outer_iterations,
        converged,
    }
}

/// Log-barrier method for inequality constraints.
///
/// Needs a strictly feasible `x0` (every `g(x0) < 0`); otherwise it returns at
/// once with `converged: false`. `converged` means the gap bound `m / t` is
/// below `constraint_tol` and the KKT stationarity condition holds.
pub fn barrier_method<F, G>(
    f: &F,
    grad_f: &G,
    x0: &DVector<f64>,
    inequality_constraints: &[ConstraintFn],
    config: &PenaltyConfig,
) -> ConstrainedResult
where
    F: Fn(&DVector<f64>) -> f64,
    G: Fn(&DVector<f64>) -> DVector<f64>,
{
    let mut x = x0.clone();
    let mut t: f64 = 1.0;
    let mut converged = false;
    let mut outer_iterations = 0;
    let start_ok = valid(x0, config) && inequality_constraints.iter().all(|c| c(x0) < 0.0);

    while start_ok && outer_iterations < config.max_outer_iter && !converged {
        outer_iterations += 1;
        let barrier_f = |x: &DVector<f64>| -> f64 {
            let mut val = f(x);
            for c in inequality_constraints {
                let cv = c(x);
                if cv.is_nan() || cv >= 0.0 {
                    return f64::INFINITY; // Outside feasible region
                }
                val -= (-cv).ln() / t;
            }
            val
        };
        let barrier_grad = |x: &DVector<f64>| -> DVector<f64> {
            let mut g = grad_f(x);
            for c in inequality_constraints {
                g += constraint_gradient(c, x) / (t * -c(x));
            }
            g
        };

        x = inner_minimize(&barrier_f, &barrier_grad, &x, config);

        let duality_gap = inequality_constraints.len() as f64 / t;
        converged =
            duality_gap < config.constraint_tol && stationary(&barrier_grad(&x), &grad_f(&x));
        t *= config.mu_factor;
    }

    ConstrainedResult {
        f_x: f(&x),
        constraint_violation: compute_violation(&x, inequality_constraints, &[]),
        x,
        outer_iterations,
        converged,
    }
}

/// Total violation. A NaN constraint value counts as an infinite violation.
fn compute_violation(x: &DVector<f64>, ineq: &[ConstraintFn], eq: &[ConstraintFn]) -> f64 {
    let broken = |v: f64| if v.is_nan() { f64::INFINITY } else { v };
    let above: f64 = ineq.iter().map(|c| broken(c(x)).max(0.0)).sum();
    let apart: f64 = eq.iter().map(|c| broken(c(x).abs())).sum();
    above + apart
}

#[cfg(test)]
mod tests {
    use super::*;

    use approx::assert_relative_eq;

    #[test]
    fn test_penalty_simple_inequality() {
        // Minimize x^2 subject to x >= 1 (i.e., 1 - x <= 0)
        // Optimal at x = 1
        let f = |x: &DVector<f64>| x[0] * x[0];
        let grad_f = |x: &DVector<f64>| DVector::from_vec(vec![2.0 * x[0]]);

        let constraint: ConstraintFn = Box::new(|x: &DVector<f64>| 1.0 - x[0]);

        let config = PenaltyConfig {
            mu_init: 1.0,
            mu_factor: 10.0,
            max_outer_iter: 20,
            inner_config: GradientDescentConfig {
                learning_rate: 0.01,
                max_iter: 10000,
                tolerance: 1e-10,
                ..Default::default()
            },
            constraint_tol: 1e-4,
        };

        let x0 = DVector::from_vec(vec![2.0]);
        let result = quadratic_penalty_method(&f, &grad_f, &x0, &[constraint], &[], &config);
        assert_relative_eq!(result.x[0], 1.0, epsilon = 0.1);
        assert!(result.constraint_violation < 0.1);
    }

    #[test]
    fn test_penalty_equality() {
        // Minimize x^2 + y^2 subject to x + y = 1
        // Optimal at x = y = 0.5
        let f = |x: &DVector<f64>| x[0] * x[0] + x[1] * x[1];
        let grad_f = |x: &DVector<f64>| DVector::from_vec(vec![2.0 * x[0], 2.0 * x[1]]);

        let eq_constraint: ConstraintFn = Box::new(|x: &DVector<f64>| x[0] + x[1] - 1.0);

        let config = PenaltyConfig {
            mu_init: 1.0,
            mu_factor: 10.0,
            max_outer_iter: 20,
            inner_config: GradientDescentConfig {
                learning_rate: 0.001,
                max_iter: 20000,
                tolerance: 1e-10,
                ..Default::default()
            },
            constraint_tol: 1e-2,
        };

        let x0 = DVector::from_vec(vec![0.5, 0.5]);
        let result = quadratic_penalty_method(&f, &grad_f, &x0, &[], &[eq_constraint], &config);
        // Check we're near the optimal line x+y=1
        let sum = result.x[0] + result.x[1];
        assert!((sum - 1.0).abs() < 0.5, "x+y should be near 1, got {}", sum);
        assert!(
            result.f_x < 1.0,
            "objective should be less than 1, got {}",
            result.f_x
        );
    }

    #[test]
    fn test_barrier_inequality() {
        // Minimize (x-3)^2 subject to x >= 1 (1 - x <= 0)
        // Optimal at x = 3 (constraint not active)
        let f = |x: &DVector<f64>| (x[0] - 3.0).powi(2);
        let grad_f = |x: &DVector<f64>| DVector::from_vec(vec![2.0 * (x[0] - 3.0)]);

        let constraint: ConstraintFn = Box::new(|x: &DVector<f64>| 1.0 - x[0]);

        let config = PenaltyConfig {
            mu_init: 1.0,
            mu_factor: 10.0,
            max_outer_iter: 20,
            inner_config: GradientDescentConfig {
                learning_rate: 0.01,
                max_iter: 10000,
                tolerance: 1e-10,
                ..Default::default()
            },
            constraint_tol: 1e-3,
        };

        let x0 = DVector::from_vec(vec![2.0]);
        let result = barrier_method(&f, &grad_f, &x0, &[constraint], &config);
        assert_relative_eq!(result.x[0], 3.0, epsilon = 0.2);
    }

    #[test]
    fn test_penalty_decreases_violation() {
        // As penalty grows, violation should decrease
        let f = |x: &DVector<f64>| -x[0]; // Minimize -x (maximize x)
        let grad_f = |_x: &DVector<f64>| DVector::from_vec(vec![-1.0]);

        let constraint: ConstraintFn = Box::new(|x: &DVector<f64>| x[0] - 1.0); // x <= 1

        let config = PenaltyConfig {
            mu_init: 1.0,
            mu_factor: 10.0,
            max_outer_iter: 30,
            inner_config: GradientDescentConfig {
                learning_rate: 0.001,
                max_iter: 20000,
                tolerance: 1e-10,
                ..Default::default()
            },
            constraint_tol: 1e-3,
        };

        let x0 = DVector::from_vec(vec![0.5]);
        let result = quadratic_penalty_method(&f, &grad_f, &x0, &[constraint], &[], &config);
        assert!(
            result.x[0] <= 1.1,
            "Should satisfy constraint approximately"
        );
    }
}
