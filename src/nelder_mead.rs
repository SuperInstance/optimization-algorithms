//! Nelder-Mead simplex method (derivative-free optimization).

use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// Configuration for Nelder-Mead optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NelderMeadConfig {
    /// Reflection coefficient (alpha).
    pub alpha: f64,
    /// Expansion coefficient (gamma).
    pub gamma: f64,
    /// Contraction coefficient (rho).
    pub rho: f64,
    /// Shrink coefficient (sigma).
    pub sigma: f64,
    /// Maximum iterations.
    pub max_iter: usize,
    /// Convergence tolerance on simplex size.
    pub tolerance: f64,
}

impl Default for NelderMeadConfig {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            gamma: 2.0,
            rho: 0.5,
            sigma: 0.5,
            max_iter: 10000,
            tolerance: 1e-10,
        }
    }
}

/// Result of Nelder-Mead optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NelderMeadResult {
    pub x: DVector<f64>,
    pub f_x: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Nelder-Mead simplex optimization.
///
/// A NaN value counts as positive infinity, so such points are rejected.
/// `converged` means the simplex has collapsed to a finite value and no small
/// step along any axis is lower; a collapse that fails that check restarts.
/// Invalid input gives `converged: false` and a NaN value.
pub fn nelder_mead<F>(
    f: &F,
    x0: &DVector<f64>,
    initial_step: f64,
    config: &NelderMeadConfig,
) -> NelderMeadResult
where
    F: Fn(&DVector<f64>) -> f64,
{
    let n = x0.len();
    let n_plus_1 = n + 1;
    if n == 0 || initial_step == 0.0 || !initial_step.is_finite() {
        return NelderMeadResult {
            x: x0.clone(),
            f_x: f64::NAN,
            iterations: 0,
            converged: false,
        };
    }
    let value = |x: &DVector<f64>| {
        let v = f(x);
        if v.is_nan() {
            f64::INFINITY
        } else {
            v
        }
    };

    // Initialize simplex
    let build = |start: &DVector<f64>, step: f64| {
        let mut simplex = vec![start.clone(); n_plus_1];
        for i in 0..n {
            simplex[i + 1][i] += step;
        }
        let values: Vec<f64> = simplex.iter().map(value).collect();
        (simplex, values)
    };
    let (mut simplex, mut f_values) = build(x0, initial_step);

    let mut iterations = 0;
    let mut converged = false;

    for i in 0..config.max_iter {
        iterations = i + 1;

        // Sort by function value
        let mut indices: Vec<usize> = (0..n_plus_1).collect();
        indices.sort_by(|&a, &b| f_values[a].total_cmp(&f_values[b]));
        let best_idx = indices[0];
        let worst_idx = indices[n];
        let second_worst_idx = indices[n - 1];

        // Check convergence: max distance from best
        let max_dist = indices
            .iter()
            .map(|&idx| (&simplex[idx] - &simplex[best_idx]).norm())
            .fold(0.0_f64, f64::max);

        if max_dist < config.tolerance {
            let best = simplex[best_idx].clone();
            let steps: Vec<f64> = best.iter().map(|v| 1e-6 * v.abs().max(1.0)).collect();
            if crate::no_better_neighbour(f, &best, &steps, None) {
                converged = true;
                break;
            }
            if !f_values[best_idx].is_finite() {
                break;
            }
            // Collapsed short of a minimum: start again around the best point.
            (simplex, f_values) = build(&best, steps[0].max(1e-3 * initial_step.abs()));
            continue;
        }

        // Centroid (excluding worst)
        let mut centroid = DVector::zeros(n);
        for &idx in &indices[..n] {
            centroid += &simplex[idx];
        }
        centroid = centroid.scale(1.0 / n as f64);

        // Reflection
        let xr = &centroid + (&centroid - &simplex[worst_idx]).scale(config.alpha);
        let fr = value(&xr);

        if fr < f_values[second_worst_idx] && fr >= f_values[best_idx] {
            simplex[worst_idx] = xr;
            f_values[worst_idx] = fr;
            continue;
        }

        // Expansion
        if fr < f_values[best_idx] {
            let xe = &centroid + (&xr - &centroid).scale(config.gamma);
            let fe = value(&xe);
            if fe < fr {
                simplex[worst_idx] = xe;
                f_values[worst_idx] = fe;
            } else {
                simplex[worst_idx] = xr;
                f_values[worst_idx] = fr;
            }
            continue;
        }

        // Contraction
        let xc = &centroid + (&simplex[worst_idx] - &centroid).scale(config.rho);
        let fc = value(&xc);
        if fc < f_values[worst_idx] {
            simplex[worst_idx] = xc;
            f_values[worst_idx] = fc;
            continue;
        }

        // Shrink
        for &idx in &indices[1..] {
            simplex[idx] =
                &simplex[best_idx] + (&simplex[idx] - &simplex[best_idx]).scale(config.sigma);
            f_values[idx] = value(&simplex[idx]);
        }
    }

    // Return best point
    let best_idx = (0..n_plus_1)
        .min_by(|&a, &b| f_values[a].total_cmp(&f_values[b]))
        .unwrap_or(0);

    NelderMeadResult {
        x: simplex[best_idx].clone(),
        f_x: f_values[best_idx],
        iterations,
        converged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_functions::{booth, rosenbrock, sphere};
    use approx::assert_relative_eq;

    #[test]
    fn test_nm_sphere() {
        let x0 = DVector::from_vec(vec![5.0, -3.0]);
        let result = nelder_mead(
            &sphere,
            &x0,
            1.0,
            &NelderMeadConfig {
                tolerance: 1e-10,
                ..Default::default()
            },
        );
        assert!(result.f_x < 1e-6);
        assert_relative_eq!(result.x[0], 0.0, epsilon = 1e-3);
        assert_relative_eq!(result.x[1], 0.0, epsilon = 1e-3);
    }

    #[test]
    fn test_nm_rosenbrock() {
        let x0 = DVector::from_vec(vec![-1.0, 1.0]);
        let result = nelder_mead(
            &rosenbrock,
            &x0,
            1.0,
            &NelderMeadConfig {
                max_iter: 50000,
                tolerance: 1e-10,
                ..Default::default()
            },
        );
        assert!(result.f_x < 0.01);
    }

    #[test]
    fn test_nm_booth() {
        let x0 = DVector::from_vec(vec![0.0, 0.0]);
        let result = nelder_mead(&booth, &x0, 1.0, &NelderMeadConfig::default());
        assert_relative_eq!(result.x[0], 1.0, epsilon = 1e-3);
        assert_relative_eq!(result.x[1], 3.0, epsilon = 1e-3);
    }

    #[test]
    fn test_nm_derivative_free() {
        // Nelder-Mead doesn't need gradients - verify it works with discontinuous-ish functions
        let f = |x: &DVector<f64>| sphere(x);
        let x0 = DVector::from_vec(vec![10.0, -10.0, 5.0]);
        let result = nelder_mead(&f, &x0, 2.0, &NelderMeadConfig::default());
        assert!(result.f_x < 1.0);
    }

    #[test]
    fn test_nm_converges_few_dimensions() {
        let x0 = DVector::from_vec(vec![1.5]);
        let result = nelder_mead(&sphere, &x0, 0.5, &NelderMeadConfig::default());
        assert!(result.converged || result.f_x < 1e-6);
    }
}
