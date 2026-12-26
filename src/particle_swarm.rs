//! Particle swarm optimization (PSO).

use nalgebra::DVector;
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Configuration for particle swarm optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PSOConfig {
    /// Number of particles.
    pub num_particles: usize,
    /// Maximum iterations.
    pub max_iter: usize,
    /// Cognitive coefficient (personal best pull).
    pub c1: f64,
    /// Social coefficient (global best pull).
    pub c2: f64,
    /// Inertia weight (velocity damping).
    pub w: f64,
    /// Convergence tolerance on best value improvement.
    pub tolerance: f64,
    /// Lower bounds.
    pub lower_bounds: Vec<f64>,
    /// Upper bounds.
    pub upper_bounds: Vec<f64>,
    /// Maximum velocity as fraction of search range.
    pub v_max_fraction: f64,
}

impl Default for PSOConfig {
    fn default() -> Self {
        Self {
            num_particles: 30,
            max_iter: 1000,
            // Clerc and Kennedy's constriction values.
            c1: 1.49618,
            c2: 1.49618,
            w: 0.7298,
            tolerance: 1e-10,
            lower_bounds: vec![-10.0],
            upper_bounds: vec![10.0],
            v_max_fraction: 0.5,
        }
    }
}

/// Result of PSO optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PSOResult {
    pub x: DVector<f64>,
    pub f_x: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Particle in the swarm.
struct Particle {
    position: DVector<f64>,
    velocity: DVector<f64>,
    best_position: DVector<f64>,
    best_value: f64,
}

/// Run particle swarm optimization inside the box bounds.
///
/// `converged` means the swarm has collapsed to one point and no small step
/// along any axis from it is lower. That is evidence of a local minimum, not
/// proof, and never proof of the global one. Invalid input gives `converged:
/// false`, a NaN value and an `x` of zeros.
pub fn particle_swarm<F>(f: &F, dim: usize, config: &PSOConfig) -> PSOResult
where
    F: Fn(&DVector<f64>) -> f64,
{
    let mut rng = rand::thread_rng();
    let n = config.num_particles;
    let spread = |b: &[f64]| {
        if b.len() == 1 {
            vec![b[0]; dim]
        } else {
            b.to_vec()
        }
    };
    let lb = spread(&config.lower_bounds);
    let ub = spread(&config.upper_bounds);
    let valid = dim > 0
        && n > 0
        && lb.len() == dim
        && ub.len() == dim
        && lb
            .iter()
            .zip(&ub)
            .all(|(l, u)| l <= u && (u - l).is_finite())
        && config.v_max_fraction > 0.0
        && config.v_max_fraction.is_finite();
    if !valid {
        return PSOResult {
            x: DVector::zeros(dim),
            f_x: f64::NAN,
            iterations: 0,
            converged: false,
        };
    }
    let range: Vec<f64> = lb.iter().zip(&ub).map(|(l, u)| u - l).collect();
    let v_max: Vec<f64> = range.iter().map(|r| r * config.v_max_fraction).collect();
    let value = |x: &DVector<f64>| {
        let v = f(x);
        if v.is_nan() {
            f64::INFINITY
        } else {
            v
        }
    };
    let steps: Vec<f64> = range.iter().map(|r| 1e-5 * r).collect();

    let mut particles: Vec<Particle> = Vec::with_capacity(n);
    let mut global_best_pos = DVector::zeros(dim);
    let mut global_best_val = f64::INFINITY;

    for k in 0..n {
        let pos = DVector::from_fn(dim, |i, _| lb[i] + rng.gen::<f64>() * range[i]);
        let val = value(&pos);
        let velocity = DVector::from_fn(dim, |i, _| (2.0 * rng.gen::<f64>() - 1.0) * v_max[i]);
        if k == 0 || val < global_best_val {
            global_best_val = val;
            global_best_pos = pos.clone();
        }
        particles.push(Particle {
            position: pos.clone(),
            velocity,
            best_position: pos,
            best_value: val,
        });
    }

    let mut iterations = 0;
    let mut converged = false;

    while iterations < config.max_iter && !converged {
        iterations += 1;
        for particle in &mut particles {
            let r1: f64 = rng.gen::<f64>();
            let r2: f64 = rng.gen::<f64>();

            let cognitive = particle.best_position.clone() - &particle.position;
            let social = &global_best_pos - &particle.position;

            particle.velocity = particle.velocity.scale(config.w)
                + cognitive.scale(config.c1 * r1)
                + social.scale(config.c2 * r2);

            for (v, max) in particle.velocity.iter_mut().zip(&v_max) {
                *v = v.clamp(-max, *max);
            }
            particle.position += &particle.velocity;
            for j in 0..dim {
                particle.position[j] = particle.position[j].clamp(lb[j], ub[j]);
            }

            let val = value(&particle.position);
            if val < particle.best_value {
                particle.best_value = val;
                particle.best_position = particle.position.clone();
            }
            if val < global_best_val {
                global_best_val = val;
                global_best_pos = particle.position.clone();
            }
        }

        let collapsed = particles.iter().all(|p| {
            (0..dim).all(|j| (p.position[j] - global_best_pos[j]).abs() <= steps[j])
                && p.best_value - global_best_val <= config.tolerance
        });
        converged =
            collapsed && crate::no_better_neighbour(f, &global_best_pos, &steps, Some((&lb, &ub)));
    }

    PSOResult {
        x: global_best_pos,
        f_x: global_best_val,
        iterations,
        converged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_functions::{rastrigin, rosenbrock, sphere};

    #[test]
    fn test_pso_sphere() {
        let config = PSOConfig {
            num_particles: 50,
            max_iter: 1000,
            lower_bounds: vec![-10.0],
            upper_bounds: vec![10.0],
            ..Default::default()
        };
        let result = particle_swarm(&sphere, 2, &config);
        assert!(
            result.f_x < 0.1,
            "PSO should find sphere minimum, got {}",
            result.f_x
        );
    }

    #[test]
    fn test_pso_rosenbrock() {
        let config = PSOConfig {
            num_particles: 50,
            max_iter: 2000,
            lower_bounds: vec![-5.0],
            upper_bounds: vec![5.0],
            ..Default::default()
        };
        let result = particle_swarm(&rosenbrock, 2, &config);
        assert!(
            result.f_x < 1.0,
            "PSO should find good Rosenbrock solution, got {}",
            result.f_x
        );
    }

    #[test]
    fn test_pso_rastrigin() {
        let config = PSOConfig {
            num_particles: 50,
            max_iter: 1000,
            lower_bounds: vec![-5.12],
            upper_bounds: vec![5.12],
            ..Default::default()
        };
        let result = particle_swarm(&rastrigin, 2, &config);
        // Rastrigin has many local minima; just check we get something reasonable
        assert!(
            result.f_x < 10.0,
            "PSO should find decent Rastrigin solution, got {}",
            result.f_x
        );
    }

    #[test]
    fn test_pso_high_dimensional() {
        let config = PSOConfig {
            num_particles: 60,
            max_iter: 2000,
            lower_bounds: vec![-10.0],
            upper_bounds: vec![10.0],
            ..Default::default()
        };
        let result = particle_swarm(&sphere, 10, &config);
        assert!(result.f_x < 5.0);
    }

    #[test]
    fn test_pso_respects_bounds() {
        let config = PSOConfig {
            num_particles: 20,
            max_iter: 200,
            lower_bounds: vec![-1.0, -1.0],
            upper_bounds: vec![1.0, 1.0],
            ..Default::default()
        };
        let result = particle_swarm(&sphere, 2, &config);
        for i in 0..2 {
            assert!(result.x[i] >= -1.0 && result.x[i] <= 1.0);
        }
    }
}
