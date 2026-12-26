//! Solvers against closed-form or brute-force answers on small random problems.
use nalgebra::{DMatrix, DVector};
use optimization_algorithms::conjugate_gradient::*;
use optimization_algorithms::constraints::*;
use optimization_algorithms::multi_objective::*;
use optimization_algorithms::nelder_mead::*;
use optimization_algorithms::particle_swarm::*;
use optimization_algorithms::quasi_newton::*;
use rand::{rngs::StdRng, Rng, SeedableRng};

/// f = 1/2 x'Ax - b'x with A positive definite; returns (A, b, minimum).
fn quadratic(rng: &mut StdRng, n: usize) -> (DMatrix<f64>, DVector<f64>, DVector<f64>) {
    let g = DMatrix::from_fn(n, n, |_, _| rng.gen_range(-1.0..1.0));
    let a = g.transpose() * g + DMatrix::identity(n, n);
    let b = DVector::from_fn(n, |_, _| rng.gen_range(-3.0..3.0));
    let x = a.clone().lu().solve(&b).unwrap();
    (a, b, x)
}

#[test]
fn smooth_solvers_match_the_linear_solve() {
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..100 {
        let n = rng.gen_range(1..4);
        let (a, b, best) = quadratic(&mut rng, n);
        let f = |x: &DVector<f64>| 0.5 * x.dot(&(&a * x)) - b.dot(x);
        let g = |x: &DVector<f64>| &a * x - &b;
        let x0 = DVector::zeros(n);
        let tol = 1e-6;
        let results = [
            {
                let r = bfgs(&f, &g, &x0, &Default::default());
                (r.x, r.converged)
            },
            {
                let r = lbfgs(&f, &g, &x0, &Default::default());
                (r.x, r.converged)
            },
            {
                let config = ConjugateGradientConfig {
                    tolerance: 1e-6,
                    ..Default::default()
                };
                let r = conjugate_gradient(&f, &g, &x0, CGMethod::PolakRibiere, &config);
                (r.x, r.converged)
            },
            {
                let r = nelder_mead(&f, &x0, 1.0, &Default::default());
                (r.x, r.converged)
            },
        ];
        for (k, (x, converged)) in results.iter().enumerate() {
            let error = (x - &best).amax();
            assert!(!converged || error < 1e-3, "solver {k}: {error} > {tol}");
            assert!(error < 1e-3, "solver {k}: {error}");
        }
    }
}

/// min |x - p|^2 in the box [-1, 1]^n is p clipped to the box.
#[test]
fn constrained_solvers_match_clipping() {
    let mut rng = StdRng::seed_from_u64(2);
    for _ in 0..30 {
        let n = rng.gen_range(1..3);
        let p = DVector::from_fn(n, |_, _| rng.gen_range(-3.0..3.0));
        let best = p.map(|v: f64| v.clamp(-1.0, 1.0));
        let f = |x: &DVector<f64>| (x - &p).norm_squared();
        let g = |x: &DVector<f64>| (x - &p) * 2.0;
        let mut limits: Vec<ConstraintFn> = Vec::new();
        for i in 0..n {
            limits.push(Box::new(move |x: &DVector<f64>| x[i] - 1.0));
            limits.push(Box::new(move |x: &DVector<f64>| -x[i] - 1.0));
        }
        let config = PenaltyConfig::default();
        let x0 = DVector::zeros(n);
        for r in [
            barrier_method(&f, &g, &x0, &limits, &config),
            quadratic_penalty_method(&f, &g, &x0, &limits, &[], &config),
        ] {
            assert!(r.converged, "{p} {r:?}");
            assert!((&r.x - &best).amax() < 1e-4, "{p} {r:?}");
        }
    }
}

#[test]
fn infeasible_constraints_never_converge() {
    let limits: Vec<ConstraintFn> = vec![
        Box::new(|x: &DVector<f64>| x[0]),
        Box::new(|x: &DVector<f64>| 1.0 - x[0]),
    ];
    let f = |x: &DVector<f64>| x.norm_squared();
    let g = |x: &DVector<f64>| x * 2.0;
    let x0 = DVector::zeros(1);
    let r = quadratic_penalty_method(&f, &g, &x0, &limits, &[], &Default::default());
    assert!(!r.converged, "{r:?}");
}

#[test]
fn swarm_converges_on_a_bowl() {
    for _ in 0..10 {
        let f = |x: &DVector<f64>| x.map(|v| (v - 1.0) * (v - 1.0)).sum();
        let r = particle_swarm(&f, 3, &PSOConfig::default());
        assert!(r.converged && r.f_x < 1e-6, "{r:?}");
    }
}

#[test]
fn non_dominated_sort_matches_peeling() {
    let mut rng = StdRng::seed_from_u64(3);
    for _ in 0..200 {
        let n = rng.gen_range(1..10);
        let solutions: Vec<Solution> = (0..n)
            .map(|_| Solution {
                x: DVector::zeros(1),
                objectives: vec![rng.gen_range(0..4) as f64, rng.gen_range(0..4) as f64],
            })
            .collect();
        let mut left: Vec<usize> = (0..n).collect();
        for front in fast_non_dominated_sort(&solutions) {
            let mut want: Vec<usize> = left
                .iter()
                .copied()
                .filter(|&i| {
                    !left
                        .iter()
                        .any(|&j| dominates(&solutions[j], &solutions[i]))
                })
                .collect();
            let mut got = front.clone();
            got.sort_unstable();
            want.sort_unstable();
            assert_eq!(got, want);
            left.retain(|i| !front.contains(i));
        }
        assert!(left.is_empty());
    }
}
