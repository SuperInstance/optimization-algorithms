use nalgebra::DVector;
use optimization_algorithms::constraints::*;
use optimization_algorithms::nelder_mead::*;
use optimization_algorithms::particle_swarm::*;
use optimization_algorithms::quasi_newton::*;
use optimization_algorithms::test_functions::*;

fn v(x: &[f64]) -> DVector<f64> {
    DVector::from_column_slice(x)
}

#[test]
fn swarm_does_not_claim_a_bad_point() {
    for _ in 0..5 {
        let r = particle_swarm(&sphere, 10, &PSOConfig::default());
        assert!(!r.converged || r.f_x < 1e-4, "{r:?}");
    }
}

fn at_least_one() -> Vec<ConstraintFn> {
    vec![Box::new(|x: &DVector<f64>| 1.0 - x[0])]
}

#[test]
fn barrier_rejects_an_infeasible_start() {
    let cfg = PenaltyConfig::default();
    let r = barrier_method(&sphere, &sphere_grad, &v(&[0.0]), &at_least_one(), &cfg);
    assert!(!r.converged, "{r:?}");
}

#[test]
fn penalty_finds_the_constrained_minimum() {
    let cfg = PenaltyConfig::default();
    let r = quadratic_penalty_method(
        &sphere,
        &sphere_grad,
        &v(&[0.0]),
        &at_least_one(),
        &[],
        &cfg,
    );
    assert!(r.converged && (r.x[0] - 1.0).abs() < 1e-4, "{r:?}");
}

#[test]
fn nan_constraint_is_not_feasible() {
    let bad: Vec<ConstraintFn> = vec![Box::new(|_: &DVector<f64>| f64::NAN)];
    let cfg = PenaltyConfig::default();
    let r = quadratic_penalty_method(&sphere, &sphere_grad, &v(&[0.0]), &bad, &[], &cfg);
    assert!(!r.converged, "{r:?}");
}

#[test]
fn nan_objective_does_not_panic() {
    let r = nelder_mead(
        &|x: &DVector<f64>| x[0].ln(),
        &v(&[0.5]),
        -1.0,
        &Default::default(),
    );
    assert!(!r.converged, "{r:?}");
}

#[test]
fn lbfgs_without_memory_does_not_panic() {
    let cfg = LBFGSConfig {
        memory_size: 0,
        ..Default::default()
    };
    let r = lbfgs(&sphere, &sphere_grad, &v(&[3.0]), &cfg);
    assert!(r.converged);
}
