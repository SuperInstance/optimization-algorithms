//! Basic example for `optimization-algorithms`, from the README quick-start (verified as a doctest where the crate includes it).
#![allow(unused_variables, unused_mut)]

use nalgebra::DVector;
use optimization_algorithms::quasi_newton::lbfgs;
use optimization_algorithms::test_functions::{rosenbrock, rosenbrock_grad};

fn main() {
    let result = lbfgs(
        &rosenbrock,
        &rosenbrock_grad,
        &DVector::from_vec(vec![-1.0, 1.0]),
        &Default::default(),
    );
    println!("Minimum at {:?}, f = {}", result.x, result.f_x);
}
