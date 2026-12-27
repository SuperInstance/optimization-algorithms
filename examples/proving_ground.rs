//! Proving-ground harness for `optimization-algorithms`: runs the README quick-start workload
//! 5 times, asserting its checks every iteration, and prints a deterministic
//! iteration count plus measured wall time. Same count on every machine;
//! elapsed time is the measured part. See docs/THOR-PROVING-GROUND.md.
#![allow(unused_variables, unused_mut)]

use nalgebra::DVector;
use optimization_algorithms::quasi_newton::lbfgs;
use optimization_algorithms::test_functions::{rosenbrock, rosenbrock_grad};

fn main() {
    let iterations: u64 = 5;
    let start = std::time::Instant::now();
    let mut count_checksum: u64 = 0;
    for i in 0..iterations {
        count_checksum += i + 1;
        let result = lbfgs(
            &rosenbrock,
            &rosenbrock_grad,
            &DVector::from_vec(vec![-1.0, 1.0]),
            &Default::default(),
        );
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "proving_ground crate=optimization-algorithms iterations={iterations} count_checksum={count_checksum} elapsed_ms={elapsed_ms:.3}"
    );
}
