//! Dependency-free micro-benchmarks. Always run in release mode:
//!
//! `cargo run --release --example bench`

use matlib::{Matrix, MatrixError, Vector};
use std::hint::black_box;
use std::time::Instant;

fn time<T>(label: &str, repeats: u32, mut f: impl FnMut() -> T) {
    black_box(f()); // warm-up
    let start = Instant::now();
    for _ in 0..repeats {
        black_box(f());
    }
    let per_iter = start.elapsed() / repeats;
    println!("{label:<28} {per_iter:>12.2?}");
}

fn main() -> Result<(), MatrixError> {
    for &n in &[64usize, 128, 256] {
        let a = Matrix::randn(n, n, 1)?;
        let b = Matrix::randn(n, n, 2)?;
        let v = Vector::from_vec(Matrix::randn(n, 1, 3)?.as_slice().to_vec());
        let sym = a.try_add(&a.transpose())?;

        println!("--- n = {n} ---");
        time("matmul", 5, || a.matmul(&b).unwrap());
        time("lu solve", 5, || a.solve(&v).unwrap());
        time("inverse", 3, || a.inverse().unwrap());
        time("qr", 3, || a.qr().unwrap());
        if n <= 128 {
            time("svd", 2, || a.svd().unwrap());
            time("symmetric_eigen", 2, || {
                sym.symmetric_eigen(1e-10, 100_000).unwrap()
            });
        }
    }
    Ok(())
}
