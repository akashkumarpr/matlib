mod common;
use common::*;
use matlib::{Matrix, MatrixError, Vector};

fn v(d: &[f64]) -> Vector {
    Vector::from_vec(d.to_vec())
}

#[test]
fn mean_median_variance() {
    let x = v(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
    assert_close(x.mean().unwrap(), 5.0, 1e-12);
    assert_close(x.median().unwrap(), 4.5, 1e-12);
    assert_close(x.population_variance().unwrap(), 4.0, 1e-12);
    assert_close(x.population_std_dev().unwrap(), 2.0, 1e-12);
    assert_close(x.variance().unwrap(), 32.0 / 7.0, 1e-12);
}

#[test]
fn median_odd_length_and_unsorted() {
    assert_close(v(&[9.0, 1.0, 5.0]).median().unwrap(), 5.0, 1e-12);
}

#[test]
fn min_max_sum() {
    let x = v(&[3.0, -1.0, 7.0]);
    assert_eq!(x.min().unwrap(), -1.0);
    assert_eq!(x.max().unwrap(), 7.0);
    assert_close(x.sum().unwrap(), 9.0, 1e-12);
}

#[test]
fn covariance_and_correlation() {
    let x = v(&[1.0, 2.0, 3.0, 4.0]);
    let y = v(&[2.0, 4.0, 6.0, 8.0]);
    assert_close(x.correlation(&y).unwrap(), 1.0, 1e-12);
    let neg = v(&[8.0, 6.0, 4.0, 2.0]);
    assert_close(x.correlation(&neg).unwrap(), -1.0, 1e-12);
    assert_close(
        x.covariance(&y).unwrap(),
        2.0 * x.variance().unwrap(),
        1e-12,
    );
}

#[test]
fn degenerate_inputs_are_errors() {
    assert!(v(&[]).mean().is_err());
    assert!(v(&[1.0]).variance().is_err());
    assert!(v(&[1.0, 1.0]).correlation(&v(&[1.0, 2.0])).is_err());
    assert!(v(&[1.0, f64::NAN]).mean().is_err());
    assert!(v(&[1.0, 2.0]).covariance(&v(&[1.0])).is_err());
}

#[test]
fn covariance_matrix_matches_pairwise_covariance() {
    let a = Matrix::randn(50, 3, 77).unwrap();
    let cov = a.covariance_matrix().unwrap();
    assert_eq!(cov.shape(), (3, 3));
    for i in 0..3 {
        for j in 0..3 {
            let ci = Vector::from_vec(a.column(i).unwrap());
            let cj = Vector::from_vec(a.column(j).unwrap());
            assert_close(cov.get(i, j).unwrap(), ci.covariance(&cj).unwrap(), 1e-10);
        }
    }
}

#[test]
fn covariance_matrix_needs_two_observations() {
    assert_eq!(
        Matrix::zeros(1, 3)
            .unwrap()
            .covariance_matrix()
            .unwrap_err(),
        MatrixError::NumericalError
    );
}
