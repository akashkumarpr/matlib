mod common;
use common::*;
use matlib::{Matrix, Vector};

#[test]
fn least_squares_simple() {
    let a = m(3, 2, &[1.0, 1.0, 2.0, 1.0, 3.0, 1.0]);
    let x = a
        .least_squares(&Vector::from_vec(vec![3.0, 5.0, 7.0]))
        .unwrap();
    assert_close(x.get(0).unwrap(), 2.0, 1e-10);
    assert_close(x.get(1).unwrap(), 1.0, 1e-10);
}

#[test]
fn least_squares_overdetermined() {
    let a = m(4, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0]);
    let x = a
        .least_squares(&Vector::from_vec(vec![1.0, 2.0, 3.0, 4.0]))
        .unwrap();
    // Verify against the normal equations: (A^T A) x = A^T b.
    let b = Vector::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
    let ata = a.transpose().matmul(&a).unwrap();
    let atb = a
        .transpose()
        .matmul(&b.to_column_matrix().unwrap())
        .unwrap();
    let expected = ata
        .solve(&Vector::from_vec(atb.as_slice().to_vec()))
        .unwrap();
    assert_close(x.get(0).unwrap(), expected.get(0).unwrap(), 1e-10);
    assert_close(x.get(1).unwrap(), expected.get(1).unwrap(), 1e-10);
}

#[test]
fn least_squares_dimension_mismatch() {
    let a = Matrix::identity(2).unwrap();
    assert!(
        a.least_squares(&Vector::from_vec(vec![1.0, 2.0, 3.0]))
            .is_err()
    );
}

#[test]
fn least_squares_underdetermined() {
    let a = m(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert!(a.least_squares(&Vector::from_vec(vec![1.0, 2.0])).is_err());
}

#[test]
fn least_squares_exact_solution() {
    let a = m(3, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let x = a
        .least_squares(&Vector::from_vec(vec![4.0, 5.0, 9.0]))
        .unwrap();
    assert_close(x.get(0).unwrap(), 4.0, 1e-10);
    assert_close(x.get(1).unwrap(), 5.0, 1e-10);
}

#[test]
fn least_squares_detects_rank_deficiency() {
    // Second column is exactly twice the first.
    let a = m(3, 2, &[1.0, 2.0, 2.0, 4.0, 3.0, 6.0]);
    let result = a.least_squares(&Vector::from_vec(vec![1.0, 2.0, 3.0]));
    assert_eq!(result, Err(matlib::MatrixError::SingularMatrix));
}

#[test]
fn least_squares_residual_is_orthogonal_to_columns() {
    let a = Matrix::randn(20, 4, 3).unwrap();
    let b = Vector::from_vec(Matrix::randn(20, 1, 4).unwrap().as_slice().to_vec());
    let x = a.least_squares(&b).unwrap();
    let ax = a.matmul(&x.to_column_matrix().unwrap()).unwrap();
    let residual = b
        .try_sub(&Vector::from_vec(ax.as_slice().to_vec()))
        .unwrap();
    let at_r = a
        .transpose()
        .matmul(&residual.to_column_matrix().unwrap())
        .unwrap();
    for v in at_r.as_slice() {
        assert!(v.abs() < 1e-10, "A^T r should be ~0, got {v}");
    }
}

#[test]
fn svd_least_squares_matches_qr_on_full_rank() {
    let a = Matrix::randn(10, 3, 5).unwrap();
    let b = Vector::from_vec(Matrix::randn(10, 1, 6).unwrap().as_slice().to_vec());
    let x1 = a.least_squares(&b).unwrap();
    let x2 = a.least_squares_svd(&b).unwrap();
    for (p, q) in x1.as_slice().iter().zip(x2.as_slice()) {
        assert_close(*p, *q, 1e-9);
    }
}

#[test]
fn svd_least_squares_handles_rank_deficient_min_norm() {
    let a = m(3, 2, &[1.0, 2.0, 2.0, 4.0, 3.0, 6.0]);
    let b = Vector::from_vec(vec![1.0, 2.0, 3.0]);
    let x = a.least_squares_svd(&b).unwrap();
    // Minimum-norm solution of x0 + 2*x1 = 1 is (0.2, 0.4).
    assert_close(x.get(0).unwrap(), 0.2, 1e-10);
    assert_close(x.get(1).unwrap(), 0.4, 1e-10);
}
