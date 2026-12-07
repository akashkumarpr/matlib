mod common;
use common::*;
use matlib::Matrix;

#[test]
fn qr_decomposition_3x2() {
    let a = m(3, 2, &[12.0, -51.0, 6.0, 167.0, -4.0, 24.0]);
    let (q, r) = a.qr().unwrap();
    assert_eq!(q.shape(), (3, 3));
    assert_eq!(r.shape(), (3, 2));
    assert_matrix_close(&q.matmul(&r).unwrap(), &a, 1e-9);
    assert_matrix_close(
        &q.transpose().matmul(&q).unwrap(),
        &Matrix::identity(3).unwrap(),
        1e-9,
    );
}

#[test]
fn qr_decomposition_square() {
    let a = m(2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let (q, r) = a.qr().unwrap();
    assert_matrix_close(&q.matmul(&r).unwrap(), &a, 1e-9);
}

#[test]
fn qr_decomposition_wide_matrix() {
    let a = m(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let (q, r) = a.qr().unwrap();
    assert_eq!(q.shape(), (2, 2));
    assert_eq!(r.shape(), (2, 3));
    assert_matrix_close(&q.matmul(&r).unwrap(), &a, 1e-9);
}

#[test]
fn qr_zero_matrix() {
    let a = Matrix::zeros(3, 2).unwrap();
    let (q, r) = a.qr().unwrap();
    assert_matrix_close(&q.matmul(&r).unwrap(), &a, 1e-9);
}

#[test]
fn qr_rejects_non_finite_input() {
    assert!(m(2, 2, &[1.0, f64::NAN, 3.0, 4.0]).qr().is_err());
}

#[test]
fn qr_r_is_upper_triangular() {
    let a = Matrix::randn(6, 4, 7).unwrap();
    let (_, r) = a.qr().unwrap();
    for i in 0..6 {
        for j in 0..i.min(4) {
            assert_eq!(r.get(i, j).unwrap(), 0.0);
        }
    }
}

#[test]
fn qr_reduced_shapes_and_reconstruction() {
    let a = Matrix::randn(5, 3, 11).unwrap();
    let (q, r) = a.qr_reduced().unwrap();
    assert_eq!(q.shape(), (5, 3));
    assert_eq!(r.shape(), (3, 3));
    assert_matrix_close(&q.matmul(&r).unwrap(), &a, 1e-9);
    assert_matrix_close(
        &q.transpose().matmul(&q).unwrap(),
        &Matrix::identity(3).unwrap(),
        1e-9,
    );
}
