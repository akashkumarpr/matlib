mod common;
use common::*;
use matlib::{Matrix, MatrixError};

fn check_svd(a: &Matrix) {
    let svd = a.svd().unwrap();
    let k = a.rows().min(a.cols());
    assert_eq!(svd.u.shape(), (a.rows(), k));
    assert_eq!(svd.v.shape(), (a.cols(), k));
    assert_eq!(svd.s.len(), k);
    assert_matrix_close(&svd.reconstruct().unwrap(), a, 1e-9);
    assert_matrix_close(
        &svd.u.transpose().matmul(&svd.u).unwrap(),
        &Matrix::identity(k).unwrap(),
        1e-9,
    );
    assert_matrix_close(
        &svd.v.transpose().matmul(&svd.v).unwrap(),
        &Matrix::identity(k).unwrap(),
        1e-9,
    );
    assert!(svd.s.windows(2).all(|w| w[0] >= w[1]), "not descending");
    assert!(svd.s.iter().all(|&x| x >= 0.0));
}

#[test]
fn svd_tall_wide_and_square() {
    check_svd(&Matrix::randn(7, 3, 1).unwrap());
    check_svd(&Matrix::randn(3, 7, 2).unwrap());
    check_svd(&Matrix::randn(5, 5, 3).unwrap());
}

#[test]
fn svd_known_singular_values() {
    let a = Matrix::diagonal(&[3.0, 1.0, 2.0]).unwrap();
    let svd = a.svd().unwrap();
    assert_close(svd.s[0], 3.0, 1e-12);
    assert_close(svd.s[1], 2.0, 1e-12);
    assert_close(svd.s[2], 1.0, 1e-12);
}

#[test]
fn svd_matches_eigenvalues_of_ata() {
    let a = Matrix::randn(6, 4, 17).unwrap();
    let svd = a.svd().unwrap();
    let ata = a.transpose().matmul(&a).unwrap();
    let (values, _) = ata.symmetric_eigen(1e-13, 10_000).unwrap();
    for (s, lambda) in svd.s.iter().zip(values) {
        assert_close(s * s, lambda, 1e-8);
    }
}

#[test]
fn svd_rank_deficient_keeps_orthonormal_u() {
    let a = m(3, 3, &[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 1.0, 1.0]);
    check_svd(&a);
    assert_eq!(a.rank().unwrap(), 2);
}

#[test]
fn svd_zero_matrix() {
    let a = Matrix::zeros(3, 2).unwrap();
    check_svd(&a);
    assert_eq!(a.rank().unwrap(), 0);
}

#[test]
fn rank_of_full_rank_matrix() {
    assert_eq!(Matrix::randn(5, 3, 9).unwrap().rank().unwrap(), 3);
    assert_eq!(Matrix::identity(4).unwrap().rank().unwrap(), 4);
}

#[test]
fn condition_number_values() {
    assert_close(
        Matrix::identity(3).unwrap().condition_number().unwrap(),
        1.0,
        1e-12,
    );
    assert_close(
        Matrix::diagonal(&[10.0, 1.0])
            .unwrap()
            .condition_number()
            .unwrap(),
        10.0,
        1e-10,
    );
    assert!(
        m(2, 2, &[1.0, 2.0, 2.0, 4.0])
            .condition_number()
            .unwrap()
            .is_infinite()
    );
}

#[test]
fn pinv_satisfies_penrose_conditions() {
    let a = Matrix::randn(5, 3, 23).unwrap();
    let p = a.pinv().unwrap();
    assert_eq!(p.shape(), (3, 5));
    let apa = a.matmul(&p).unwrap().matmul(&a).unwrap();
    assert_matrix_close(&apa, &a, 1e-9);
    let pap = p.matmul(&a).unwrap().matmul(&p).unwrap();
    assert_matrix_close(&pap, &p, 1e-9);
}

#[test]
fn pinv_of_square_invertible_is_inverse() {
    let a = Matrix::randn(4, 4, 55).unwrap();
    assert_matrix_close(&a.pinv().unwrap(), &a.inverse().unwrap(), 1e-8);
}

#[test]
fn svd_rejects_bad_input() {
    assert_eq!(
        Matrix::zeros(0, 0).unwrap().svd().unwrap_err(),
        MatrixError::EmptyInput
    );
    assert_eq!(
        m(1, 1, &[f64::NAN]).svd().unwrap_err(),
        MatrixError::NumericalError
    );
}

#[test]
fn svd_handles_widely_scaled_columns() {
    let a = Matrix::from_fn(6, 3, |i, j| (i + 1) as f64 * 10f64.powi(j as i32 * 4)).unwrap();
    let svd = a.svd().unwrap();
    assert_matrix_close(&svd.reconstruct().unwrap(), &a, 1e-4 * a.max_abs());
}
