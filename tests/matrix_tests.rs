mod common;
use common::*;
use matlib::{Matrix, MatrixError, Vector};

fn sample() -> Matrix {
    m(3, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
}

// ---- slicing ----
#[test]
fn slicing_row_column_submatrix() {
    let a = sample();
    assert_eq!(a.row(1).unwrap(), vec![4.0, 5.0, 6.0]);
    assert_eq!(a.column(1).unwrap(), vec![2.0, 5.0, 8.0]);
    let sub = a.slice(0..2, 1..3).unwrap();
    assert_eq!(sub, m(2, 2, &[2.0, 3.0, 5.0, 6.0]));
}

#[test]
fn slicing_invalid_ranges() {
    let a = sample();
    assert!(a.row(5).is_err());
    assert!(a.column(5).is_err());
    assert!(a.slice(0..5, 0..2).is_err());
    #[allow(clippy::reversed_empty_ranges)]
    let reversed = a.slice(2..1, 0..1);
    assert!(reversed.is_err());
}

#[test]
fn slicing_empty_range_is_empty_matrix() {
    let e = sample().slice(1..1, 0..3).unwrap();
    assert!(e.is_empty());
    assert_eq!(e.shape(), (0, 3));
}

// ---- basic arithmetic ----
#[test]
fn transpose_add_sub_scale() {
    let a = m(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(a.transpose().shape(), (3, 2));
    assert_eq!(a.transpose().transpose(), a);
    assert_eq!(a.try_add(&a).unwrap(), a.scale(2.0));
    assert_eq!(a.try_sub(&a).unwrap(), Matrix::zeros(2, 3).unwrap());
    assert!(a.try_add(&Matrix::zeros(3, 2).unwrap()).is_err());
}

#[test]
fn matmul_known_result_and_mismatch() {
    let a = m(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = m(3, 2, &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    assert_eq!(a.matmul(&b).unwrap(), m(2, 2, &[58.0, 64.0, 139.0, 154.0]));
    assert!(a.matmul(&a).is_err());
}

#[test]
fn matmul_with_empty_dimensions() {
    let a = Matrix::zeros(0, 3).unwrap();
    let b = Matrix::zeros(3, 2).unwrap();
    assert_eq!(a.matmul(&b).unwrap().shape(), (0, 2));
}

#[test]
fn parallel_matmul_matches_naive() {
    // Large enough to cross the parallel threshold (128^3 = 2^21).
    let n = 130;
    let a = Matrix::randn(n, n, 1).unwrap();
    let b = Matrix::randn(n, n, 2).unwrap();
    let c = a.matmul(&b).unwrap();
    for &(i, j) in &[(0, 0), (5, 77), (129, 129), (64, 3)] {
        let expected: f64 = (0..n)
            .map(|k| a.get(i, k).unwrap() * b.get(k, j).unwrap())
            .sum();
        assert_close(c.get(i, j).unwrap(), expected, 1e-9);
    }
}

#[test]
fn get_set_bounds() {
    let mut a = sample();
    a.set(0, 0, 42.0).unwrap();
    assert_eq!(a.get(0, 0).unwrap(), 42.0);
    assert!(matches!(
        a.get(3, 0),
        Err(MatrixError::IndexOutOfBounds { .. })
    ));
    assert!(a.set(0, 3, 1.0).is_err());
}

#[test]
fn from_vec_validates_length_and_overflow() {
    assert!(matches!(
        Matrix::from_vec(2, 2, vec![1.0]),
        Err(MatrixError::InvalidDataLength {
            expected: 4,
            actual: 1
        })
    ));
    assert_eq!(
        Matrix::zeros(usize::MAX, 2).unwrap_err(),
        MatrixError::SizeOverflow
    );
}

#[test]
fn sum_is_consistent_with_vector() {
    assert_close(sample().sum().unwrap(), 45.0, 1e-12);
    assert!(m(1, 2, &[1.0, f64::NAN]).sum().is_err());
    assert!(m(1, 2, &[f64::MAX, f64::MAX]).sum().is_err());
}

// ---- element-wise ----
#[test]
fn elementwise_ops() {
    let a = m(2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let b = m(2, 2, &[2.0, 2.0, 2.0, 2.0]);
    assert_eq!(a.elem_mul(&b).unwrap(), m(2, 2, &[2.0, 4.0, 6.0, 8.0]));
    assert_eq!(a.elem_div(&b).unwrap(), m(2, 2, &[0.5, 1.0, 1.5, 2.0]));
    assert_eq!(a.elem_pow(2.0).unwrap(), m(2, 2, &[1.0, 4.0, 9.0, 16.0]));
    assert!(a.elem_div(&Matrix::zeros(2, 2).unwrap()).is_err());
    assert!(a.elem_mul(&Matrix::zeros(3, 3).unwrap()).is_err());
    assert!(a.elem_pow(f64::NAN).is_err());
}

#[test]
fn map_functions_reject_non_finite_results() {
    let a = m(1, 2, &[4.0, 9.0]);
    assert_eq!(a.sqrt().unwrap(), m(1, 2, &[2.0, 3.0]));
    assert!(m(1, 1, &[-1.0]).sqrt().is_err());
    assert!(m(1, 1, &[0.0]).ln().is_err());
    assert!(m(1, 1, &[1000.0]).exp().is_err());
    assert_close(
        Matrix::zeros(1, 1)
            .unwrap()
            .cos()
            .unwrap()
            .get(0, 0)
            .unwrap(),
        1.0,
        1e-15,
    );
}

// ---- constructors ----
#[test]
fn constructors() {
    assert_eq!(Matrix::ones(2, 2).unwrap().sum().unwrap(), 4.0);
    assert_eq!(
        Matrix::full(1, 3, 2.5).unwrap().as_slice(),
        &[2.5, 2.5, 2.5]
    );
    assert_eq!(Matrix::eye(2).unwrap(), m(2, 2, &[1.0, 0.0, 0.0, 1.0]));
    assert_eq!(
        Matrix::diagonal(&[1.0, 2.0]).unwrap(),
        m(2, 2, &[1.0, 0.0, 0.0, 2.0])
    );
    assert_eq!(
        Matrix::from_rows(&[vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap(),
        m(2, 2, &[1.0, 2.0, 3.0, 4.0])
    );
    assert!(Matrix::from_rows(&[vec![1.0], vec![1.0, 2.0]]).is_err());
    assert_eq!(
        Matrix::from_fn(2, 2, |i, j| (i * 2 + j) as f64).unwrap(),
        m(2, 2, &[0.0, 1.0, 2.0, 3.0])
    );
}

#[test]
fn rand_is_deterministic_and_in_range() {
    let a = Matrix::rand(10, 10, 5).unwrap();
    assert_eq!(a, Matrix::rand(10, 10, 5).unwrap());
    assert_ne!(a, Matrix::rand(10, 10, 6).unwrap());
    assert!(a.as_slice().iter().all(|&x| (0.0..1.0).contains(&x)));
}

#[test]
fn randn_has_roughly_standard_moments() {
    let a = Matrix::randn(200, 50, 123).unwrap();
    let x = Vector::from_vec(a.as_slice().to_vec());
    assert!(x.mean().unwrap().abs() < 0.05);
    assert!((x.std_dev().unwrap() - 1.0).abs() < 0.05);
}

// ---- broadcasting ----
#[test]
fn broadcast_row_and_column() {
    let a = m(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let row = m(1, 3, &[10.0, 20.0, 30.0]);
    let col = m(2, 1, &[100.0, 200.0]);
    assert_eq!(
        a.broadcast_add(&row).unwrap(),
        m(2, 3, &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0])
    );
    assert_eq!(
        a.broadcast_sub(&col).unwrap(),
        m(2, 3, &[-99.0, -98.0, -97.0, -196.0, -195.0, -194.0])
    );
    assert_eq!(a.broadcast_mul(&m(1, 1, &[2.0])).unwrap(), a.scale(2.0));
}

#[test]
fn broadcast_both_operands_expand() {
    let col = m(2, 1, &[1.0, 2.0]);
    let row = m(1, 3, &[10.0, 20.0, 30.0]);
    assert_eq!(
        col.broadcast_add(&row).unwrap(),
        m(2, 3, &[11.0, 21.0, 31.0, 12.0, 22.0, 32.0])
    );
}

#[test]
fn broadcast_rejects_incompatible_shapes_and_zero_division() {
    let a = Matrix::zeros(2, 3).unwrap();
    assert!(a.broadcast_add(&Matrix::zeros(3, 2).unwrap()).is_err());
    assert!(a.broadcast_div(&Matrix::zeros(1, 3).unwrap()).is_err());
}

#[test]
fn axis_reductions() {
    let a = m(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(a.col_sums().unwrap(), m(1, 3, &[5.0, 7.0, 9.0]));
    assert_eq!(a.row_sums().unwrap(), m(2, 1, &[6.0, 15.0]));
    assert_eq!(a.col_means().unwrap(), m(1, 3, &[2.5, 3.5, 4.5]));
    assert!(Matrix::zeros(0, 3).unwrap().col_means().is_err());
}

// ---- vector ----
#[test]
fn vector_basics() {
    let a = Vector::from_vec(vec![3.0, 4.0]);
    assert_close(a.norm(), 5.0, 1e-12);
    assert_close(a.normalize().unwrap().norm(), 1.0, 1e-12);
    assert_eq!(
        Vector::zeros(2).normalize().unwrap_err(),
        MatrixError::ZeroVector
    );
    assert_close(a.dot(&a).unwrap(), 25.0, 1e-12);
    assert!(a.dot(&Vector::zeros(3)).is_err());
    assert_eq!(a.try_add(&a).unwrap(), a.scale(2.0));
    assert_eq!(a.try_sub(&a).unwrap(), Vector::zeros(2));
}

#[test]
fn vector_linspace_and_get_set() {
    let x = Vector::linspace(0.0, 1.0, 5);
    assert_eq!(x.as_slice(), &[0.0, 0.25, 0.5, 0.75, 1.0]);
    assert_eq!(Vector::linspace(2.0, 9.0, 1).as_slice(), &[2.0]);
    assert!(Vector::linspace(0.0, 1.0, 0).is_empty());
    let mut v = Vector::zeros(2);
    assert!(v.set(1, 5.0));
    assert!(!v.set(2, 5.0));
    assert_eq!(v.get(1), Some(5.0));
    assert_eq!(v.get(2), None);
}

#[test]
fn error_messages_are_readable() {
    assert_eq!(
        MatrixError::ZeroVector.to_string(),
        "Operation is undefined for a zero-length or zero-magnitude vector"
    );
    assert!(
        MatrixError::NotConverged { iterations: 3 }
            .to_string()
            .contains('3')
    );
}
