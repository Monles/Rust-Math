//! Benchmarks for linear algebra operations

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rust_math_ai::linear_algebra::{Vector, Matrix};

fn vector_dot_product_benchmark(c: &mut Criterion) {
    let v1 = Vector::new((0..1000).map(|x| x as f64).collect());
    let v2 = Vector::new((0..1000).map(|x| x as f64 * 2.0).collect());

    c.bench_function("vector_dot_1000", |b| {
        b.iter(|| {
            black_box(v1.dot(&v2))
        })
    });
}

fn matrix_multiplication_benchmark(c: &mut Criterion) {
    let m1 = Matrix::new(100, 100, vec![1.0; 10000]);
    let m2 = Matrix::new(100, 100, vec![2.0; 10000]);

    c.bench_function("matrix_mul_100x100", |b| {
        b.iter(|| {
            black_box(m1.matmul(&m2))
        })
    });
}

fn matrix_transpose_benchmark(c: &mut Criterion) {
    let m = Matrix::new(1000, 1000, vec![1.0; 1_000_000]);

    c.bench_function("matrix_transpose_1000x1000", |b| {
        b.iter(|| {
            black_box(m.transpose())
        })
    });
}

criterion_group!(
    benches,
    vector_dot_product_benchmark,
    matrix_multiplication_benchmark,
    matrix_transpose_benchmark
);
criterion_main!(benches);
