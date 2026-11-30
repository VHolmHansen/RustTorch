pub trait Zeroable {
    fn zero() -> Self;
}

impl Zeroable for f32 {
    fn zero() -> f32 {
        0.0
    }
}

impl Zeroable for f64 {
    fn zero() -> f64 {
        0.0
    }
}

impl Zeroable for i32 {
    fn zero() -> i32 {
        0
    }
}
impl Zeroable for i64 {
    fn zero() -> i64 {
        0
    }
}

impl Zeroable for bool {
    fn zero() -> bool {
        false
    }
}