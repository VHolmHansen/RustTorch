// first trait zeroable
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
// second trait sqrt
pub trait Sqrt {
    fn sqrt(&self) -> Self;
}

impl Sqrt for f32 {
    fn sqrt(&self) -> f32 {
        f32::sqrt(*self)
    }
}

impl Sqrt for f64 {
    fn sqrt(&self) -> f64 {

        f64::sqrt(*self)
    }
}

impl Sqrt for i32 {
    fn sqrt(&self) -> i32 {
        self.isqrt()
    }
}
impl Sqrt for i64 {
    fn sqrt(&self) -> i64 {
        self.isqrt()
    }
}
// third trait ability to do exponential
pub trait Exp {
    fn exp(&self) -> Self;
}
impl Exp for f32 {
    fn exp(&self) -> f32 {
        f32::exp(*self)
    }
}
impl Exp for f64 {
    fn exp(&self) -> f64 {
        f64::exp(*self)
    }
}