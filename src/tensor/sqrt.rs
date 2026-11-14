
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