// first trait zeroable
pub trait Zeroable {
    fn zero() -> Self;
    fn one() -> Self;
}

impl Zeroable for f32 {
    fn zero() -> f32 {
        0.0
    }

    fn one() -> Self {
        1.0
    }
}

impl Zeroable for f64 {
    fn zero() -> f64 {
        0.0
    }
    fn one() -> Self {
        1.0
    }
}

impl Zeroable for i32 {
    fn zero() -> i32 {
        0
    }
    fn one() -> Self {
        1
    }
}
impl Zeroable for i64 {
    fn zero() -> i64 {
        0
    }
    fn one() -> Self {
        1
    }
}

impl Zeroable for bool {
    fn zero() -> bool {
        false
    }
    fn one() -> Self {
        true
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

// fourth trait for min

pub trait Minimum {
    fn minimum(&self, other : &Self) -> Self;
}
impl Minimum for f32 {
    fn minimum(&self, other : &Self) -> f32 {
        f32::min(*self, *other)
    }
}
impl Minimum for f64 {
    fn minimum(&self, other : &Self) -> f64 {
        f64::min(*self, *other)
    }
}
impl Minimum for i32 {
    fn minimum(&self, other : &Self) -> i32 {
        i32::min(*self, *other)
    }
}
impl Minimum for i64 {
    fn minimum(&self, other : &Self) -> i64 {
        i64::min(*self, *other)
    }
}

// fifth trait for maximum
pub trait Maximum {
    fn maximum(&self, other : &Self) -> Self;
}
impl Maximum for f32 {
    fn maximum(&self, other : &Self) -> f32 {
        f32::max(*self, *other)
    }
}
impl Maximum for f64 {
    fn maximum(&self, other : &Self) -> f64 {
        f64::max(*self, *other)
    }
}
impl Maximum for i32 {
    fn maximum(&self, other : &Self) -> i32 {
        i32::max(*self, *other)
    }
}
impl Maximum for i64 {
    fn maximum(&self, other : &Self) -> i64 {
        i64::max(*self, *other)
    }
}