// https://huggingface.co/blog/KeighBee/tensors-from-scratch-in-rust-p1
// https://huggingface.co/blog/KeighBee/tensors-from-scratch-in-rust-p2
// https://huggingface.co/blog/KeighBee/tensors-from-scratch-in-rust-p3

use crate::tensor::zero_able::*;

struct TensorShape {
    shape : Vec<usize> // defines shape of vector, matrix or tensor, i.e. [3] a vector with 3, [2,3] a 2x3 matrix
}

impl TensorShape {
    fn size(&self) -> usize {
            self.shape.iter().product()
    }
    fn ravel_index(&self, indices: &[usize]) -> usize {
        if indices.len() != self.shape.len() {
            panic!("Indices length does not match tensor shape dimensions.");
        }

        indices.iter().zip(self.shape.iter())
            .rev()
            .scan(1, |stride, (&idx, &dim_size)| { // we reverse it because the last dimension has stride 1, and the other is a product of the other strides
                let result = idx * *stride; // the contribution of the dimension, its stride times the index
                *stride *= dim_size; // calculate the next stride, this dimension size times the previous ones
                Some(result)
            })
            .sum()
    }
    fn unravel_index(&self, index: usize) -> Vec<usize> {
        if self.shape.is_empty() {
            return vec![];
        }

        let mut indices = vec![0; self.shape.len()];
        let mut remaining_index = index;

        for (i, &dim_size) in self.shape.iter().enumerate().rev() {
            indices[i] = remaining_index % dim_size; // modulo dimension size, give that coordinate
            remaining_index /= dim_size; // the remainder is needed to get the other parts of the coordinate
        }

        indices
    }


}

struct TensorStorage<T> {
    data : Vec<T>
}

pub struct Tensor<T : Zeroable> { // actual tensor, have defined the data it stores, and the shape, where there should be a matchup
    shape: TensorShape,
    storage: TensorStorage<T>,
}
impl<T: Zeroable + Clone> TensorStorage<T> {
    fn zeros(size: usize) -> Self {
        TensorStorage {
            data: vec![T::zero(); size], // clone and zeroable is required here, and that propagates to Tensor
        }
    }
}

impl<T : Zeroable + Clone> Tensor<T> {
    fn zeros(shape: Vec<usize>) -> Self {
        let shape = TensorShape { shape };
        let storage = TensorStorage::<T>::zeros(shape.size());
        Tensor { shape, storage }
    }
}

