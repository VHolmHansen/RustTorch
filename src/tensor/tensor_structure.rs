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

use std::ops::{Index, IndexMut}; // getting these from std makes it so we should be able to say Tensor[index] = ...

// thereis a mutable and immutable options
impl<T> Index<usize> for TensorStorage<T> { // normal index, has only access/read
    type Output = T;
    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<T> IndexMut<usize> for TensorStorage<T> { // indexmut makes it so we can have mutable objects for which we can overwrite values
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

impl<T : Zeroable> Index<&[usize]> for Tensor<T> { // with them defined for tensorstorage, we can also do them for tensor
    // since now we should be able to do tensorstorage[index], after this we can do tensor[index], and it will access it in tensorstorage
    type Output = T;

    fn index(&self, indices: &[usize]) -> &Self::Output {
        &self.storage[self.shape.ravel_index(indices)]
    }
}

impl<T : Zeroable> IndexMut<&[usize]> for Tensor<T> { // also impl for the mutable version
    fn index_mut(&mut self, indices: &[usize]) -> &mut Self::Output {
        &mut self.storage[self.shape.ravel_index(indices)]
    }
}