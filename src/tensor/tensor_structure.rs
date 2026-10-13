// https://huggingface.co/blog/KeighBee/tensors-from-scratch-in-rust-p1
// https://huggingface.co/blog/KeighBee/tensors-from-scratch-in-rust-p2
// https://huggingface.co/blog/KeighBee/tensors-from-scratch-in-rust-p3

use crate::tensor::zero_able::*;
#[derive(Debug, Clone, PartialEq)]
struct TensorShape {
    shape : Vec<usize>, // defines shape of vector, matrix or tensor, i.e. [3] a vector with 3, [2,3] a 2x3 matrix
    strides : Vec<usize> // an upgraded version with strides precomputed
}

impl TensorShape {
    fn new(shape: Vec<usize>) -> Self {
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1]; // precomputation of the strides
        }
        TensorShape { shape, strides }
    }
    fn size(&self) -> usize {
            self.shape.iter().product()
    }
    fn ravel_index(&self, indices: &[usize]) -> usize { // updated version with precomputed strides
        if indices.len() != self.shape.len() {
            panic!("Indices length does not match tensor shape dimensions.");
        }

        indices
            .iter()
            .zip(self.strides.iter()) 
            .map(|(&idx, &stride)| idx * stride) 
            .sum()
    }

    fn unravel_index(&self, index: usize) -> Vec<usize> { // updated version with precomputed strides
        if self.shape.is_empty() {
            return vec![];
        }

        let mut indices = vec![0; self.shape.len()];
        let mut remaining_index = index;

        for (i, &stride) in self.strides.iter().enumerate() {
            indices[i] = remaining_index / stride; 
            remaining_index %= stride; 
        }

        indices
    }
    fn permute(&self, permuted_indices: &[usize]) -> Self { // permute operation for tensorshape
        let shape = permuted_indices.iter().map(|&i| self.shape[i]).collect();
        let strides = permuted_indices.iter().map(|&i| self.strides[i]).collect();
        Self { shape, strides }
    }

}
#[derive(Debug, Clone, PartialEq)]
struct TensorStorage<T> {
    data : Vec<T>
}
#[derive(Debug, Clone, PartialEq)]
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
        let shape = TensorShape::new(shape); // Changed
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

impl<T: Clone + Zeroable> Tensor<T> {
    fn permute(&self, permuted_indices: &[usize]) -> Self {
        Tensor {
            shape: self.shape.permute(permuted_indices),
            storage: self.storage.clone(),
        }
    }
}
