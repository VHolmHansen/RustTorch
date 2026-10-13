// https://huggingface.co/blog/KeighBee/tensors-from-scratch-in-rust-p1
// https://huggingface.co/blog/KeighBee/tensors-from-scratch-in-rust-p2
// https://huggingface.co/blog/KeighBee/tensors-from-scratch-in-rust-p3

use crate::tensor::zero_able::*;
use std::ops::RangeInclusive; // range inclusive, is  the rust 1..=2, so a range that is also inclusive
use std::ops::{Index, IndexMut}; // getting these from std makes it so we should be able to say Tensor[index] = ...
#[derive(Debug, Clone, PartialEq)]
struct TensorShape {
    shape : Vec<usize>, // defines shape of vector, matrix or tensor, i.e. [3] a vector with 3, [2,3] a 2x3 matrix
    strides : Vec<usize>, // an upgraded version with strides precomputed
    linear_offset: usize, // this is used for slicing
}

impl TensorShape {
    fn new(shape: Vec<usize>) -> Self {
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1]; // precomputation of the strides
        }
        TensorShape { shape, strides , linear_offset: 0}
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
        Self { shape, strides , linear_offset: self.linear_offset }
    }
    fn merge(&self, dim_range: RangeInclusive<usize>) -> Self {
        let (start, end) = (*dim_range.start(), *dim_range.end());

        assert!(
            start <= end && end < self.shape.len(),
            "Invalid dimension range for merge"
        );

        let merged_size = self.shape[dim_range.clone()].iter().product();
        let merged_stride = self.strides[end];

        let mut new_shape = Vec::with_capacity(self.shape.len() - (end - start));
        let mut new_strides = Vec::with_capacity(self.strides.len() - (end - start));

        new_shape.extend_from_slice(&self.shape[..start]);
        new_shape.push(merged_size);
        new_shape.extend_from_slice(&self.shape[end + 1..]);

        new_strides.extend_from_slice(&self.strides[..start]);
        new_strides.push(merged_stride);
        new_strides.extend_from_slice(&self.strides[end + 1..]);

        Self {
            shape: new_shape,
            strides: new_strides,
            linear_offset: self.linear_offset
        }
    }
    fn split(&self, dim: usize, shape: &[usize]) -> Self {
        if dim >= self.shape.len() {
            panic!("Dimension index out of bounds");
        }

        let original_size = self.shape[dim];
        let original_stride = self.strides[dim];

        // Calculate the product of non-zero sizes and find wildcard
        let mut non_zero_product = 1usize;
        let mut zero_index = None;

        for (i, &size) in shape.iter().enumerate() {
            if size == 0 {
                if zero_index.is_some() {
                    panic!("Cannot have more than one wildcard (0) in split sizes");
                }
                zero_index = Some(i);
            } else {
                non_zero_product *= size;
            }
        }

        // Create the final sizes, inferring wildcards
        let mut final_sizes = shape.to_vec();
        if let Some(zero_index) = zero_index {
            if original_size % non_zero_product != 0 {
                panic!(
                    "Cannot split dimension of size {} into sizes {:?}",
                    original_size, shape
                );
            }
            let inferred_size = original_size / non_zero_product;
            final_sizes[zero_index] = inferred_size;
        }

        let mut new_shape = Vec::new();
        let mut new_strides = Vec::new();

        // Add dimensions before the split
        new_shape.extend_from_slice(&self.shape[..dim]);
        new_strides.extend_from_slice(&self.strides[..dim]);

        // Calculate strides for the split dimensions
        let mut current_stride = original_stride;
        for &size in final_sizes.iter().rev() {
            new_strides.push(current_stride);
            current_stride *= size;
        }

        // Reverse the strides we just added to maintain correct order
        let start_idx = new_strides.len() - final_sizes.len();
        new_strides[start_idx..].reverse();

        // Add the split dimensions to shape
        new_shape.extend_from_slice(&final_sizes);

        // Add remaining dimensions after the split
        if dim + 1 < self.shape.len() {
            new_shape.extend_from_slice(&self.shape[dim + 1..]);
            new_strides.extend_from_slice(&self.strides[dim + 1..]);
        }

        Self {
            shape: new_shape,
            strides: new_strides,
            linear_offset: self.linear_offset
        }
    }
    fn slice(&self, dim: usize, range: RangeInclusive<usize>) -> Self {
        if dim >= self.shape.len() {
            panic!("Dimension index out of bounds");
        }

        let start = *range.start();
        let end = *range.end();

        if start > end || end >= self.shape[dim] {
            panic!("Invalid slice range for dimension {}", dim);
        }

        let mut new_shape = self.shape.clone();
        new_shape[dim] = end - start + 1; // inclusive range

        let additional_offset = start * self.strides[dim];

        Self {
            shape: new_shape,
            strides: self.strides.clone(),
            linear_offset: self.linear_offset + additional_offset,
        }
    }
    fn skip(&self, dim: usize, step: usize) -> Self {
        // perform the equivalent of slicing with no range, but a step
        if dim >= self.shape.len() {
            panic!("Dimension index out of bounds");
        }

        let mut new_strides = self.strides.clone();
        new_strides[dim] = new_strides[dim] * step;

        let mut new_shape = self.shape.clone();
        new_shape[dim] = new_shape[dim].div_ceil(step);

        Self {
            shape: new_shape,
            strides: new_strides,
            linear_offset: self.linear_offset,
        }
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
    fn permute(&self, permuted_indices: &[usize]) -> Self { // when calling permute we simply need to permute the shape
        Tensor {
            shape: self.shape.permute(permuted_indices),
            storage: self.storage.clone(),
        }
    }
    fn merge(&self, dim_range: RangeInclusive<usize>) -> Self { // when calling merge, we simply need to merge the shape
        Tensor {
            shape: self.shape.merge(dim_range),
            storage: self.storage.clone(),
        }
    }
    fn split(&self, dim: usize, shape: &[usize]) -> Self {
        Tensor {
            shape: self.shape.split(dim, shape),
            storage: self.storage.clone(),
        }
    }
    fn slice(&self, dim: usize, range: RangeInclusive<usize>) -> Self {
        Tensor {
            shape: self.shape.slice(dim, range),
            storage: self.storage.clone(),
        }
    }
    fn skip(&self, dim: usize, step: usize) -> Self {
        Tensor {
            shape: self.shape.skip(dim, step),
            storage: self.storage.clone(),
        }
    }
}
