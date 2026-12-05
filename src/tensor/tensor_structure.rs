// https://huggingface.co/blog/KeighBee/tensors-from-scratch-in-rust-p1
// https://huggingface.co/blog/KeighBee/tensors-from-scratch-in-rust-p2
// https://huggingface.co/blog/KeighBee/tensors-from-scratch-in-rust-p3

use std::cmp::min;
use std::ops::{Add, Div, Mul, RangeInclusive, Sub}; // range inclusive, is  the rust 1..=2, so a range that is also inclusive
use std::ops::{Index, IndexMut};
use crate::tensor::traits_for_tensor::{Exp, Maximum, Minimum, Sqrt, Zeroable};

// getting these from std makes it so we should be able to say Tensor[index] = ...
#[derive(Debug, Clone, PartialEq)]
struct TensorShape {
    shape : Vec<usize>, // defines shape of vector, matrix or tensor, i.e. [3] a vector with 3, [2,3] a 2x3 matrix
    strides : Vec<usize>, // an upgraded version with strides precomputed
}

impl TensorShape {
    fn new(shape: Vec<usize>) -> Self {
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1]; // precomputation of the strides
        }
        TensorShape { shape, strides}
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


        Self {
            shape: new_shape,
            strides: self.strides.clone(),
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
        }
    }
    fn broadcast_shape(
        &self,
        other: &TensorShape,
        corresponding_dimensions: &[(usize, usize)],
    ) -> TensorShape {
        // Create mapping for corresponding dimensions
        let mut dim_correspondence = std::collections::HashMap::new();
        let mut other_dim_used = vec![false; other.shape.len()];

        for &(self_dim, other_dim) in corresponding_dimensions {
            if self_dim >= self.shape.len() || other_dim >= other.shape.len() {
                panic!("Dimension index out of bounds");
            }
            dim_correspondence.insert(self_dim, other_dim);
            other_dim_used[other_dim] = true;
        }

        // Build output shape: LHS dimensions (with broadcasting) + remaining RHS dimensions
        let mut output_shape = Vec::new();

        // Process LHS dimensions in order
        for (self_dim, &self_size) in self.shape.iter().enumerate() { // self_dim is index in the vec, where self_size is the actual value
            if let Some(&other_dim) = dim_correspondence.get(&self_dim) {
                let other_size = other.shape[other_dim];

                if self_size == other_size {
                    output_shape.push(self_size);
                } else if self_size == 1 {
                    output_shape.push(other_size);
                } else if other_size == 1 {
                    output_shape.push(self_size);
                } else {
                    panic!(
                        "Cannot broadcast dimensions: {} and {}",
                        self_size, other_size
                    );
                }
            } else {
                output_shape.push(self_size);
            }
        }

        // Add remaining RHS dimensions that weren't used in correspondence
        for (other_dim, &other_size) in other.shape.iter().enumerate() {
            if !other_dim_used[other_dim] {
                output_shape.push(other_size);
            }
        }

        TensorShape::new(output_shape)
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
    fn map<F, U>(&self, f: F) -> TensorStorage<U>
    where
        F: Fn(&T) -> U,
    {
        TensorStorage {
            data: self.data.iter().map(f).collect(), // map simply takes a function, and applies it to every value
        }
    }
    fn reduce<F>(&self, shape: &TensorShape, dim: usize, f: F) -> TensorStorage<T>
    where
        F: Fn(&T, &T) -> T,
        T: Zeroable,
    {
        // Calculate result shape by removing the reduction dimension
        let mut result_shape_vec = shape.shape.clone();
        result_shape_vec.remove(dim);

        if result_shape_vec.is_empty() {
            // Reducing to scalar
            let v = self
                .data
                .iter()
                .cloned()
                .reduce(|a, b| f(&a, &b))
                .expect("Cannot reduce an empty tensor storage");
            return TensorStorage { data: vec![v] };
        }

        let result_shape = TensorShape::new(result_shape_vec);
        let mut result_storage = TensorStorage::zeros(result_shape.size());

        // Iterate through all positions in the result tensor
        for result_flat_idx in 0..result_shape.size() {
            let result_multi_idx = result_shape.unravel_index(result_flat_idx);

            // For each result position, reduce along the specified dimension
            let mut accumulated_value: Option<T> = None;

            for dim_idx in 0..shape.shape[dim] {
                // Reconstruct the full multi-index by inserting the dimension index
                let mut full_multi_idx = Vec::with_capacity(shape.shape.len());
                let mut result_idx_pos = 0;

                for d in 0..shape.shape.len() {
                    if d == dim {
                        full_multi_idx.push(dim_idx);
                    } else {
                        full_multi_idx.push(result_multi_idx[result_idx_pos]);
                        result_idx_pos += 1;
                    }
                }

                let source_flat_idx = shape.ravel_index(&full_multi_idx);
                let value = &self[source_flat_idx];

                accumulated_value = match accumulated_value {
                    None => Some(value.clone()),
                    Some(acc) => Some(f(&acc, value)),
                };
            }

            result_storage[result_flat_idx] = accumulated_value.unwrap();
        }

        result_storage
    }
    fn broadcast_op<F, U, T2>(
        &self,
        self_shape: &TensorShape,
        other: &TensorStorage<T2>,
        other_shape: &TensorShape,
        corresponding_dimensions: &[(usize, usize)],
        f: F,
    ) -> TensorStorage<U>
    where
        F: Fn(&T, &T2) -> U,
        U: Zeroable + Clone,
    {
        let result_shape = self_shape.broadcast_shape(other_shape, corresponding_dimensions);
        let mut result = TensorStorage::<U>::zeros(result_shape.size());

        // Create mapping for corresponding dimensions
        let mut dim_correspondence = std::collections::HashMap::new();
        let mut other_dim_used = vec![false; other_shape.shape.len()];

        for &(self_dim, other_dim) in corresponding_dimensions {
            dim_correspondence.insert(self_dim, other_dim);
            other_dim_used[other_dim] = true;
        }

        // Perform the element-wise operation
        for flat_idx in 0..result_shape.size() {
            let output_multi_idx = result_shape.unravel_index(flat_idx);

            // Map output indices to input tensor indices
            let mut self_idx = vec![0; self_shape.shape.len()];
            let mut other_idx = vec![0; other_shape.shape.len()];

            // Map LHS dimensions
            for (self_dim, &self_size) in self_shape.shape.iter().enumerate() {
                let output_val = output_multi_idx[self_dim];

                if let Some(&other_dim) = dim_correspondence.get(&self_dim) {
                    if self_size == 1 {
                        self_idx[self_dim] = 0;
                    } else {
                        self_idx[self_dim] = output_val;
                    }

                    if other_shape.shape[other_dim] == 1 {
                        other_idx[other_dim] = 0;
                    } else {
                        other_idx[other_dim] = output_val;
                    }
                } else {
                    self_idx[self_dim] = output_val;
                }
            }

            // Map remaining RHS dimensions
            let mut rhs_output_offset = self_shape.shape.len();
            for (other_dim, _) in other_shape.shape.iter().enumerate() {
                if !other_dim_used[other_dim] {
                    other_idx[other_dim] = output_multi_idx[rhs_output_offset];
                    rhs_output_offset += 1;
                }
            }

            // Get values from input tensors using proper indexing
            let self_flat = self_shape.ravel_index(&self_idx);
            let other_flat = other_shape.ravel_index(&other_idx);

            let self_val = &self[self_flat];
            let other_val = &other[other_flat];

            // Apply operation and store result
            result[flat_idx] = f(self_val, other_val);
        }

        result
    }
    fn slice_mut(&self, dim: usize, shape: TensorShape, range : RangeInclusive<usize>) -> TensorStorage<T> {
        let current_dat = match dim {
            0 => self.data.clone()[(*range.start()*shape.shape[1])..((*range.start()+1)*shape.shape[1])].to_vec(),
            1 => self.data[*range.start()..].iter().step_by(shape.shape[1]).cloned().collect(),
            _ => panic!("illegal dimension index"),
        };

        TensorStorage {
            data: current_dat,
        }
    }
}

impl<T : Zeroable + Clone> Tensor<T> {
    fn zeros(shape: Vec<usize>) -> Self {
        let shape = TensorShape::new(shape); // Changed
        let storage = TensorStorage::<T>::zeros(shape.size());
        Tensor { shape, storage }
    }
    fn map<F, U : Zeroable>(&self, f: F) -> Tensor<U>
    where
        F: Fn(&T) -> U,
    {
        Tensor {
            shape: self.shape.clone(),
            storage: self.storage.map(f),
        }
    }
    fn reduce<F>(&self, dim: usize, f: F) -> Tensor<T>
    where
        F: Fn(&T, &T) -> T,
    {
        if dim >= self.shape.shape.len() {
            panic!(
                "dim {} out of bounds for tensor with {} dimensions",
                dim,
                self.shape.shape.len()
            );
        }

        let result_storage = self.storage.reduce(&self.shape, dim, f);

        // Calculate result shape by removing the reduction dimension
        let mut result_shape_vec = self.shape.shape.clone();
        result_shape_vec.remove(dim);
        let result_tensor_shape = TensorShape::new(result_shape_vec);

        Tensor {
            shape: result_tensor_shape,
            storage: result_storage,
        }
    }
    fn broadcast_op<F, U, T2>(
        &self,
        other: &Tensor<T2>,
        corresponding_dimensions: &[(usize, usize)],
        f: F,
    ) -> Tensor<U>
    where
        F: Fn(&T, &T2) -> U,
        U: Zeroable + Clone, T2: Zeroable
    {
        let result_shape = self
            .shape
            .broadcast_shape(&other.shape, corresponding_dimensions);

        let result_storage = self.storage.broadcast_op(
            &self.shape,
            &other.storage,
            &other.shape,
            corresponding_dimensions,
            f,
        );

        Tensor {
            shape: result_shape,
            storage: result_storage,
        }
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
    fn slice_mut(&self, dim: usize, range: RangeInclusive<usize>) -> Tensor<T>  {// only for getting rows and columns
        let mut new_shape = self.shape.shape.clone();
        new_shape[dim] = 1;

        Tensor {
            shape: TensorShape::new(new_shape),
            storage: self.storage.slice_mut(dim, self.shape.clone(), range),
        }
    }

    fn skip(&self, dim: usize, step: usize) -> Self {
        Tensor {
            shape: self.shape.skip(dim, step),
            storage: self.storage.clone(),
        }
    }
    pub fn tensor_scalar(value: T) -> Self { // making a scalar, and making this function public
        Tensor {
            shape: TensorShape::new(vec![]), // it is supposed to have 0 dimensions
            storage: TensorStorage { data: vec![value] },
        }
    }
    pub fn tensor_vector(value: Vec<T>) -> Self { // always a row vector
        Tensor {
            shape: TensorShape::new(vec![1, value.len()]),
            storage: TensorStorage { data: value },
        }
    }
    pub fn tensor_matrix(value: Vec<Vec<T>>) -> Self {
        let rows = value.len();
        let cols = value.first().map_or(0, |row| row.len());

        for (i, row) in value.iter().enumerate() {
            assert_eq!(row.len(), cols, "illegal matrix: row {i} has length {}, expected {cols}", row.len());
        }
        let shape = TensorShape::new(vec![rows, cols]);
        let data: Vec<T> = value.into_iter().flatten().collect();

        Tensor {
            shape,
            storage: TensorStorage { data },
        }
    }
    pub fn identity_matrix(shape : &[usize]) -> Self {
        assert_eq!(shape.len(), 2);
        let mut matrix = Tensor::zeros(Vec::from(shape));
        let min = std::cmp::min(shape[0], shape[1]);

        for i in 0..min {
            matrix.storage.data[matrix.shape.ravel_index(&[i, i])] = T::one();
        }
        matrix
    }

    pub fn three_dimensional_tensor(value: Vec<Vec<Vec<T>>>) -> Self {
        let height = value.len();
        let width = value[0].len();
        let depth = value[0][0].len();

        for (i, row) in value.iter().enumerate() {
            assert_eq!(row.len(), width);
            for (j, col) in row.iter().enumerate() {
                assert_eq!(col.len(), depth);
            }
        }
        let data_1 : Vec<Vec<T>> = value.into_iter().flatten().collect();
        let data : Vec<T> = data_1.into_iter().flatten().collect();

        Tensor {
            shape: TensorShape::new(vec![height, width, depth]),
            storage: TensorStorage { data },
        }
    }

    pub fn check_is_square(&self) -> bool {
        assert_eq!(self.shape.shape.len(), 2);
        self.shape.shape[0] == self.shape.shape[1]
    }
}
impl<T> Tensor<T> where T: Clone + Zeroable + std::fmt::Display {
    pub fn tensor_to_string(tensor: Tensor<T>) -> std::string::String {
        match tensor.shape.shape[..] {
            [] => {
                tensor.storage.index(0).to_string()
            },
            [n] => {
                let mut stringer: String = tensor.storage.data.iter().map(|x| format!(", {x}")).collect();
                stringer.push_str("]");
                stringer.replace_range(0..2, "["); // maybe there is a better way to do this
                stringer
            },
            [1, n] => {
                let mut stringer: String = tensor.storage.data.iter().map(|x| format!(", {x}")).collect();
                stringer.push_str("]");
                stringer.replace_range(0..2, "["); // maybe there is a better way to do this
                stringer
            },
            [n, 1] => {
                let mut stringer : String = String::from("[");
                for i in 0..n {
                    let index = &[0, i];
                    let current_val = tensor.index(index).clone();
                    stringer.push_str(&*current_val.to_string());
                    println!("{}", current_val);
                    if i != n-1 {
                        stringer.push_str(",");
                        stringer.push_str("\n");

                    }


                }
                stringer.push_str("]");
                stringer
                /*
                let mut stringer: String = tensor.storage.data.iter().map(|x| format!(", {x}")).collect();
                stringer.push_str("]");
                stringer.replace_range(0..2, "["); // maybe there is a better way to do this
                stringer
                 */
            },
            [n1, n2] => {
                let mut stringer : String = String::from("[");
                for i in 0..n1 {
                    stringer.push_str("[");
                    for j in 0..n2 {
                        let index = &[i, j];
                        let current_val = tensor.index(index).clone();
                        stringer.push_str(&*current_val.to_string());
                        if j != n2-1 {
                            stringer.push_str(",");
                        }
                    }
                    stringer.push_str("]");
                    if i != n1-1 {
                        stringer.push_str(",");
                    }
                }
                stringer.push_str("]");
                stringer
            },
            [n1, n2, n3] => {
                let mut stringer : String = String::from("[");
                for i in 0..n1 {
                    stringer.push_str("\n[");
                    for j in 0..n2 {
                        stringer.push_str("\n \t[");
                        for k in 0..n3 {
                            let index = &[i, j, k];
                            let current_val = tensor.index(index).clone();
                            stringer.push_str(&*current_val.to_string());
                            if k != n3-1 {
                                stringer.push_str(",");
                            }
                        }
                        stringer.push_str("]");
                        if j != n2-1 {
                            stringer.push_str(",");
                        }

                    }
                    stringer.push_str("\n]");
                    if i != n1-1 {
                        stringer.push_str(",");
                    }
                }
                stringer.push_str("\n]");
                stringer
            },
            _ => format!("tensor with shape {:?}", tensor.shape.shape)
        }
    }
}
// for implementations
impl<T> Tensor<T>
where
    T: Clone + Zeroable,
    for<'a> &'a T: Add<&'a T, Output = T> {
    pub fn matrix_add(&self, other: &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        assert_eq!(self.shape.shape.len(), other.shape.shape.len());
        assert_eq!(self.shape.shape[1], other.shape.shape[1]); // sanity check for them both being matrices, and that column match row
        assert_eq!(self.shape.shape[0], other.shape.shape[0]);

        self.broadcast_op(other, &[(0,0), (1,1)], |a,b| a + b)
    }
    pub fn add_row_vector_from_matrix(mut self, other : &Tensor<T>, index : usize) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2); // sanity check for having a matrix
        assert_eq!(self.shape.shape[1], other.shape.shape[1]); // need them to have the same length of a row (same amount of columns)
        assert_eq!(other.shape.shape.len(), 2); // need the other to be a vector n,1
        assert_eq!(other.shape.shape[0], 1);

        let vector_self = self.get_row_in_matrix(index);
        let vector_to_overide = vector_self.matrix_add(other);
        self.override_row_in_matrix(&vector_to_overide, index)
    }
    pub fn add_column_vector_from_matrix(mut self, other : &Tensor<T>, index : usize) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2); // sanity check for having a matrix
        assert_eq!(self.shape.shape[0], other.shape.shape[0]); // need them to have the same length of a column (same amount of rows)
        assert_eq!(other.shape.shape.len(), 2); // need the other to be a vector 1,n
        assert_eq!(other.shape.shape[1], 1);

        let vector_self = self.get_column_in_matrix(index);
        let vector_to_overide = vector_self.matrix_add(other);
        self.override_column_in_matrix(&vector_to_overide, index)
    }
    pub fn add_scalar_tensor_with_matrix(mut self, other : &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        assert_eq!(other.shape.shape, []);

        self.map(|a| a + &other.storage[0])
    }
    pub fn add_scalar_with_matrix(mut self, other : T) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        self.map(|a| a + &other)
    }
    pub fn trace(mut self) -> T {
        assert_eq!(self.shape.shape.len(), 2); // sanity check for having a matrix
        let rows = self.shape.shape[0];
        let cols = self.shape.shape[1];

        let index = std::cmp::min(rows, cols);

        let mut res = T::zero();
        for i in 0..index {
            res = &res + &self.storage[self.shape.ravel_index(&[i, i])]
        }
        res
    }
    pub fn sum_of_tensor(&self) -> T {
        let dimensions = self.shape.shape.len();
        ((0..dimensions-1).rev().fold(
            self.reduce(dimensions - 1, |a, b| a + b),
            |acc, i| acc.reduce(i, |a, b| a + b))).storage.data[0].clone()
    }

}
impl<T> Tensor<T>
where
    T: Clone + Zeroable,
    for<'a> &'a T: Sub<&'a T, Output = T> {
    pub fn matrix_sub(&self, other: &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        assert_eq!(self.shape.shape.len(), other.shape.shape.len());
        assert_eq!(self.shape.shape[1], other.shape.shape[1]); // sanity check for them both being matrices, and that column match row
        assert_eq!(self.shape.shape[0], other.shape.shape[0]);

        self.broadcast_op(other, &[(0,0), (1,1)], |a,b| a - b)
    }
    pub fn subtract_row_vector_from_matrix(mut self, other : &Tensor<T>, index : usize) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2); // sanity check for having a matrix
        assert_eq!(self.shape.shape[1], other.shape.shape[1]); // need them to have the same length of a row (same amount of columns)
        assert_eq!(other.shape.shape.len(), 2); // need the other to be a vector n,1
        assert_eq!(other.shape.shape[0], 1);

        let vector_self = self.get_row_in_matrix(index);
        let vector_to_overide = vector_self.matrix_sub(other);
        self.override_row_in_matrix(&vector_to_overide, index)
    }
    pub fn subtract_column_vector_from_matrix(mut self, other : &Tensor<T>, index : usize) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2); // sanity check for having a matrix
        assert_eq!(self.shape.shape[0], other.shape.shape[0]); // need them to have the same length of a column (same amount of rows)
        assert_eq!(other.shape.shape.len(), 2); // need the other to be a vector 1,n
        assert_eq!(other.shape.shape[1], 1);

        let vector_self = self.get_column_in_matrix(index);
        let vector_to_overide = vector_self.matrix_sub(other);
        self.override_column_in_matrix(&vector_to_overide, index)
    }
    pub fn sub_scalar_tensor_with_matrix(mut self, other : &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        assert_eq!(other.shape.shape, []);

        self.map(|a| a - &other.storage[0])
    }
    pub fn sub_scalar_with_matrix(mut self, other : T) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        self.map(|a| a - &other)
    }
}
impl<T> Tensor<T>
where
    T: Clone + Zeroable,
    for<'a> &'a T: Mul<&'a T, Output = T> {
    pub fn matrix_element_wise_mult(&self, other: &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        assert_eq!(self.shape.shape.len(), other.shape.shape.len());
        assert_eq!(self.shape.shape[1], other.shape.shape[1]); // sanity check for them both being matrices, and that column match row
        assert_eq!(self.shape.shape[0], other.shape.shape[0]);

        self.broadcast_op(other, &[(0,0), (1,1)], |a,b| a * b)
    }
    pub fn multiply_scalar_tensor_with_matrix(mut self, other : &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        assert_eq!(other.shape.shape, []);

        self.map(|a| a * &other.storage[0])
    }
    pub fn multiply_scalar_with_matrix(mut self, other : T) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        self.map(|a| a * &other)
    }
}
impl<T> Tensor<T>
where
    T: Clone + Zeroable,
    for<'a> &'a T: Div<&'a T, Output = T> {
    pub fn matrix_element_wise_division(&self, other: &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        assert_eq!(self.shape.shape.len(), other.shape.shape.len());
        assert_eq!(self.shape.shape[1], other.shape.shape[1]); // sanity check for them both being matrices, and that column match row
        assert_eq!(self.shape.shape[0], other.shape.shape[0]);

        self.broadcast_op(other, &[(0,0), (1,1)], |a,b| a / b)
    }
    pub fn divide_scalar_tensor_with_matrix(mut self, other : &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        assert_eq!(other.shape.shape, []);

        self.map(|a| a / &other.storage[0])
    }
    pub fn divide_scalar_with_matrix(mut self, other : T) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        self.map(|a| a / &other)
    }
}
impl<T> Tensor<T>
where
    T: Clone + Zeroable,
    for<'a> &'a T: Mul<&'a T, Output = T>, for<'a> &'a T: Add<&'a T, Output = T> { // this tells us that the primitive types that can do the matrix mul, it says that for any lifetime 'a, a reference &'a T can be multiplied by another reference and the output will be a T that the mul operation can control
    pub fn matrix_mul(&self, other: &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        assert_eq!(self.shape.shape.len(), other.shape.shape.len());
        assert_eq!(self.shape.shape[1], other.shape.shape[0]); // sanity check for them both being matrices, and that column match row

        let tensor_with_products = self.broadcast_op(other, &[(1,0)], |a,b| a  * b); // this makes a [r1, c1/r2, c2], so a tensor, that is the products A[i,j] * B[j,i]
        let matrix_mul = tensor_with_products.reduce(1, |a, b| a+b); // sums the last dimensions

        matrix_mul
    }
    pub fn inner_product(&self, other: &Tensor<T>) -> T {
        match self.shape.shape[..] {
            [1, n1] => {
                match other.shape.shape[..] {
                    [1, n] => {
                        assert_eq!(n1, n);
                        let value = self.matrix_mul(&other.transpose());
                        value.storage.data[0].clone()
                    },
                    [n, 1] => {
                        assert_eq!(n1, n);
                        let value = self.matrix_mul(other);
                        value.storage.data[0].clone()
                    }
                    _ => {
                        panic!("illegal shape of vector")
                    }
                }
            }
            [n1, 1] => {
                match other.shape.shape[..] {
                    [1, n] => {
                        assert_eq!(n1, n);
                        let value = self.transpose().matrix_mul(&other.transpose());
                        value.storage.data[0].clone()
                    },
                    [n, 1] => {
                        assert_eq!(n1, n);
                        let value = self.transpose().matrix_mul(other);
                        value.storage.data[0].clone()
                    }
                    _ => {
                        panic!("illegal shape of vector")
                    }
                }
            }
            _ => {
                panic!("illegal shape of vector")
            }
        }



    }
}
impl<T> Tensor<T>
where
    T: Clone + Zeroable+ Sqrt,
    for<'a> &'a T: Mul<&'a T, Output = T>, for<'a> &'a T: Add<&'a T, Output = T>, for<'a> &'a T: Sub<&'a T, Output = T>
{
    pub fn eucledian_distance_row(&self, other: &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        assert_eq!(self.shape.shape.len(), other.shape.shape.len());
        assert_eq!(self.shape.shape[0], 1);
        assert_eq!(self.shape.shape[0], other.shape.shape[0]);
        assert_eq!(self.shape.shape[1], other.shape.shape[1]);

        (self.matrix_sub(other)).vector_norm()
    }
    pub fn eucledian_distance_col(&self, other: &Tensor<T>) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        assert_eq!(self.shape.shape.len(), other.shape.shape.len());
        assert_eq!(self.shape.shape[1], 1);
        assert_eq!(self.shape.shape[0], other.shape.shape[0]);
        assert_eq!(self.shape.shape[1], other.shape.shape[1]);

        (self.matrix_sub(other)).vector_norm()
    }
}

impl<T> Tensor<T>
where
    T: Clone + Zeroable + Sqrt,
    for<'a> &'a T: Mul<&'a T, Output = T>, for<'a> &'a T: Add<&'a T, Output = T> {

    pub fn vector_norm(&self) -> Tensor<T> {
        let axis = match self.shape.shape[..] {
            [1, _] => 1,
            [_, 1] => 0,
            _ => panic!("illegal tensor shape {:?}", self.shape.shape),
        };
        let value = self.map(|a| a * a)
            .reduce(axis, |a, b| a + b)
            .map(|a| a.sqrt());

        Tensor {
            shape: TensorShape::new(vec![]), // it is supposed to have 0 dimensions
            storage: TensorStorage { data: vec![value.storage.index(0).clone()] },
        }
    }
}

impl<T> Tensor<T>
where T: Clone + Zeroable,
      for<'a> &'a T: PartialEq<&'a T>
{
    pub fn check_tensor_equivalence(&self, other : &Tensor<T>) -> bool {
       if self.shape.shape != other.shape.shape {
           return false;
       }
        ((self.broadcast_op(other, &[(0,0), (1,1)], |a,b| a == b))
            .reduce(1, |a, b| *a && *b)).reduce(0, |a, b| *a && *b).storage[0]
    }
    pub fn check_symmetric_matrix(&self) -> bool {
        assert_eq!(self.shape.shape.len(), 2);
        self.check_tensor_equivalence(&self.transpose())
    }

    pub fn check_is_vector(&self) -> bool {
        match self.shape.shape[..] {
            [_] => true,
            [_, 1] => true,
            [1, _] => true,
            _ => false,
        }
    }
}
impl<T> Tensor<T>
where T: Clone + Zeroable + Sqrt + std::cmp::PartialOrd + std::ops::SubAssign<T>,
    for <'a> &'a T: Add<&'a T, Output = T>, for <'a> &'a T: Sub<&'a T, Output = T>, for<'a> &'a T: Mul<&'a T, Output = T>,
      for<'a> &'a T: PartialEq<&'a T>, for <'a> &'a T: Div<&'a T, Output = T> {
    fn cholesky_upper(&self) -> Option<Tensor<T>> {
        let rows = self.shape.shape[0];
        let cols = self.shape.shape[0];
        let mut A = self.clone();
        let mut L = Self::zeros(vec![rows, cols]);
        for k in 0..rows {
            if !(A.storage[A.shape.ravel_index(&[k, k])] > T::zero()) {
                return None;
            }
            L.storage[L.shape.ravel_index(&[k, k])] = T::sqrt(&A.storage[A.shape.ravel_index(&[k, k])]);
            for i in (k+1)..rows {
                L.storage[L.shape.ravel_index(&[i, k])] =
                    &A.storage[A.shape.ravel_index(&[i, k])] / &L.storage[L.shape.ravel_index(&[k, k])]
            }
            for i in (k+1)..rows{
                for j in (k+1)..rows{
                    A.storage[L.shape.ravel_index(&[i, j])] -=
                        &L.storage[L.shape.ravel_index(&[i, k])] * &L.storage[L.shape.ravel_index(&[j, k])];
                }
            }
        }
        Some (L)
    }

    pub fn cholesky_decomp(&self) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        assert!(self.check_symmetric_matrix());
        match self.cholesky_upper() {
            None => panic!("cannot decompose"),
            Some(v) => v
        }
    }
    
    pub fn check_positive_definite(&self) -> bool {
        match self.cholesky_upper() {
            None => false,
            Some (_) => true
        }
    }
}

impl<T> Tensor<T> where T: Clone + Zeroable {
    pub fn transpose(&self) -> Tensor<T> {
        self.permute(&[1, 0])
    }
    pub fn get_row_in_matrix(&self, index : usize) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        self.slice_mut(0, index..=index) // slice doesnt update the storage
    }
    pub fn get_row_in_matrix_to_column(&self, row_index : usize, col_index : usize) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        let new = self.get_row_in_matrix(row_index);
        let new_storage = new.storage.data[0..=col_index].to_vec();

        Tensor {
            shape: TensorShape::new(vec![1, col_index+1]),
            storage: TensorStorage { data: new_storage },
        }
    }
    pub fn get_column_in_matrix(&self, index : usize) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        self.slice_mut(1, index..=index)
    }
    pub fn get_column_in_matrix_to_column(&self, col_index : usize, row_index : usize) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        let new = self.get_column_in_matrix(col_index);
        let new_storage = new.storage.data[0..=row_index].to_vec();
        Tensor {
            shape: TensorShape::new(vec![row_index+1, 1]),
            storage: TensorStorage { data: new_storage },
        }
    }

    pub fn override_row_in_matrix(mut self, other : &Tensor<T>, index : usize) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2); // sanity check for having a matrix
        assert_eq!(self.shape.shape[1], other.shape.shape[1]); // need them to have the same length of a row (same amount of columns)
        assert_eq!(other.shape.shape.len(), 2); // need the other to be a vector n,1
        assert_eq!(other.shape.shape[0], 1);


        let n = self.shape.shape[1];
        let start = index * n;
        self.storage.data[start..start + n].clone_from_slice(&other.storage.data[..n]);
        self
    }
    pub fn override_column_in_matrix(mut self, other : &Tensor<T>, index : usize) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2); // sanity check for having a matrix
        assert_eq!(self.shape.shape[0], other.shape.shape[0]); // need them to have the same length of a column (same amount of rows)
        assert_eq!(other.shape.shape.len(), 2); // need the other to be a vector 1,n
        assert_eq!(other.shape.shape[1], 1);

        let shape = &self.shape.shape;

        let mut j = 0usize;
        for i in (index..(shape[0]*shape[1]+index)).step_by(shape[1]) {
            self.storage.data[i].clone_from(&other.storage.data[j]);
            j += 1;
        }
        self
    }
}
impl<T> Tensor<T>
where T: Clone + Zeroable + Exp
{
    pub fn exp_tensor(&self) -> Tensor<T> {
        self.map(|a| a.exp())
    }
}
impl<T> Tensor<T>
where T: Clone + Zeroable + Exp, for<'a> &'a T: Add<&'a T, Output = T>,for<'a> &'a T: PartialEq<&'a T>,
      for <'a> &'a T: Div<&'a T, Output = T> {

    pub fn softmax_vector(&self) -> Tensor<T> {
        assert!(self.check_is_vector());
        let exp_tensor = self.exp_tensor();
        let denom = exp_tensor.sum_of_tensor();
        exp_tensor.divide_scalar_with_matrix(denom)
    }
}

impl<T> Tensor<T>
where T: Clone + Zeroable + Exp, for<'a> &'a T: Add<&'a T, Output = T>,
      for <'a> &'a T: Div<&'a T, Output = T> {
    pub fn softmax_row(&self) -> Tensor<T> {
        assert_eq!(self.shape.shape.len(), 2);
        let exp_tensor = self.exp_tensor();
        let denoms = exp_tensor.reduce(1, |a, b| a+b);
        exp_tensor.broadcast_op(&denoms, &[(0, 0)], |a, b| a / b)
    }
    pub fn softmax_col(&self) -> Tensor<T> {
        let exp_tensor = self.exp_tensor();
        let denoms = exp_tensor.reduce(0, |a, b| a+b);
        exp_tensor.broadcast_op(&denoms, &[(1,0)], |a, b| a / b)
    }
}
impl<T> Tensor<T>
where T: Clone + Zeroable + Exp, for<'a> &'a T: Add<&'a T, Output = T>,for<'a> &'a T: PartialEq<&'a T>,
      for <'a> &'a T: Mul<&'a T, Output = T> {
    pub fn check_if_ortogonal_matrix(&self) -> bool {
        match self.shape.shape[..] {
            [n1, n2] => {
                let transpose_equal_transpose = (self.matrix_mul(&self.transpose())).check_tensor_equivalence(&self.transpose().matrix_mul(&self));
                let ident = (self.matrix_mul(&self.transpose())).check_tensor_equivalence(&Self::identity_matrix(&*self.shape.shape));
                ident && transpose_equal_transpose
            }
            _ => {
                panic!("Has to be matrix or vector to be orthogonal")
            }
        }
    }
    pub fn check_if_ortogonal_vector(&self, other : &Tensor<T>) -> bool {
        match self.shape.shape[..] {
            [1, n] => {
                &(self.inner_product(other)) == &T::zero()
            }
            [n, 1] => {
                &(self.inner_product(other)) == &T::zero()
            }
            _ => {
                panic!("Has to be a vector")
            }
        }
    }
}

impl<T> Tensor<T>
where T: Clone + Zeroable + Minimum {
    pub fn min(&self, other : &Tensor<T>) -> Tensor<T> {
        let dims = self.shape.shape.len();
        assert_eq!(dims, other.shape.shape.len(), "min needs tensors with the same number of axes");
        let pairs: Vec<(usize, usize)> = (0..dims).map(|i| (i, i)).collect();
        self.broadcast_op(other, &pairs, |a, b| T::minimum(a, b))
    }
}
impl<T> Tensor<T>
where T: Clone + Zeroable + Maximum {
    pub fn max(&self, other : &Tensor<T>) -> Tensor<T> {
        let dims = self.shape.shape.len();
        assert_eq!(dims, other.shape.shape.len(), "min needs tensors with the same number of axes");
        let pairs: Vec<(usize, usize)> = (0..dims).map(|i| (i, i)).collect();
        self.broadcast_op(other, &pairs, |a, b| T::maximum(a, b))
    }
    pub fn relu(&self) -> Tensor<T> {
        self.map(|a| T::maximum(a, &T::zero()))
    }
}

impl<T> Tensor<T>
// it has copy to make the algorithm a lot simpler
where T: Clone + Zeroable+Copy, for<'a> &'a T: Add<&'a T, Output = T>, for<'a> &'a T: Sub<&'a T, Output = T>,for<'a> &'a T: Mul<&'a T, Output = T>,
      for<'a> &'a T: Div<&'a T, Output = T>
{
    pub fn LU(self) -> (Tensor<T>, Tensor<T>) {
        assert!(&self.check_is_square());
        assert_eq!(self.shape.shape.len(), 2);

        let dim = self.shape.shape[0].clone();

        let mut L = Self::identity_matrix(&self.shape.shape);
        let mut U = Self::zeros(self.shape.shape.clone());

        for k in 0..dim {
            // first we need to look at row k of U
            for j in k..dim {
                let subst = if k == 0 {
                    T::zero()
                } else {
                    let small_l = L.get_row_in_matrix_to_column(k, k - 1);
                    let small_u = U.get_column_in_matrix_to_column(j, k - 1);
                    small_l.inner_product(&small_u)
                };
                U.storage.data[U.shape.ravel_index(&[k, j])] = &self.storage.data[self.shape.ravel_index(&[k, j])] - &subst;
            }
            for i in (k + 1)..dim {
                let subst = if k == 0 {
                    T::zero()
                } else {
                    let small_l = L.get_row_in_matrix_to_column(i, k - 1);
                    let small_u = U.get_column_in_matrix_to_column(k, k - 1);
                    small_l.inner_product(&small_u)
                };
                L.storage.data[L.shape.ravel_index(&[i, k])] =
                    &(&self.storage.data[self.shape.ravel_index(&[i, k])] - &subst) / &U.storage.data[U.shape.ravel_index(&[k, k])];
            }
        }
        (L, U)
    }
}