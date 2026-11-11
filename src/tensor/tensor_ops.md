## Element operations
### Map
Map takes some function and applies it to every value that is in the tensor, more conrecretely:
- Takes a closure ````f : Fn(&T) -> U ````, this is a closure that receives a reference of one element and returns the new value. The output of this function can differ from the input even in type:
Example:
```
let m = Tensor::tensor_matrix(vec![vec![-1.0, 2.0], vec![3.0, -4.0]]);

let doubled = m.map(|x| x * 2.0);      // [[-2, 4], [6, -8]]
let relu    = m.map(|x| x.max(0.0));   // [[0, 2], [3, 0]]
let mask    = m.map(|x| *x > 0.0);     // Tensor<bool> (if bool: Zeroable)
```
An important caveat is that the closure gets ````&T````, so it gets the reference, rust in some cases has the dereferencing implemented, and in other cases dereferencing is needed. For example for f64, there is no need to dereference. 
### Reduce
Here we want to collapse one dimension, by combining all elements along it into a single value. this is for example sum, min, max or product along one axis. 
Arguments:
- ``dim : usize`` this is the dimensions that is to be collapsed, were we start counting from 0. This needs to be less than the number of dimensions. 
- ``f : Fn(&T, &T) -> T`` a function that combines the running result with the next element. The first element along dim, becomes the accumulator, so we can see it as: ``acc = f(&acc, &next)`` which is applied left to right. This makes it such that a sum wouldnt need 0 as input.

Examples:
```
let m = Tensor::tensor_matrix(vec![
    vec![1.0, 2.0, 3.0],
    vec![4.0, 5.0, 6.0],
]); // shape [2, 3]

let row_sums = m.reduce(1, |a, b| a + b);      // [2]: [6, 15]
let col_sums = m.reduce(0, |a, b| a + b);      // [3]: [5, 7, 9]
let row_max  = m.reduce(1, |a, b| a.max(*b));  // [2]: [3, 6]
let total    = m.reduce(1, |a, b| a + b)
                .reduce(0, |a, b| a + b);      // []: 21
```
A dimension of 0 panics, so we cannot do it to scalars. 

### Broadcast_op
Here we want to combine two tensors, element by element, this is for example for add multiply or compare. THis should work even when their shapes differ. Here we state which dimension of self, that matches which dimension of the other. Then the function applies some operations element-wise. This can together with reduce create matrix multiplication. 
Arguments:
- ``other : &Tensor<T2>`` the second tensor, the one where we want to do operations with self.
- ```corresponding_dimensions : &[(usize,usize)]``` this is a list of pairs of ```(self_dim, other_dim)```, where the meaning is that those two dimensions should line up. 
- ```f : Fn(&T, &T2) -> U``` what we should do with each pair of elements
Examples:
````
let m = Tensor::tensor_matrix(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]); // [2, 3]

// Same shape, element-wise: pair every dim with itself
let sum = m.broadcast_op(&m, &[(0, 0), (1, 1)], |a, b| a + b);
// [2, 3]: [[2, 4, 6], [8, 10, 12]]

// One value per column: m's dim 1 lines up with the vector's dim 0
let bias = Tensor::tensor_vector(vec![10.0, 20.0, 30.0]); // [3]
let shifted = m.broadcast_op(&bias, &[(1, 0)], |a, b| a + b);
// [2, 3]: [[11, 22, 33], [14, 25, 36]]

// One value per row: pair m's dim 0 instead
let per_row = Tensor::tensor_vector(vec![100.0, 200.0]); // [2]
let shifted_rows = m.broadcast_op(&per_row, &[(0, 0)], |a, b| a + b);
// [2, 3]: [[101, 102, 103], [204, 205, 206]]

// Outer product: no pairs, so b's dim is appended
let a = Tensor::tensor_vector(vec![1.0, 2.0, 3.0]); // [3]
let b = Tensor::tensor_vector(vec![10.0, 20.0]);    // [2]
let outer = a.broadcast_op(&b, &[], |x, y| x * y);
// [3, 2]: [[10, 20], [20, 40], [30, 60]]
````
The resulting shape, will be all of selfs dimensions in order, then the paried dimension which takes the larger size, and then the rest of others unpaired dimensions. So in practice say if input where two matrices $[5,4]$ and $[4,6]$ the output would be $[5,4,6]$.
## View operations
### permute
This function reorders dimensions, this could for example be used for matrix transposing here simply calling it with ```&[1,0]``` will tranpose it. 
Arguments:
- ```permuted_indices &[usize]``` which indicies are to be permuted, where entry i is the old dimension that becomes the new dimension i.
```
// t has shape [2, 3, 4]
let p = t.permute(&[2, 0, 1]);   // [4, 2, 3], p[a, b, c] == t[b, c, a]

let m_t = m.permute(&[1, 0]);    // [2, 3] -> [3, 2], m_t[j, i] == m[i, j]
```
A few problems:
- A list that is too short silently drops dimensions
- A repeated index duplicates a dimension
- An $index \geq ndim$ panics

### Merge
We want to flatten the tensor, where we flatten a run of neighbouring dimensions into a single, say for example we have dimensions $[2,3,4]$ then we could merge 1-2 so we would get $[2,12]$. This could be used to for example flatten an image into a vector. turning a tensor $[batch, h, w]$ into a matrix where each batch, of batches of vectors. The resulting new dimension is a product of the priveous. 
Arguments:
- ```dim_range : RangeInclusive<usize``` gives the first and last dimensions to merge, we write something like ```1..=2``` or ```1..3```. 
```
// t has shape [2, 3, 4]
t.merge(1..=2);   // [2, 12]
t.merge(0..=1);   // [6, 4]
t.merge(0..=2);   // [24]  (flatten)
```
### Split
This is opposite of merge, where it takes one dimenion and want to split it into several, like having a dimension that is $[12]$ and turning it into $[3,4]$. This can be used to make vectors into matrices, dividing a feature dimension into groups, like for multiple dimension heads. 

Arguments:
- ```dim : usize``` the dimension we want to split on
- ````shape: &[usize]```` gives the new sizes, where give the outermost first, and their product has to equal the dimension we are splitting on.
````
// v has shape [12]
v.split(0, &[3, 4]);     // [3, 4]
v.split(0, &[0, 4]);     // [3, 4]  (3 inferred)
v.split(0, &[2, 3, 2]);  // [2, 3, 2]
v.split(0, &[1, 0]);     // [1, 12] (adds a size-1 dim)

// t has shape [2, 12]
t.split(1, &[3, 4]);     // [2, 3, 4]
````
### Slice
We want to keep only a contigous block of indicies along one dimension. We use it to select some rows, crop columns or take the frist n timestemps:

Arguments:
- ```dim : usize``` this is the dimension where we want to slice
- ````range: RangeInclusive<usize>```` gives the first and last index to keep, both included so $1..=2$ keeps indices 1 and 2. 
````
// t has shape [4, 5]
t.slice(0, 1..=2);                    // [2, 5]  rows 1 and 2
t.slice(1, 0..=0);                    // [4, 1]  first column
t.slice(0, 0..=1).slice(1, 0..=2);    // [2, 3]  top-left block
````
### Skip
We want to keep every element based on some step, so each step'th element along one dimension. This is used for doing some sampling, can be combinded with slice, to give a any start/end/step selection. 

Arguments:
- ````dim:usize```` the dimension to step through
- ````step:usize```` the step values, so this is how far we step, if this is 1, we do nothing.
````
// v = [0, 1, 2, 3, 4], shape [5]
v.skip(0, 2);   // [3]: 0, 2, 4
v.skip(0, 3);   // [2]: 0, 3

// t has shape [4, 5]
t.skip(0, 2);   // [2, 5]  rows 0 and 2
t.skip(1, 2);   // [4, 3]  columns 0, 2, 4
````