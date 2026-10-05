# Tensor object
The idea behind a tensor object is that we can represent:
- Scalars: $1 \times 1 \times 1$ tensors
- Vectors: $n \times 1 \times 1$ tensors
- Matrices: $n \times d \times 1$ tensors
- Tensors: $n \times d \times k$ tensors

## Indexing
An obvious problem with this is the accessing of the elements. Usually the way they are stored is say you have matrix:
$$
\begin{bmatrix} a_{11} & a_{12} & a_{13} \\ a_{21} & a_{22} & a_{23} \end{bmatrix}
$$
Then these elements are actually stored as:
$$
\begin{bmatrix} a_{11} & a_{12} & a_{13} & a_{21} & a_{22} & a_{23} \end{bmatrix}
$$
So when accessing an element, we need to access on the index it would have above. That means when accessing say the third element of the second row we are actually accessing $1 \cdot 3 + 2$. So we need to multiple with 3 for each row we go down, and then add the element in that row. For tensors the multiple dimension ones, we actually need to make another stride.

### Unravel


### Ravel