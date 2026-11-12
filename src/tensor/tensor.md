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
These ideas are realised in the unravel and ravel function. 

So for example say we have the tensor structure with shape $\begin{bmatrix} 2, 3, 4\end{bmatrix}$. Then this has strides:
$$
\begin{bmatrix} 12 & 4 & 1\end{bmatrix}
$$
Since when moving across the first dimension, we are moving $3 \cdot 4$ times across the other dimensions, similar to the matrix above, but just with another index. Similarly when moving along the second dimension, we are also moving along the third so we are actually moving 4 indexes.
### Ravel
When doing ravel it is:
$$
\text{sum}(\text{index}[i] \cdot \text{stride}[i])
$$
This function takes the coordinates that one, wants to access and calculates the actual index in the tensor object.
So say you wanted to move to the coordinate:
$$
\begin{bmatrix} 1 & 2 & 3\end{bmatrix}
$$
Then the index will be $1 \cdot 12 + 2 \cdot 4 + 3 \cdot 3 = 23$.
### Unravel
Unravel does the opposite of Ravel. It takes som flat index, and finds the coordinates. This using modulo the stride lengts can calculate this, say again we have 23 as the index we want to get the dimensions of.
Here we had dimensions $\begin{bmatrix} 2, 3, 4\end{bmatrix}$. So we calculate:
$$
23 \mod 4 = 3
$$
That correspond to the first coordinate, then we calculate the remaining:
$$
23 / 4 = 5
$$
Then the next coordinate:
$$
5 \mod 3 = 2
$$
Then remainder $5 / 3 = 1$, the last modulo:
$$
1 \mod 2 = 1
$$
With remainder $1 / 2 = 0$, now that we have no remainder we see that we have coordinate:
$$
\begin{bmatrix} 1, 2, 3 \end{bmatrix}
$$
### Precomputed strides
In the file there is a upgraded version, where the strides are precomputed.

### Tensor hierarchy
The tensor hierarchy is that we have 4 different tyeps of dimensions:
- 0D is called a scalar, it is a single number and its structure is simply a single value
- 1D is called a vector, it is a list of numbers and its structure is simply that a list of scalars
- 2D is called a matrix, it is a list of lists of numbers, and its structure is therefore a lsit of vectors
- 3D is called a tensor, it is a list of list of lists of numbers, and its structure is therefore a list of matrices