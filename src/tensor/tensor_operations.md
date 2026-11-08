# Operations
## Permute
Permute is a view operation typically it is used with images. When we have images it is typically stored in two ways: 
- chw, channels (colors), heights and width
- hwc, heights, width and channels (colors)

When permuting a tensor we want to permute both the shape and also the stride elements from ```TensorShape```. If we do that, then when we want to compute an index, we will get the same linear index.
This is because when we add a permutation to both the shape and stride, its the same as adding the permutation to just the index. 

## Merge
The idea is to merge dimensions, so you might have som depth, length and width, like a tensor object. You can then turn it into a matrix by combining the length and width. It is more or less a form of flatten. It could also be viewed as converting a image to a vector. To do it the main thing we actually want to change are the dimensions. We have that the tensor object, keeps everything as simply just a vector, it is just a question of access. Lets say we have a tensor:
$$
\begin{bmatrix} 3 & 4 & 5 \end{bmatrix}
$$
Then this can simply be changed to a matrix by changing the dimensions to be:
$$
\begin{bmatrix} 3 & 4 \cdot 5 \end{bmatrix} = \begin{bmatrix} 3 & 20 \end{bmatrix}
$$
There is of course also needed to be made changes to the stride values. 

## Split
Here we want to split one dimension into multiple dimensions. This is in a way the opposite of the above operation. If we say that we have a tensor:
$$
\begin{bmatrix} 3 & 20 \end{bmatrix}
$$
Where we want to split the last dimension into 5's, then we would get:
$$
\begin{bmatrix} 3 & 4 & 5 \end{bmatrix}
$$
So here we also need to recompute the strides. 
### Reshape
Normally these implementations, have a version of Reshape but every reshape operation kan be done as some combination of merge and split. 

Say we wanted to reshape:
$$
\begin{bmatrix} 2 & 3 & 4 & 5 \end{bmatrix}
$$
And we want it reshaped to:
$$
\begin{bmatrix} 6 & 20 \end{bmatrix}
$$
This can be done simply with merge, by just merging twice. 

If we wanted to do the opposite i.e. reshape:
$$
\begin{bmatrix} 6 & 20 \end{bmatrix}
$$
To:
$$
\begin{bmatrix} 2 & 3 & 4 & 5 \end{bmatrix}
$$
This can simply be done with two splits. 

If we wanted to reshape:
$$
\begin{bmatrix} 6 & 20 \end{bmatrix}
$$
To:
$$
\begin{bmatrix} 2 & 36 \end{bmatrix}
$$
This is done by doing a split of the second dimension, and the merging.

If we wanted to reshape:
$$
\begin{bmatrix} 6 & 8 \end{bmatrix}
$$
To:
$$
\begin{bmatrix} 4 & 12 \end{bmatrix}
$$
This is done by doing a merge and then a split.

Now when actually doing this, we are sometimes needed to do these calculations ourselves like defining what the splits are or what the merge is. But the point of this is that in practice we can do all reshapes with simply splits and merges. 

## Slice
Slicing is the idea of taking a sub tensor. Typically we see this as:
```
T[:, :4, 2:10, :]
```
Often we define when starting at a slice as ```2:```. 
## Skip
Skip is correlated with slicing. The difference here is that while we want to slice to a point as in ```2:```. Now what we also wants to do is ```:2``` which is skipping up until that point. This is done similarly to slicing. 

### Map
Here we want to apply something to each value of a tensor, the function therefore takes a scalar and returns a scalar.
````
data: self.data.iter().map(f).collect()
````
Here the function f is the scalar $\to$ scalar. A cool thing about the implementation:
````
fn map<F, U : Zeroable>(&self, f: F) -> Tensor<U>
````
It doesnt have to return objects of the same type, or it has to return a tensor, but it could take floats and return intgers.

### Reduce
This function wants to combine over subtensors in an axis using a associative function. It could for example be summing over an axis of a matrix, or summing a vector. So for example we could have a tensor that is:
$$
[b, h, w, c]
$$
This we would like to turn into:
$$
[b, w, c]
$$
So we would want for each entry to do a $f(Tensor) \to Scalar$
Usually this function should be binary associative so it can be done in parallel. 

### Broadcast
This operation works on multiple tensors, it applies a binary scalar function elementwise over a given set of corresponding dimensions. This helps with doing matrix multiplication or addition. 
The idea is that if we have T1 of shape $[b,h,w,c]$ and a T1 with shape $[c]$ then we shold be able to do:
```
Output[i, j, k, l] = func(T1[i, j, k, l], T2[l])
```
