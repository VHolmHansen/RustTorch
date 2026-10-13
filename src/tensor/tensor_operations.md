# Operations
### Permute
Permute is a view operation typically it is used with images. When we have images it is typically stored in two ways: 
- chw, channels (colors), heights and width
- hwc, heights, width and channels (colors)

When permuting a tensor we want to permute both the shape and also the stride elements from ```TensorShape```. If we do that, then when we want to compute an index, we will get the same linear index.
This is because when we add a permutation to both the shape and stride, its the same as adding the permutation to just the index. 

### Merge

