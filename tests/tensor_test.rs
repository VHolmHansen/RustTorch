#[cfg(test)]
mod tensor_test {
    // testing of both the tensor_scalar, the tensor_vector and the tensor_matrix
    // testing using the string method
    use RustTorch::tensor::tensor_structure::*;
    #[test]
    fn test_scalar() {
        let scalar = Tensor::tensor_scalar(4);
        assert_eq!(Tensor::tensor_to_string(scalar), "4");

        let scalar = Tensor::tensor_scalar(12);
        assert_eq!(Tensor::tensor_to_string(scalar), "12");

        let scalar = Tensor::tensor_scalar(12.5);
        assert_eq!(Tensor::tensor_to_string(scalar), "12.5");
    }
    #[test]
    fn test_vector(){
        let vecs = vec![1, 2, 3, 4, 5];
        let vec_tensor = Tensor::tensor_vector(vecs);
        let stringer = Tensor::tensor_to_string(vec_tensor);
        assert_eq!(stringer, "[1, 2, 3, 4, 5]");

        let vecs = vec![1.2, 2.3, 3.4, 4.5, 5.6];
        let vec_tensor = Tensor::tensor_vector(vecs);
        let stringer = Tensor::tensor_to_string(vec_tensor);
        assert_eq!(stringer, "[1.2, 2.3, 3.4, 4.5, 5.6]");
    }
    #[test]
    #[should_panic]
    fn test_matrix_negative() {
        let matrix = vec![vec![1,2,3], vec![4,5]];
        Tensor::tensor_matrix(matrix);
    }
    #[test]
    fn test_matrix_legal() {
        let matrix = vec![vec![1,2,3], vec![4,5,6]];
        let matrix_tensor = Tensor::tensor_matrix(matrix);
        let stringer = Tensor::tensor_to_string(matrix_tensor);
        assert_eq!("[[1,2,3],[4,5,6]]", stringer);

        let matrix = vec![vec![1.2,2.3,3.4], vec![4.5,5.6,6.7]];
        let matrix_tensor = Tensor::tensor_matrix(matrix);
        let stringer = Tensor::tensor_to_string(matrix_tensor);
        assert_eq!("[[1.2,2.3,3.4],[4.5,5.6,6.7]]", stringer);
    }

    #[test]
    fn test_tensor_legal(){
        let tensor : Vec<Vec<Vec<i32>>> = vec![vec![vec![1,2,3],
                                                vec![4,5,6],
                                                vec![7,8,9],
                                                vec![10,11,12]],
                                            vec![vec![1,2,3],
                                                 vec![4,5,6],
                                                 vec![7,8,9],
                                                 vec![10,11,12]]
                                            ];
        let tensor_tensor = Tensor::three_dimensional_tensor(tensor);
        let string_tensor = Tensor::tensor_to_string(tensor_tensor);
        let real : String = "[
[
 	[1,2,3],
 	[4,5,6],
 	[7,8,9],
 	[10,11,12]
],
[
 	[1,2,3],
 	[4,5,6],
 	[7,8,9],
 	[10,11,12]
]
]".parse().unwrap();
        assert_eq!(string_tensor, real);
    }
    #[test]
    #[should_panic]
    fn test_tensor_illegal(){
        let tensor : Vec<Vec<Vec<i32>>> = vec![vec![vec![1,2,3],vec![4,5]]];
        let tensor_tensor = Tensor::three_dimensional_tensor(tensor);
    }
}