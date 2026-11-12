mod math_ops_test {
    use RustTorch::tensor::tensor_structure::*;

    #[test]
    fn test_matrix_mul(){
        let matrix_a = Tensor::tensor_matrix(vec![vec![1,2],vec![3,4]]);
        let matrix_b = Tensor::tensor_matrix(vec![vec![1,2],vec![3,4]]);
        /* we have a matrix
            [[1, 2]
             [3, 4]]
         and another:
             [[1, 2]
             [3, 4]]
         We should end with:
         [[7, 10]
          [15, 22]]
         */
        
        let matrix_c = matrix_a.matrix_mul(&matrix_b);
        let stringer : String = "[[7,10],[15,22]]".to_string();

        assert_eq!(Tensor::tensor_to_string(matrix_c), stringer);
    }
}