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
    #[test]
    fn test_matrix_tranpose(){
        let a: Vec<Vec<f64>> = vec![ // this is an orthogonal matrix, so A^TA = I
                                     vec![1.0, 1.0],
                                     vec![0.0,  1.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let AT = A.transpose();
        let stringer = Tensor::tensor_to_string(AT);
        let stringer_i = "[[1,0],[1,1]]".to_string();
        assert_eq!(stringer, stringer_i)
    }

    #[test]
    fn test_matrix_transpose_and_mul(){
        let a: Vec<Vec<f64>> = vec![ // this is an orthogonal matrix, so A^TA = I
            vec![0.6, -0.8],
            vec![0.8,  0.6],
        ];
        let A = Tensor::tensor_matrix(a);
        let I = (A.transpose()).matrix_mul(&A);

        let stringer = Tensor::tensor_to_string(I);
        let stringer_i = "[[1,0],[0,1]]".to_string();
        assert_eq!(stringer, stringer_i)
    }

    #[test]
    fn test_inner_product(){
        let a : Vec<f64> = vec![1.0, 2.0, 3.0];
        let A = Tensor::tensor_vector(a);
        let A_T = A.transpose();

        let value = A.inner_product(&A_T);
        let stringer = Tensor::tensor_to_string(value);

        assert_eq!(stringer, "14".to_string())
    }

    #[test]
    fn test_vector_norm(){
        let a : Vec<f64> = vec![4.0, 3.0,];
        let A = Tensor::tensor_vector(a);
        let norm = A.vector_norm();

        let stringer = Tensor::tensor_to_string(norm);
        assert_eq!(stringer, "5".to_string());
    }
}