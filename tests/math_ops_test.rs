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

        let value = A.inner_product(&A);
        assert_eq!(14.0, 14.0)
    }

    #[test]
    fn test_vector_norm(){
        let a : Vec<f64> = vec![4.0, 3.0,];
        let A = Tensor::tensor_vector(a);
        let norm = A.vector_norm();

        let stringer = Tensor::tensor_to_string(norm);
        assert_eq!(stringer, "5".to_string());
    }

    #[test]
    fn test_matrix_add(){
        let a: Vec<Vec<f64>> = vec![
                                     vec![1.0, 1.0],
                                     vec![1.0,  1.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let sum = A.matrix_add(&A);
        let stringer = Tensor::tensor_to_string(sum);
        assert_eq!(stringer, "[[2,2],[2,2]]".to_string());
    }
    #[test]
    fn test_matrix_add2(){
        let a: Vec<Vec<f64>> = vec![
                                     vec![0.5, 1.0],
                                     vec![1.0, 1.5],
        ];
        let b: Vec<Vec<f64>> = vec![
            vec![0.5, 1.0],
            vec![1.0,  1.5],
        ];
        let A = Tensor::tensor_matrix(a);
        let sum = A.matrix_add(&Tensor::tensor_matrix(b));
        let stringer = Tensor::tensor_to_string(sum);
        assert_eq!(stringer, "[[1,2],[2,3]]".to_string());
    }
    #[test]
    fn test_matrix_sub(){
        let a: Vec<Vec<f64>> = vec![
                                     vec![0.5, 1.0],
                                     vec![1.0, 1.5],
        ];
        let b: Vec<Vec<f64>> = vec![
            vec![0.5, 1.0],
            vec![1.0,  1.5],
        ];
        let A = Tensor::tensor_matrix(a);
        let sum = A.matrix_sub(&Tensor::tensor_matrix(b));
        let stringer = Tensor::tensor_to_string(sum);
        assert_eq!(stringer, "[[0,0],[0,0]]".to_string());
    }
    #[test]
    fn test_matrix_sub2(){
        let a: Vec<Vec<f64>> = vec![
                                     vec![1.5, 3.0],
                                     vec![1.5, 2.5],
        ];
        let b: Vec<Vec<f64>> = vec![
            vec![0.5, 1.0],
            vec![1.0,  1.5],
        ];
        let A = Tensor::tensor_matrix(a);
        let sum = A.matrix_sub(&Tensor::tensor_matrix(b));
        let stringer = Tensor::tensor_to_string(sum);
        assert_eq!(stringer, "[[1,2],[0.5,1]]".to_string());
    }

    #[test]
    fn test_get_row(){
        let a: Vec<Vec<f64>> = vec![
                                     vec![1.0, 2.0],
                                     vec![3.0, 4.0],
                                     vec![5.0, 6.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let row = A.get_row_in_matrix(1);
        let stringer = Tensor::tensor_to_string(row);
        assert_eq!(stringer, String::from("[3, 4]"));

        let row = A.get_row_in_matrix(0);
        let stringer = Tensor::tensor_to_string(row);
        assert_eq!(stringer, String::from("[1, 2]"));

        let row = A.get_row_in_matrix(2);
        let stringer = Tensor::tensor_to_string(row);
        assert_eq!(stringer, String::from("[5, 6]"));
    }

    #[test]
    fn test_get_col(){
        let a: Vec<Vec<f64>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let col = A.get_column_in_matrix(0);
        let stringer = Tensor::tensor_to_string(col);
        assert_eq!(stringer, String::from("[1,\n4,\n7]"));

        let col = A.get_column_in_matrix(1);
        let stringer = Tensor::tensor_to_string(col);
        assert_eq!(stringer, String::from("[2,\n5,\n8]"));

        let col = A.get_column_in_matrix(2);
        let stringer = Tensor::tensor_to_string(col);
        assert_eq!(stringer, String::from("[3,\n6,\n9]"));
    }

    #[test]
    fn test_override_row(){
        let a: Vec<Vec<f64>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let row: Vec<f64> = vec![10.0, 11.0, 12.0];
        let Row = Tensor::tensor_vector(row);

        let res = A.override_row_in_matrix(&Row, 0);

        let row: Vec<f64> = vec![13.0, 14.0, 15.0];
        let Row = Tensor::tensor_vector(row);
        let res = res.override_row_in_matrix(&Row, 1);

        let row: Vec<f64> = vec![16.0, 17.0, 18.0];
        let Row = Tensor::tensor_vector(row);
        let res = res.override_row_in_matrix(&Row, 2);

        let stringer = Tensor::tensor_to_string(res);

        assert_eq!("[[10,11,12],[13,14,15],[16,17,18]]".to_string(), stringer);
    }

    #[test]
    fn test_override_column(){
        let a: Vec<Vec<f64>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let row: Vec<f64> = vec![10.0, 11.0, 12.0];
        let Row = Tensor::tensor_vector(row).transpose();

        let res = A.override_column_in_matrix(&Row, 0);

        let row: Vec<f64> = vec![13.0, 14.0, 15.0];
        let Row = Tensor::tensor_vector(row).transpose();
        let res = res.override_column_in_matrix(&Row, 1);

        let row: Vec<f64> = vec![16.0, 17.0, 18.0];
        let Row = Tensor::tensor_vector(row).transpose();
        let res = res.override_column_in_matrix(&Row, 2);

        let stringer = Tensor::tensor_to_string(res);

        assert_eq!("[[10,13,16],[11,14,17],[12,15,18]]".to_string(), stringer)
    }

    #[test]
    fn test_sub_vec_from_matrix(){
        let a: Vec<Vec<f64>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let v = vec![1.0, 2.0, 3.0];
        let V = Tensor::tensor_vector(v);
        let res = A.subtract_row_vector_from_matrix(&V, 0);

        let v = vec![4.0, 5.0, 6.0];
        let V = Tensor::tensor_vector(v);
        let res = res.subtract_row_vector_from_matrix(&V, 1);

        let v = vec![7.0, 8.0, 9.0];
        let V = Tensor::tensor_vector(v);
        let res = res.subtract_row_vector_from_matrix(&V, 2);

        let stringer = Tensor::tensor_to_string(res);
        assert_eq!("[[0,0,0],[0,0,0],[0,0,0]]".to_string(), stringer)
    }
    #[test]
    fn test_add_vec_from_matrix(){
        let a: Vec<Vec<f64>> = vec![
            vec![-1.0, -2.0, -3.0],
            vec![-4.0, -5.0, -6.0],
            vec![-7.0, -8.0, -9.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let v = vec![1.0, 2.0, 3.0];
        let V = Tensor::tensor_vector(v);
        let res = A.add_row_vector_from_matrix(&V, 0);

        let v = vec![4.0, 5.0, 6.0];
        let V = Tensor::tensor_vector(v);
        let res = res.add_row_vector_from_matrix(&V, 1);

        let v = vec![7.0, 8.0, 9.0];
        let V = Tensor::tensor_vector(v);
        let res = res.add_row_vector_from_matrix(&V, 2);

        let stringer = Tensor::tensor_to_string(res);
        assert_eq!("[[0,0,0],[0,0,0],[0,0,0]]".to_string(), stringer)
    }
    #[test]
    fn test_sub_vec_from_matrix_col(){
        let a: Vec<Vec<f64>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let v = vec![1.0, 2.0, 3.0];
        let V = Tensor::tensor_vector(v).transpose();
        let res = A.subtract_column_vector_from_matrix(&V, 0);

        let v = vec![4.0, 5.0, 6.0];
        let V = Tensor::tensor_vector(v).transpose();
        let res = res.subtract_column_vector_from_matrix(&V, 1);

        let v = vec![7.0, 8.0, 9.0];
        let V = Tensor::tensor_vector(v).transpose();
        let res = res.subtract_column_vector_from_matrix(&V, 2);

        let stringer = Tensor::tensor_to_string(res);
        assert_eq!("[[0,-2,-4],[2,0,-2],[4,2,0]]".to_string(), stringer)
    }

    #[test]
    fn test_add_vec_from_matrix_col(){
        let a: Vec<Vec<f64>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let v = vec![1.0, 2.0, 3.0];
        let V = Tensor::tensor_vector(v).transpose();
        let res = A.add_column_vector_from_matrix(&V, 0);

        let v = vec![4.0, 5.0, 6.0];
        let V = Tensor::tensor_vector(v).transpose();
        let res = res.add_column_vector_from_matrix(&V, 1);

        let v = vec![7.0, 8.0, 9.0];
        let V = Tensor::tensor_vector(v).transpose();
        let res = res.add_column_vector_from_matrix(&V, 2);

        let stringer = Tensor::tensor_to_string(res);
        assert_eq!("[[2,6,10],[6,10,14],[10,14,18]]".to_string(), stringer)
    }

    #[test]
    fn test_element_wise_mult(){
        let a: Vec<Vec<f64>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let res = A.matrix_element_wise_mult(&A);
        let stringer = Tensor::tensor_to_string(res);
        assert_eq!(stringer, "[[1,4,9],[16,25,36],[49,64,81]]".to_string())
    }

    #[test]
    fn test_scalar_tensor_mult(){
        let a: Vec<Vec<f64>> = vec![
            vec![1.0, 1.0, 1.0],
            vec![1.0, 1.0, 1.0],
            vec![1.0, 1.0, 1.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let scalar = Tensor::tensor_scalar(2.0);
        let B = A.multiply_scalar_tensor_with_matrix(&scalar);
        let stringer = Tensor::tensor_to_string(B);

        assert_eq!(stringer, "[[2,2,2],[2,2,2],[2,2,2]]".to_string())
    }

    #[test]
    fn test_scalar_mult(){
        let a: Vec<Vec<f64>> = vec![
            vec![1.0, 1.0, 1.0],
            vec![1.0, 1.0, 1.0],
            vec![1.0, 1.0, 1.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let B = A.multiply_scalar_with_matrix(2.0);
        let stringer = Tensor::tensor_to_string(B);

        assert_eq!(stringer, "[[2,2,2],[2,2,2],[2,2,2]]".to_string())
    }

    #[test]
    fn test_scalar_tensor_div(){
        let a: Vec<Vec<f64>> = vec![
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let scalar = Tensor::tensor_scalar(2.0);
        let B = A.divide_scalar_tensor_with_matrix(&scalar);
        let stringer = Tensor::tensor_to_string(B);

        assert_eq!(stringer, "[[1,1,1],[1,1,1],[1,1,1]]".to_string())
    }
    #[test]
    fn test_scalar_div(){
        let a: Vec<Vec<f64>> = vec![
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let B = A.divide_scalar_with_matrix(2.0);
        let stringer = Tensor::tensor_to_string(B);

        assert_eq!(stringer, "[[1,1,1],[1,1,1],[1,1,1]]".to_string())
    }
    #[test]
    fn test_element_wise_div(){
        let a: Vec<Vec<f64>> = vec![
            vec![8.0, 4.0, 2.0],
            vec![8.0, 4.0, 2.0],
            vec![8.0, 4.0, 2.0],
        ];
        let b : Vec<Vec<f64>> = vec![
            vec![1.0, 1.0, 1.0],
            vec![2.0, 2.0, 2.0],
            vec![8.0, 4.0, 2.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let B = Tensor::tensor_matrix(b);
        let res = A.matrix_element_wise_division(&B);

        let stringer = Tensor::tensor_to_string(res);
        assert_eq!(stringer, "[[8,4,2],[4,2,1],[1,1,1]]".to_string())

    }
    #[test]
    fn test_scalar_tensor_sub(){
        let a: Vec<Vec<f64>> = vec![
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let scalar = Tensor::tensor_scalar(2.0);
        let B = A.sub_scalar_tensor_with_matrix(&scalar);
        let stringer = Tensor::tensor_to_string(B);

        assert_eq!(stringer, "[[0,0,0],[0,0,0],[0,0,0]]".to_string())
    }
    #[test]
    fn test_scalar_sub(){
        let a: Vec<Vec<f64>> = vec![
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let B = A.sub_scalar_with_matrix(2.0);
        let stringer = Tensor::tensor_to_string(B);

        assert_eq!(stringer, "[[0,0,0],[0,0,0],[0,0,0]]".to_string())
    }
    #[test]
    fn test_scalar_tensor_add(){
        let a: Vec<Vec<f64>> = vec![
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let scalar = Tensor::tensor_scalar(2.0);
        let B = A.add_scalar_tensor_with_matrix(&scalar);
        let stringer = Tensor::tensor_to_string(B);

        assert_eq!(stringer, "[[4,4,4],[4,4,4],[4,4,4]]".to_string())
    }
    #[test]
    fn test_scalar_add(){
        let a: Vec<Vec<f64>> = vec![
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let B = A.add_scalar_with_matrix(2.0);
        let stringer = Tensor::tensor_to_string(B);

        assert_eq!(stringer, "[[4,4,4],[4,4,4],[4,4,4]]".to_string())
    }
    #[test]
    fn test_distance_row(){
        let a: Vec<f64> = vec![8.0, 10.0];
        let A = Tensor::tensor_vector(a);
        let b: Vec<f64> = vec![5.0, 6.0];
        let B = Tensor::tensor_vector(b);

        let norm = A.eucledian_distance_row(&B);
        let stringer = Tensor::tensor_to_string(norm);

        assert_eq!(stringer, "5")
    }
    #[test]
    fn test_distance_col(){
        let a: Vec<f64> = vec![8.0, 10.0];
        let A = Tensor::tensor_vector(a);
        let b: Vec<f64> = vec![5.0, 6.0];
        let B = Tensor::tensor_vector(b);

        let norm = (A.transpose()).eucledian_distance_col(&B.transpose());
        let stringer = Tensor::tensor_to_string(norm);
        assert_eq!(stringer, "5")
    }

    #[test]
    fn test_check_matrix_equiv_true(){
        let a: Vec<Vec<f64>> = vec![
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
        ];
        let b: Vec<Vec<f64>> = vec![
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let B = Tensor::tensor_matrix(b);

        assert!(A.check_tensor_equivalence(&B))
    }
    #[test]
    fn test_check_matrix_equiv_false(){
        let a: Vec<Vec<f64>> = vec![
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
        ];
        let b: Vec<Vec<f64>> = vec![
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 1.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let B = Tensor::tensor_matrix(b);

        assert_eq!(A.check_tensor_equivalence(&B), false)
    }
    #[test]
    fn test_check_symmetric_matrix_true(){
        let a: Vec<Vec<f64>> = vec![
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
        ];
        let A = Tensor::tensor_matrix(a);
        assert!(A.check_symmetric_matrix())
    }
    #[test]
    fn test_check_symmetric_matrix_false(){
        let a: Vec<Vec<f64>> = vec![
            vec![2.0, 2.0, 2.0],
            vec![2.0, 2.0, 2.0],
        ];
        let A = Tensor::tensor_matrix(a);
        assert_eq!(A.check_symmetric_matrix(), false)
    }

    #[test]
    fn test_cholesky_decomp(){
        let a: Vec<Vec<f64>> = vec![
            vec![25.0, 15.0, -5.0],
            vec![15.0, 18.0, 0.0],
            vec![-5.0, 0.0, 11.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let lower_triangle = A.cholesky_decomp();
        let A_clone = lower_triangle.matrix_mul(&lower_triangle.transpose());
        assert!(A_clone.check_tensor_equivalence(&A))
    }
    #[test]
    #[should_panic]
    fn test_cholesky_decomp_fails(){
        // it isnt positive definite
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![2.0, 1.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let lower_triangle = A.cholesky_decomp();
    }

    #[test]
    fn test_positive_definite_true(){
        let a: Vec<Vec<f64>> = vec![
            vec![25.0, 15.0, -5.0],
            vec![15.0, 18.0, 0.0],
            vec![-5.0, 0.0, 11.0],
        ];
        let A = Tensor::tensor_matrix(a);
        assert!(A.check_positive_definite())
    }
    #[test]
    fn test_positive_definite_false(){
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![2.0, 1.0],
        ];
        let A = Tensor::tensor_matrix(a);
        assert_eq!(A.check_positive_definite(), false)
    }
    #[test]
    fn test_trace(){
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![2.0, 1.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let trace = A.trace();
        assert_eq!(trace, 2.0);

        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![2.0, 1.0],
            vec![2.0, 1.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let trace = A.trace();
        assert_eq!(trace, 2.0);

        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![2.0, 1.0, 3.0],
            vec![2.0, 1.0, 1.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let trace = A.trace();
        assert_eq!(trace, 3.0)
    }

    #[test]
    fn test_exponential(){
        let a : Vec<Vec<f64>> = vec![
            vec![0.0, 0.0],
            vec![0.0, 0.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let exp_res = A.exp_tensor();

        let should_be = Tensor::tensor_matrix(vec![vec![1.0,1.0], vec![1.0,1.0]]);
        assert!(exp_res.check_tensor_equivalence(&should_be))
    }
    #[test]
    fn test_exponential_2(){
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 1.0],
            vec![1.0, 0.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let exp_res = A.exp_tensor();

        let should_be = Tensor::tensor_matrix(vec![vec![f64::exp(1.0),f64::exp(1.0)], vec![f64::exp(1.0),1.0]]);
        assert!(exp_res.check_tensor_equivalence(&should_be))
    }
    #[test]
    fn test_sum_of_tensor(){
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let sum = A.sum_of_tensor();
        assert_eq!(sum, 10.0)
    }
    #[test]
    fn test_sum_of_tensor_vector(){
        let a : Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let A = Tensor::tensor_vector(a);
        let sum = A.sum_of_tensor();
        assert_eq!(sum, 45.0)
    }
    #[test]
    fn test_check_if_vector(){
        let a : Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let A = Tensor::tensor_vector(a);
        assert!(A.check_is_vector());
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
        ];
        let A = Tensor::tensor_matrix(a);
        assert_eq!(A.check_is_vector(), false);
    }

    #[test]
    fn test_check_softmax_for_vector(){
        let a : Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let A = Tensor::tensor_vector(a);
        let softmax = A.softmax_vector();

        let denom = 1.0_f64.exp() + 2.0_f64.exp()+ 3.0_f64.exp()+ 4.0_f64.exp()+ 5.0_f64.exp()+ 6.0_f64.exp()+ 7.0_f64.exp()+ 8.0_f64.exp()+ 9.0_f64.exp();
        let a : Vec<f64> = vec![1.0_f64.exp()/ denom, 2.0_f64.exp()/ denom, 3.0_f64.exp()/ denom, 4.0_f64.exp()/ denom, 5.0_f64.exp()/ denom, 6.0_f64.exp()/ denom, 7.0_f64.exp()/ denom, 8.0_f64.exp()/ denom, 9.0_f64.exp()/ denom];
        let A = Tensor::tensor_vector(a);

        assert!(A.check_tensor_equivalence(&softmax));
    }
    #[test]
    fn test_softmax_row() {
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let softmax = A.softmax_row();
        let comp : Tensor<f64> = Tensor::tensor_matrix(vec![
            vec![1.0_f64.exp() /(1.0_f64.exp()+2_f64.exp()), 2.0_f64.exp() /(1.0_f64.exp()+2_f64.exp())],
            vec![3.0_f64.exp() /(3.0_f64.exp()+4_f64.exp()), 4.0_f64.exp() /(3.0_f64.exp()+4_f64.exp())]]);

        assert!(softmax.check_tensor_equivalence(&comp));
    }
    #[test]
    fn test_softmax_col() {
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let softmax = A.softmax_col();
        let comp : Tensor<f64> = Tensor::tensor_matrix(vec![
            vec![1.0_f64.exp() /(1.0_f64.exp()+3_f64.exp()), 2.0_f64.exp() /(2.0_f64.exp()+4_f64.exp())],
            vec![3.0_f64.exp() /(3.0_f64.exp()+1_f64.exp()), 4.0_f64.exp() /(2.0_f64.exp()+4_f64.exp())]]);
        assert!(softmax.check_tensor_equivalence(&comp));
    }

    #[test]
    fn check_if_square(){
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
        ];
        let A = Tensor::tensor_matrix(a);
        assert!(A.check_is_square());

        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
            vec![5.0, 6.0],
        ];
        let A = Tensor::tensor_matrix(a);
        assert_eq!(A.check_is_square(), false);
    }

    #[test]
    fn test_make_identity() {
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 0.0],
            vec![0.0, 1.0],
        ];
        let A = Tensor::tensor_matrix(a);

        let identity : Tensor<f64> = Tensor::identity_matrix(&[2, 2]);

        assert!(A.check_tensor_equivalence(&identity));
    }

    #[test]
    fn test_check_orthogonal_matrix(){
        let a : Vec<Vec<f64>> = vec![vec![ 0.6, -0.8 ],
                                     vec![ 0.8, 0.6 ]];
        let A = Tensor::tensor_matrix(a);
        assert!(A.check_if_ortogonal_matrix());
    }
    #[test]
    fn test_check_orthogonal_vector(){
        let a : Vec<f64> = vec![1.0, 0.0, 0.0];
        let b : Vec<f64> = vec![0.0, 1.0, 0.0];
        let A = Tensor::tensor_vector(a);
        let B = Tensor::tensor_vector(b);
        assert!(A.check_if_ortogonal_vector(&B));
    }

    #[test]
    fn test_choose_minimum(){
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
            vec![5.0, 6.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let b : Vec<Vec<f64>> = vec![
            vec![3.0, 1.0],
            vec![1.0, 1.0],
            vec![1.0, 1.0],
        ];
        let B = Tensor::tensor_matrix(b);
        let min = A.min(&B);

        let minb = Tensor::tensor_matrix(vec![
            vec![1.0, 1.0],
            vec![1.0, 1.0],
            vec![1.0, 1.0],
        ]);
        assert!(min.check_tensor_equivalence(&minb));
    }
    #[test]
    fn test_choose_maximum(){
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
            vec![5.0, 6.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let b : Vec<Vec<f64>> = vec![
            vec![3.0, 1.0],
            vec![1.0, 1.0],
            vec![1.0, 1.0],
        ];
        let B = Tensor::tensor_matrix(b);
        let min = A.max(&B);

        let minb = Tensor::tensor_matrix(vec![
            vec![3.0, 2.0],
            vec![3.0, 4.0],
            vec![5.0, 6.0],
        ]);
        assert!(min.check_tensor_equivalence(&minb));
    }
    #[test]
    fn test_relu(){
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, -2.0],
            vec![-3.0, 4.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let relu = A.relu();
        let b : Vec<Vec<f64>> = vec![
            vec![1.0, 0.0],
            vec![0.0, 4.0],
        ];
        let B = Tensor::tensor_matrix(b);

        assert!(relu.check_tensor_equivalence(&B));
    }
    #[test]
    fn test_get_row_to_col_in_matrix(){
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![3.0, 4.0, 3.0, 4.0, 5.0],
            vec![5.0, 6.0, 3.0, 4.0, 5.0],
            vec![6.0, 6.0, 3.0, 4.0, 5.0],
            vec![8.0, 6.0, 3.0, 4.0, 5.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let row = Tensor::tensor_to_string(A.get_row_in_matrix_to_column(1, 3));
        assert_eq!(row,"[3, 4, 3, 4]".to_string());
        let row = Tensor::tensor_to_string(A.get_row_in_matrix_to_column(0, 4));
        assert_eq!(row,"[1, 2, 3, 4, 5]".to_string());
        let row = Tensor::tensor_to_string(A.get_row_in_matrix_to_column(0, 3));
        assert_eq!(row,"[1, 2, 3, 4]".to_string());
    }
    #[test]
    fn test_get_col_to_row_in_matrix(){
        let a : Vec<Vec<f64>> = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![3.0, 4.0, 3.0, 4.0, 5.0],
            vec![5.0, 6.0, 3.0, 4.0, 5.0],
            vec![6.0, 6.0, 3.0, 4.0, 5.0],
            vec![8.0, 6.0, 3.0, 4.0, 5.0],
        ];
        let A = Tensor::tensor_matrix(a);
        let row = Tensor::tensor_to_string(A.get_column_in_matrix_to_column(1, 3));
        assert_eq!(row,"[2,\n4,\n6,\n6]".to_string());
        let row = Tensor::tensor_to_string(A.get_column_in_matrix_to_column(0, 4));
        assert_eq!(row,"[1,\n3,\n5,\n6,\n8]".to_string());
        let row = Tensor::tensor_to_string(A.get_column_in_matrix_to_column(0, 3));
        assert_eq!(row,"[1,\n3,\n5,\n6]".to_string());
    }

    #[test]
    fn test_lu_decomposition(){
        let a : Vec<Vec<f64>> = vec![vec![1.0, 2.0, 3.0],vec![4.0, 5.0, 6.0],vec![7.0, 8.0, 10.0]];
        let A = Tensor::tensor_matrix(a);
        let (L, U) = A.LU();

        let l_equiv = vec![vec![1.0, 0.0, 0.0],vec![4.0, 1.0, 0.0],vec![7.0,2.0,1.0]];
        let u_equiv = vec![vec![1.0, 2.0, 3.0],vec![0.0, -3.0, -6.0],vec![0.0,0.0,1.0]];

        let L_equiv = Tensor::tensor_matrix(l_equiv);
        let U_equiv = Tensor::tensor_matrix(u_equiv);

        assert!(L.check_tensor_equivalence(&L_equiv));
        assert!(U.check_tensor_equivalence(&U_equiv));
    }
}