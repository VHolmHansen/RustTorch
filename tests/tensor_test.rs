#[cfg(test)]
mod tensor_test {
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

}