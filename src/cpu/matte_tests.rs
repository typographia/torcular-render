    use super::unmatt;

    #[test]
    fn matte_unpremultiplies_before_the_ink_pass() {
        let alpha = 128.0 / 255.0;
        let components = [0.0, alpha, 0.0, 0.0];
        let out = unmatt(components, alpha, &[0.0; 4]);
        assert!((out[1] - 1.0).abs() < 1e-4, "{out:?}");
        assert!(unmatt(components, 0.0, &[0.0; 4]).iter().all(|v| *v == 0.0));
    }
