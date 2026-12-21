    use super::{decode_image_cmyk_ink, InkPass};
    use crate::{Bpc, ImageColorSpace, ImageData, ImageFilter};
    use std::sync::Arc;

    #[test]
    fn a_cmyk_jpx_image_is_complemented_per_pass() {
        let image = ImageData {
            lab: false,
            width: 1,
            height: 1,
            bits_per_component: 8,
            color_space: ImageColorSpace::Cmyk,
            filter: ImageFilter::Jpx,
            data: Arc::new(
                include_bytes!("../../tests/fixtures/cmyk_magenta.jp2")
                    .to_vec(),
            ),
            palette: None,
            cmyk_palette: None,
            cmyk_palette_icc: None,
            palette_icc: None,
            palette_src: None,
            mask_ranges: None,
            decode: None,
            image_mask: false,
            smask: None,
            mask_image: None,
            matte: None,
            icc: None,
            interpolate: false,
        };
        let cmy = decode_image_cmyk_ink(&image, InkPass::Cmy, None, 0, Bpc::Off).expect("cmy pass");
        assert_eq!(&cmy.data()[..4], &[255, 0, 255, 255]);
        let k = decode_image_cmyk_ink(&image, InkPass::K, None, 0, Bpc::Off).expect("k pass");
        assert_eq!(&k.data()[..4], &[255, 255, 255, 255]);
    }
