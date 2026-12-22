fn main() {
    // Simulate the thumbnail path: render bug_1646 with a decode cap,
    // print the peak allocation size implied by the decoded dimensions.
    let data = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    // Decode with cap via the render crate's public API is the web path;
    // here just verify the DCT scale selection by decoding directly.
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(&data));
    decoder.scale(1024, 1024).unwrap();
    let info = decoder.info().unwrap();
    println!(
        "scaled decode: {}x{} (from 5000x5000)",
        info.width, info.height
    );
    let pixels = decoder.decode().unwrap();
    println!(
        "decoded bytes: {} (was {} full-res)",
        pixels.len(),
        5000 * 5000 * 3
    );
}
