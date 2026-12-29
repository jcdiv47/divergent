//! A QR code as a PNG `data:` URI for an `Image`: one bit per pixel, stored (uncompressed) zlib, so it needs no image
//! library. Used for a setup link's `divergent://kit` address on the sheet that made it. And the codes a camera sees, where
//! the system doesn't read them (Android).

use base64::Engine;

/// Pixels per module, and the quiet zone in modules.
const SCALE: usize = 8;
const QUIET: usize = 4;

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in bytes {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// A 1-bit grayscale PNG of `dark[y][x]` (true is black).
fn png(width: usize, dark: impl Fn(usize, usize) -> bool) -> Vec<u8> {
    let row = width.div_ceil(8);
    let mut raw = Vec::with_capacity((row + 1) * width);
    for y in 0..width {
        raw.push(0); // filter: none
        for byte in 0..row {
            let mut bits = 0u8;
            for bit in 0..8 {
                let x = byte * 8 + bit;
                // 1 is white in 1-bit grayscale.
                if x >= width || !dark(x, y) {
                    bits |= 0x80 >> bit;
                }
            }
            raw.push(bits);
        }
    }
    let mut zlib = vec![0x78, 0x01];
    let mut blocks = raw.chunks(65_535).peekable();
    while let Some(block) = blocks.next() {
        zlib.push(u8::from(blocks.peek().is_none()));
        zlib.extend_from_slice(&(block.len() as u16).to_le_bytes());
        zlib.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend_from_slice(&(width as u32).to_be_bytes());
    header.extend_from_slice(&(width as u32).to_be_bytes());
    header.extend_from_slice(&[1, 0, 0, 0, 0]); // 1-bit grayscale, deflate, no filter, no interlace
    chunk(&mut out, b"IHDR", &header);
    chunk(&mut out, b"IDAT", &zlib);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// `text` as a QR code, a PNG `data:` URI.
pub fn data_uri(text: &str) -> Result<String, String> {
    let code = qrcode::QrCode::with_error_correction_level(text.as_bytes(), qrcode::EcLevel::M).map_err(|e| e.to_string())?;
    let modules = code.width();
    let width = (modules + 2 * QUIET) * SCALE;
    let bytes = png(width, |x, y| {
        let (mx, my) = (x / SCALE, y / SCALE);
        mx >= QUIET && my >= QUIET && mx < QUIET + modules && my < QUIET + modules && code[(mx - QUIET, my - QUIET)] == qrcode::Color::Dark
    });
    Ok(format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)))
}

/// Whether a code's text is one the scanner is for: a pairing code, or a new-device link.
#[cfg(any(target_os = "ios", target_os = "android", test))]
pub fn pairs(text: &str) -> bool {
    ["divergent://pair#", "divergent://recover#"].iter().any(|start| text.starts_with(start))
}

/// The text of the QR code in a square picture, given as its brightness, row by row.
#[cfg(any(target_os = "android", test))]
pub fn read(luma: Vec<u8>, side: usize) -> Option<String> {
    use rxing::common::HybridBinarizer;
    use rxing::qrcode::cpp_port::QrReader;
    use rxing::{BinaryBitmap, Luma8LuminanceSource, Reader};
    if side == 0 || luma.len() != side * side {
        return None;
    }
    let picture = Luma8LuminanceSource::new(luma, side as u32, side as u32).ok()?;
    let found = QrReader.decode(&mut BinaryBitmap::new(HybridBinarizer::new(picture))).ok()?;
    Some(found.getText().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIDE: usize = 1080;

    /// What a camera sees of `text`'s code on a screen: `size` of the picture's side wide, turned by `turn` radians and
    /// leaning away by `lean`, with the light falling off to one side, slightly out of focus and noisy.
    fn seen(text: &str, size: f32, turn: f32, lean: f32) -> Vec<u8> {
        let code = qrcode::QrCode::with_error_correction_level(text.as_bytes(), qrcode::EcLevel::M).unwrap();
        let modules = code.width() as f32;
        let dark = |x: f32, y: f32| x >= 0.0 && y >= 0.0 && x < modules && y < modules && code[(x as usize, y as usize)] == qrcode::Color::Dark;
        let quiet = |x: f32, y: f32| x > -4.0 && y > -4.0 && x < modules + 4.0 && y < modules + 4.0;
        let (sin, cos) = turn.sin_cos();
        let mut noise = 7u32;
        let sharp: Vec<f32> = (0..SIDE * SIDE)
            .map(|at| {
                let (px, py) = ((at % SIDE) as f32 / SIDE as f32 - 0.5, (at / SIDE) as f32 / SIDE as f32 - 0.5);
                let depth = 1.0 + lean * px;
                let (x, y) = (px / depth / size * modules, py / depth / size * modules);
                let (x, y) = (x * cos - y * sin + modules / 2.0, x * sin + y * cos + modules / 2.0);
                let bright = if dark(x, y) { 45.0 } else if quiet(x, y) { 215.0 } else { 90.0 };
                bright * (0.8 + 0.4 * px)
            })
            .collect();
        (0..SIDE * SIDE)
            .map(|at| {
                let (x, y) = (at % SIDE, at / SIDE);
                let around = (y.saturating_sub(1)..=(y + 1).min(SIDE - 1)).flat_map(|y| (x.saturating_sub(1)..=(x + 1).min(SIDE - 1)).map(move |x| (x, y)));
                let (sum, count) = around.fold((0.0, 0.0), |(sum, count), (x, y)| (sum + sharp[y * SIDE + x], count + 1.0));
                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (sum / count + (noise >> 24) as f32 / 16.0 - 8.0).clamp(0.0, 255.0) as u8
            })
            .collect()
    }

    #[test]
    fn a_pairing_code_is_read_as_a_camera_sees_it() {
        // As long as a real one, so as dense.
        let link = format!("divergent://pair#1.{}", "aZ09-_x7Qk".repeat(35));
        for (size, turn, lean) in [(0.8, 0.0, 0.0), (0.5, 0.0, 0.0), (0.35, 0.03, 0.1), (0.7, 0.2, 0.0), (0.7, 1.7, 0.1), (0.65, 0.5, 0.25), (0.6, -0.3, -0.3)] {
            assert_eq!(read(seen(&link, size, turn, lean), SIDE).as_deref(), Some(link.as_str()), "{size} {turn} {lean}");
        }
    }

    #[test]
    fn a_picture_without_a_code_and_a_wrong_size_read_as_nothing() {
        assert_eq!(read(vec![120; SIDE * SIDE], SIDE), None);
        assert_eq!(read(vec![0; 10], SIDE), None);
        assert_eq!(read(Vec::new(), 0), None);
        assert!(!pairs(&read(seen("https://example.com", 0.6, 0.0, 0.0), SIDE).unwrap()));
    }

    #[test]
    fn checksums_match_known_values() {
        assert_eq!(crc32(b"IEND"), 0xae42_6082);
        assert_eq!(adler32(b"Wikipedia"), 0x11e6_0398);
    }

    #[test]
    fn makes_a_png_data_uri() {
        let uri = data_uri("divergent://kit?relay=relay.example.com&id=AAAAAAAAAAAAAAAAAAAAAA#abc").unwrap();
        let bytes = base64::engine::general_purpose::STANDARD.decode(uri.strip_prefix("data:image/png;base64,").unwrap()).unwrap();
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        assert!(bytes.ends_with(&[0xae, 0x42, 0x60, 0x82]));
    }
}
