//! A QR code as a PNG `data:` URI for an `Image`: one bit per pixel, stored (uncompressed) zlib, so it needs no image
//! library. Used for a setup link's `divergent://kit` address on the sheet that made it.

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

#[cfg(test)]
mod tests {
    use super::*;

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
