//! Photos you attach (docs/architecture/app.md "Attachments"): scaled and encoded again to what a message may carry, and
//! the small pictures the Library's rows show. Encoding again also drops what a camera writes into the file, such as
//! where the photo was taken.

use std::io::Cursor;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, Rgb, RgbImage, imageops::FilterType};

/// The longest side a message's photo has, in pixels, and the most bytes.
pub const SIDE: u32 = 1536;
pub const BYTES: usize = 1 << 20;

const UNREADABLE: &str = "This photo can't be read. Try a JPEG or PNG.";

/// Decodes a picture the way up it shows. One that would take more memory than any camera's photo does is refused.
fn decode(bytes: &[u8]) -> Result<(DynamicImage, Option<ImageFormat>), String> {
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format().map_err(|_| UNREADABLE)?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(20_000);
    limits.max_image_height = Some(20_000);
    limits.max_alloc = Some(300 << 20);
    reader.limits(limits);
    let format = reader.format();
    let mut decoder = reader.into_decoder().map_err(|_| UNREADABLE)?;
    let orientation = decoder.orientation().map_err(|_| UNREADABLE)?;
    let mut image = DynamicImage::from_decoder(decoder).map_err(|_| UNREADABLE)?;
    image.apply_orientation(orientation);
    Ok((image, format))
}

fn within(image: DynamicImage, side: u32) -> DynamicImage {
    if image.width().max(image.height()) <= side { image } else { image.resize(side, side, FilterType::Triangle) }
}

/// The picture as JPEG, on white where it is see-through.
fn jpeg(image: &DynamicImage, quality: u8) -> Result<Vec<u8>, String> {
    let flat = if image.color().has_alpha() {
        let from = image.to_rgba8();
        RgbImage::from_fn(from.width(), from.height(), |x, y| {
            let [r, g, b, a] = from.get_pixel(x, y).0;
            let over = |c: u8| ((u32::from(c) * u32::from(a) + 255 * (255 - u32::from(a))) / 255) as u8;
            Rgb([over(r), over(g), over(b)])
        })
    } else {
        image.to_rgb8()
    };
    let mut out = Vec::new();
    JpegEncoder::new_with_quality(&mut out, quality).encode_image(&flat).map_err(|e| e.to_string())?;
    Ok(out)
}

/// A photo as a message carries it, and its media type. A PNG (a screenshot) stays one while it is small enough.
pub fn fit(bytes: &[u8]) -> Result<(Vec<u8>, &'static str), String> {
    let (image, format) = decode(bytes)?;
    let mut image = within(image, SIDE);
    if format == Some(ImageFormat::Png) {
        let mut out = Vec::new();
        image.write_to(&mut Cursor::new(&mut out), ImageFormat::Png).map_err(|e| e.to_string())?;
        if out.len() <= BYTES {
            return Ok((out, "image/png"));
        }
    }
    loop {
        for quality in [85, 70, 55] {
            let out = jpeg(&image, quality)?;
            if out.len() <= BYTES {
                return Ok((out, "image/jpeg"));
            }
        }
        // Noise that JPEG can't make small: fewer pixels do.
        let side = image.width().max(image.height()) * 3 / 4;
        image = within(image, side.max(1));
    }
}

/// `fit` for base64 in and out.
pub fn fit_base64(data: &str) -> Result<(String, &'static str), String> {
    let bytes = STANDARD.decode(data).map_err(|_| UNREADABLE)?;
    fit(&bytes).map(|(out, kind)| (STANDARD.encode(out), kind))
}

/// A small JPEG of the picture, in base64: None when it can't be read.
pub fn thumb(bytes: &[u8], side: u32) -> Option<String> {
    let (image, _) = decode(bytes).ok()?;
    let small = if image.width().max(image.height()) <= side { image } else { image.thumbnail(side, side) };
    jpeg(&small, 75).ok().map(|out| STANDARD.encode(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoded(image: DynamicImage, format: ImageFormat) -> Vec<u8> {
        let mut out = Vec::new();
        image.write_to(&mut Cursor::new(&mut out), format).unwrap();
        out
    }

    /// A picture no format makes small.
    fn noise(width: u32, height: u32) -> DynamicImage {
        let mut seed = 7u32;
        DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |_, _| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            Rgb([(seed >> 24) as u8, (seed >> 16) as u8, (seed >> 8) as u8])
        }))
    }

    #[test]
    fn a_large_photo_fits_a_message() {
        let (out, kind) = fit(&encoded(noise(2000, 1000), ImageFormat::Jpeg)).unwrap();
        assert_eq!(kind, "image/jpeg");
        assert!(out.len() <= BYTES);
        let (image, _) = decode(&out).unwrap();
        assert!(image.width() <= SIDE && image.width().abs_diff(image.height() * 2) <= 2);
    }

    #[test]
    fn a_small_screenshot_stays_a_png_and_a_large_one_becomes_a_jpeg() {
        assert_eq!(fit(&encoded(DynamicImage::new_rgba8(40, 20), ImageFormat::Png)).unwrap().1, "image/png");
        let (out, kind) = fit(&encoded(noise(1200, 1200), ImageFormat::Png)).unwrap();
        assert_eq!(kind, "image/jpeg");
        assert!(out.len() <= BYTES);
    }

    #[test]
    fn a_photo_is_turned_the_way_it_shows_and_loses_its_metadata() {
        // An EXIF segment that says "rotated by 90 degrees", after the JPEG's first marker.
        let plain = encoded(noise(60, 30), ImageFormat::Jpeg);
        let tiff = [b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0".as_slice()].concat();
        let mut turned = plain[..2].to_vec();
        turned.extend([0xff, 0xe1]);
        turned.extend(((tiff.len() + 2) as u16).to_be_bytes());
        turned.extend(&tiff);
        turned.extend(&plain[2..]);
        let (out, _) = fit(&turned).unwrap();
        let (image, _) = decode(&out).unwrap();
        assert_eq!((image.width(), image.height()), (30, 60));
        assert!(!out.windows(4).any(|w| w == b"Exif"));
    }

    #[test]
    fn what_is_no_picture_is_refused() {
        assert!(fit(b"%PDF-1.7").is_err());
        assert!(fit_base64("not base64!").is_err());
        assert!(thumb(b"hello", 96).is_none());
        assert!(thumb(&encoded(noise(400, 200), ImageFormat::Png), 96).is_some());
    }
}
