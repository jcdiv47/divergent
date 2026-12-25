//! The text of a PDF you attach (docs/architecture/app.md "Attachments"), read on the device: PDFKit gives each page's text,
//! and Vision recognises that of the first pages that have none.

use serde_json::{Value, json};

/// The largest PDF, in bytes, and the most pages and text of one.
pub const BYTES: usize = 8 << 20;
const PAGES: usize = 100;
const TEXT: usize = 512 << 10;
/// How many pages without text are recognised.
#[cfg(any(target_os = "macos", target_os = "ios"))]
const RECOGNISED: usize = 10;

/// `{ pages: [{ number, text, recognised? }], skipped: [numbers] }`: the pages with text, and those it found none on.
pub fn read(data: &[u8]) -> Result<Value, String> {
    if data.len() > BYTES {
        return Err("A PDF holds up to 8 MB.".into());
    }
    let read = platform::pages(data)?;
    let mut total = 0;
    let (mut pages, mut skipped) = (Vec::new(), Vec::new());
    for (index, (text, recognised)) in read.into_iter().enumerate() {
        let text = clean(&text);
        total += text.len();
        if total > TEXT {
            return Err("This PDF has too much text. Attach a part of it.".into());
        }
        if text.is_empty() {
            skipped.push(index + 1);
        } else if recognised {
            pages.push(json!({ "number": index + 1, "text": text, "recognised": true }));
        } else {
            pages.push(json!({ "number": index + 1, "text": text }));
        }
    }
    if pages.is_empty() {
        return Err("No text was found in this PDF.".into());
    }
    Ok(json!({ "pages": pages, "skipped": skipped }))
}

/// Lines without the spaces at their ends, and no more than one empty line in a row.
fn clean(text: &str) -> String {
    let mut out = String::new();
    let mut empty = 0;
    for line in text.replace("\r\n", "\n").replace(['\r', '\u{2028}', '\u{2029}'], "\n").split('\n') {
        let line: String = line.trim_end().chars().filter(|c| !c.is_control() || *c == '\t').collect();
        empty = if line.is_empty() { empty + 1 } else { 0 };
        if empty < 2 {
            out.push_str(&line);
            out.push('\n');
        }
    }
    out.trim().to_owned()
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod platform {
    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::AnyObject;
    use objc2::{AnyThread, msg_send};
    use objc2_foundation::{NSArray, NSData, NSDictionary, NSSize};
    use objc2_pdf_kit::{PDFDisplayBox, PDFDocument, PDFPage};
    use objc2_vision::{VNImageRequestHandler, VNRecognizeTextRequest, VNRequest};

    const UNREADABLE: &str = "This PDF can't be read.";

    /// Each page's text, and whether it was recognised.
    pub fn pages(data: &[u8]) -> Result<Vec<(String, bool)>, String> {
        autoreleasepool(|_| {
            // SAFETY: documented calls on a document only this thread has.
            let document = unsafe { PDFDocument::initWithData(PDFDocument::alloc(), &NSData::with_bytes(data)) }.ok_or(UNREADABLE)?;
            if unsafe { document.isLocked() } {
                return Err("This PDF needs a password.".into());
            }
            if !unsafe { document.allowsCopying() } {
                return Err("This PDF doesn't allow copying its text.".into());
            }
            let count = unsafe { document.pageCount() };
            if count > super::PAGES {
                return Err("A PDF holds up to 100 pages.".into());
            }
            let mut left = super::RECOGNISED;
            Ok((0..count)
                .map(|index| {
                    autoreleasepool(|_| {
                        let Some(page) = (unsafe { document.pageAtIndex(index) }) else { return (String::new(), false) };
                        let text = unsafe { page.string() }.map(|s| s.to_string()).unwrap_or_default();
                        if !text.trim().is_empty() || left == 0 {
                            return (text, false);
                        }
                        left -= 1;
                        (picture(&page).and_then(|picture| recognise(&picture)).unwrap_or_default(), true)
                    })
                })
                .collect())
        })
    }

    /// The page as an image file, large enough to read small print.
    pub(super) fn picture(page: &PDFPage) -> Option<Retained<NSData>> {
        let shown = unsafe { page.boundsForBox(PDFDisplayBox::CropBox) }.size;
        let longest = shown.width.max(shown.height);
        if !longest.is_finite() || longest <= 0.0 {
            return None;
        }
        let scale = 2400.0 / longest;
        let size = NSSize::new(shown.width * scale, shown.height * scale);
        // SAFETY: `thumbnailOfSize:forBox:` gives an NSImage on macOS and a UIImage on iOS, each made into data its own way.
        unsafe {
            let image: Option<Retained<AnyObject>> = msg_send![page, thumbnailOfSize: size, forBox: PDFDisplayBox::CropBox];
            let image = image?;
            #[cfg(target_os = "macos")]
            return msg_send![&*image, TIFFRepresentation];
            #[cfg(target_os = "ios")]
            {
                #[link(name = "UIKit", kind = "framework")]
                unsafe extern "C" {
                    fn UIImagePNGRepresentation(image: *const AnyObject) -> *mut NSData;
                }
                return Retained::retain(UIImagePNGRepresentation(&*image));
            }
        }
    }

    fn recognise(picture: &NSData) -> Option<String> {
        let request = VNRecognizeTextRequest::new();
        request.setUsesLanguageCorrection(true);
        request.setAutomaticallyDetectsLanguage(true);
        let handler = VNImageRequestHandler::initWithData_options(VNImageRequestHandler::alloc(), picture, &NSDictionary::new());
        let asked: &VNRequest = &request;
        handler.performRequests_error(&NSArray::from_slice(&[asked])).ok()?;
        let lines = request.results()?;
        Some(lines.iter().filter_map(|line| line.topCandidates(1).firstObject().map(|best| best.string().to_string())).collect::<Vec<_>>().join("\n"))
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
mod platform {
    pub fn pages(_data: &[u8]) -> Result<Vec<(String, bool)>, String> {
        Err("PDFs can't be read on this device.".into())
    }
}

#[cfg(test)]
#[cfg(target_os = "macos")]
mod tests {
    use super::*;

    /// A PDF of these objects, the first its catalog.
    fn pdf(objects: &[Vec<u8>]) -> Vec<u8> {
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut at = Vec::new();
        for (i, object) in objects.iter().enumerate() {
            at.push(out.len());
            out.extend(format!("{} 0 obj\n", i + 1).bytes());
            out.extend(object);
            out.extend(b"\nendobj\n");
        }
        let xref = out.len();
        out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).bytes());
        for offset in at {
            out.extend(format!("{offset:010} 00000 n \n").bytes());
        }
        out.extend(format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF", objects.len() + 1).bytes());
        out
    }

    fn stream(head: &str, body: &[u8]) -> Vec<u8> {
        [format!("<< {head} /Length {} >>\nstream\n", body.len()).as_bytes(), body, b"\nendstream"].concat()
    }

    /// One page per text; an empty one has nothing on it.
    fn texts(pages: &[&str]) -> Vec<u8> {
        let kids: Vec<String> = (0..pages.len()).map(|i| format!("{} 0 R", 4 + i * 2)).collect();
        let mut objects = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            format!("<< /Type /Pages /Count {} /Kids [{}] >>", pages.len(), kids.join(" ")).into_bytes(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ];
        for (i, text) in pages.iter().enumerate() {
            objects.push(format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>", 5 + i * 2).into_bytes());
            objects.push(stream("", if text.is_empty() { String::new() } else { format!("BT /F1 36 Tf 60 600 Td ({text}) Tj ET") }.as_bytes()));
        }
        pdf(&objects)
    }

    /// A page that is only a picture of `text`, as a scanner makes it.
    fn scanned(text: &str) -> Vec<u8> {
        use objc2::rc::Retained;
        use objc2::runtime::AnyObject;
        use objc2::{AnyThread, class, msg_send};
        use objc2_foundation::{NSData, NSDictionary};
        use objc2_pdf_kit::PDFDocument;
        let (jpeg, width, height) = unsafe {
            let document = PDFDocument::initWithData(PDFDocument::alloc(), &NSData::with_bytes(&texts(&[text]))).unwrap();
            let tiff = platform::picture(&document.pageAtIndex(0).unwrap()).unwrap();
            let bitmap: Retained<AnyObject> = msg_send![class!(NSBitmapImageRep), imageRepWithData: &*tiff];
            let options = NSDictionary::<AnyObject, AnyObject>::new();
            let jpeg: Retained<NSData> = msg_send![&*bitmap, representationUsingType: 3usize, properties: &*options];
            let (width, height): (isize, isize) = (msg_send![&*bitmap, pixelsWide], msg_send![&*bitmap, pixelsHigh]);
            (jpeg.to_vec(), width, height)
        };
        let picture = image::load_from_memory(&jpeg).unwrap().to_rgb8();
        let mut plain = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut plain).encode_image(&picture).unwrap();
        pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /XObject << /I 4 0 R >> >> /Contents 5 0 R >>".to_vec(),
            stream(&format!("/Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode"), &plain),
            stream("", b"q 612 0 0 792 0 0 cm /I Do Q"),
        ])
    }

    #[test]
    fn each_page_has_its_number_and_text_and_an_empty_one_is_named() {
        let read = read(&texts(&["Ferry times", "", "Packing list"])).unwrap();
        assert_eq!(read, json!({ "pages": [{ "number": 1, "text": "Ferry times" }, { "number": 3, "text": "Packing list" }], "skipped": [2] }));
    }

    #[test]
    fn a_scanned_page_is_recognised() {
        let read = read(&scanned("Harbor opens at nine")).unwrap();
        assert_eq!(read["pages"][0]["recognised"], true);
        assert!(read["pages"][0]["text"].as_str().unwrap().contains("Harbor opens"), "{read}");
    }

    #[test]
    fn what_cant_be_read_says_why() {
        assert_eq!(read(b"hello").unwrap_err(), "This PDF can't be read.");
        assert_eq!(read(&texts(&["", ""])).unwrap_err(), "No text was found in this PDF.");
        assert_eq!(read(&texts(&vec!["a"; 101])).unwrap_err(), "A PDF holds up to 100 pages.");
        assert_eq!(read(&vec![0; BYTES + 1]).unwrap_err(), "A PDF holds up to 8 MB.");
    }

    #[test]
    fn text_is_tidied() {
        assert_eq!(clean("a  \r\n\n\n\nb\u{0}\tc\n"), "a\n\nb\tc");
    }
}
