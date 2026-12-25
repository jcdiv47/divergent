//! The picture of an HTML page on its card in the Thread (docs/architecture/artifacts.md "HTML pages"): the page is drawn
//! once in a web view that is never on screen, keeps nothing and hears nothing of what the page asks, then let go.
//!
//! The document is the one the page opens in (`src/page-document.ts`), so its sandbox and its content security policy
//! hold here as they do there.

/// Draws `html` in a viewport of `width` by `height` points. Resolves a PNG as a `data:` URI.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub async fn take(html: String, width: f64, height: f64) -> Result<String, String> {
    let (sender, receiver) = tokio::sync::oneshot::channel();
    apple::on_main(0, move || apple::start(&html, width.clamp(100.0, 1200.0), height.clamp(100.0, 1200.0), sender));
    receiver.await.map_err(|_| "The picture was given up".to_owned())?
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub async fn take(_html: String, _width: f64, _height: f64) -> Result<String, String> {
    Err("Pictures of pages aren't available on this device".to_owned())
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod apple {
    use std::ffi::c_void;

    use base64::Engine;
    use block2::RcBlock;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyClass, AnyObject};
    use objc2::{MainThreadMarker, msg_send};
    use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};
    use tokio::sync::oneshot::Sender;

    type Answer = Sender<Result<String, String>>;

    /// Between looks at whether the page has loaded, in milliseconds, and how many looks it gets.
    const LOOK: i64 = 100;
    const LOOKS: u32 = 60;
    /// What a loaded page gets to draw itself: its scripts run, a chart lays out.
    const SETTLE: i64 = 500;

    /// Runs `work` on the main queue after `delay` milliseconds.
    pub fn on_main(delay: i64, work: impl FnOnce() + 'static) {
        #[repr(C)]
        struct Queue([u8; 0]);
        unsafe extern "C" {
            static _dispatch_main_q: Queue;
            fn dispatch_time(when: u64, delta: i64) -> u64;
            fn dispatch_after_f(when: u64, queue: *const Queue, context: *mut c_void, work: extern "C" fn(*mut c_void));
        }
        type Work = Box<dyn FnOnce()>;
        extern "C" fn run(context: *mut c_void) {
            // SAFETY: the box made below, which the queue hands over once.
            let work = unsafe { Box::from_raw(context.cast::<Work>()) };
            work();
        }
        let context = Box::into_raw(Box::new(Box::new(work) as Work)).cast();
        // SAFETY: libdispatch's own queue and functions; `run` takes `context` back exactly once.
        unsafe { dispatch_after_f(dispatch_time(0, delay * 1_000_000), &raw const _dispatch_main_q, context, run) };
    }

    /// WebKit's class of that name. WebKit loads with the first page, as NSH's own web view does.
    fn webkit(name: &std::ffi::CStr) -> Result<&'static AnyClass, String> {
        // SAFETY: a system framework, which stays loaded.
        unsafe { libc::dlopen(c"/System/Library/Frameworks/WebKit.framework/WebKit".as_ptr(), libc::RTLD_LAZY) };
        AnyClass::get(name).ok_or_else(|| "WebKit isn't available".to_owned())
    }

    pub fn start(html: &str, width: f64, height: f64, answer: Answer) {
        match open(html, width, height) {
            Ok(view) => look(view, LOOKS, answer),
            Err(error) => drop(answer.send(Err(error))),
        }
    }

    fn open(html: &str, width: f64, height: f64) -> Result<Retained<AnyObject>, String> {
        MainThreadMarker::new().ok_or("Pages are drawn on the main thread")?;
        let (configuration, store, view) = (webkit(c"WKWebViewConfiguration")?, webkit(c"WKWebsiteDataStore")?, webkit(c"WKWebView")?);
        let frame = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(width, height));
        // SAFETY: WebKit's constructors and setters with the types they take, on the main thread.
        unsafe {
            let configuration: Retained<AnyObject> = msg_send![configuration, new];
            let store: Retained<AnyObject> = msg_send![store, nonPersistentDataStore];
            let _: () = msg_send![&*configuration, setWebsiteDataStore: &*store];
            let view: objc2::rc::Allocated<AnyObject> = msg_send![view, alloc];
            let view: Retained<AnyObject> = msg_send![view, initWithFrame: frame, configuration: &*configuration];
            let none: Option<&AnyObject> = None;
            let _: Option<Retained<AnyObject>> = msg_send![&*view, loadHTMLString: &*NSString::from_str(html), baseURL: none];
            Ok(view)
        }
    }

    /// Waits for the page to load, then lets it settle and takes its picture.
    fn look(view: Retained<AnyObject>, left: u32, answer: Answer) {
        on_main(LOOK, move || {
            // SAFETY: a getter, on the main thread.
            let loading: bool = unsafe { msg_send![&*view, isLoading] };
            if !loading {
                on_main(SETTLE, move || shoot(view, answer));
            } else if left > 0 {
                look(view, left - 1, answer);
            } else {
                let _ = answer.send(Err("The page took too long to load".to_owned()));
            }
        });
    }

    fn shoot(view: Retained<AnyObject>, answer: Answer) {
        let answer = std::cell::Cell::new(Some(answer));
        // The web view stays until its picture is taken.
        let held = view.clone();
        let done = RcBlock::new(move |image: *mut AnyObject, _error: *mut AnyObject| {
            let _ = &held;
            // SAFETY: the image WebKit answers with, or null.
            let picture = unsafe { image.as_ref() }.and_then(png).ok_or_else(|| "The page couldn't be drawn".to_owned());
            if let Some(answer) = answer.take() {
                let _ = answer.send(picture.map(|png| format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png))));
            }
        });
        let none: Option<&AnyObject> = None;
        // SAFETY: WebKit copies the block and calls it once, on the main thread.
        let _: () = unsafe { msg_send![&*view, takeSnapshotWithConfiguration: none, completionHandler: &*done] };
    }

    #[cfg(target_os = "ios")]
    fn png(image: &AnyObject) -> Option<Vec<u8>> {
        unsafe extern "C-unwind" {
            fn UIImagePNGRepresentation(image: &AnyObject) -> *mut AnyObject;
        }
        // SAFETY: UIKit's own function; it answers with autoreleased data, or null.
        bytes(unsafe { Retained::retain(UIImagePNGRepresentation(image)) }?)
    }

    #[cfg(target_os = "macos")]
    fn png(image: &AnyObject) -> Option<Vec<u8>> {
        /// `NSBitmapImageFileTypePNG`.
        const PNG: usize = 4;
        // SAFETY: AppKit's getters and class methods, with the types they take.
        unsafe {
            let tiff: Option<Retained<AnyObject>> = msg_send![image, TIFFRepresentation];
            let bitmap: Option<Retained<AnyObject>> = msg_send![AnyClass::get(c"NSBitmapImageRep")?, imageRepWithData: &*tiff?];
            let properties: Retained<AnyObject> = msg_send![objc2::class!(NSDictionary), dictionary];
            let data: Option<Retained<AnyObject>> = msg_send![&*bitmap?, representationUsingType: PNG, properties: &*properties];
            bytes(data?)
        }
    }

    fn bytes(data: Retained<AnyObject>) -> Option<Vec<u8>> {
        // SAFETY: `data` is an NSData, whose bytes stay while it does; they are copied here.
        unsafe {
            let length: usize = msg_send![&*data, length];
            let start: *const c_void = msg_send![&*data, bytes];
            (!start.is_null() && length > 0).then(|| std::slice::from_raw_parts(start.cast::<u8>(), length).to_vec())
        }
    }
}
