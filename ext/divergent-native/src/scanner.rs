//! The pairing code scanner on iPhone and iPad (docs/architecture/devices.md "Pairing"): the back camera's picture, which
//! reads QR codes as they come into view. Nothing of the picture is kept or leaves the view, and only a pairing code's
//! text does: any other code is reported as one, without what it says.
//!
//! It asks for the camera as it appears, and lets go of it as it goes. Props: `label` (for screen readers). Events:
//! `state` `{ state: "scanning" | "denied" | "unavailable" }`, `code` `{ text }`, `other`, for a code of something else.

/// The name TSX declares it under (`nativeComponent`).
pub const NAME: &str = "divergent.code-scanner";

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use block2::RcBlock;
use dispatch2::{DispatchQueue, DispatchRetained};
use nsh_core::JsonValue;
use nsh_platform_ios::{ComponentContext, NativeComponent};
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send};
use objc2_av_foundation::{
    AVAuthorizationStatus, AVCaptureConnection, AVCaptureDevice, AVCaptureDeviceInput, AVCaptureMetadataOutput,
    AVCaptureMetadataOutputObjectsDelegate, AVCaptureOutput, AVCaptureSession, AVCaptureVideoPreviewLayer,
    AVLayerVideoGravityResizeAspectFill, AVMediaTypeVideo, AVMetadataMachineReadableCodeObject, AVMetadataObject,
    AVMetadataObjectTypeQRCode,
};
use objc2_foundation::{NSArray, NSObjectProtocol, NSRect, NSString};
use objc2_ui_kit::{UIResponder, UIView};

/// What a pairing code starts with: a Mac hub's, a space's, and a new-device link.
const PAIRING: [&str; 3] = ["divergent://pair?", "divergent://pair#", "divergent://recover#"];

pub struct Ivars {
    context: ComponentContext,
    preview: Retained<AVCaptureVideoPreviewLayer>,
    /// The code seen last: one held in view is reported once.
    last: RefCell<String>,
}

define_class!(
    /// Shows the camera's picture, filling the view, and hears of the codes in it.
    #[unsafe(super(UIView, UIResponder, objc2_foundation::NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = Ivars]
    #[name = "DivergentCodeScanner"]
    struct View;

    unsafe impl NSObjectProtocol for View {}

    unsafe impl AVCaptureMetadataOutputObjectsDelegate for View {
        #[unsafe(method(captureOutput:didOutputMetadataObjects:fromConnection:))]
        fn did_output(&self, _output: &AVCaptureOutput, objects: &NSArray<AVMetadataObject>, _connection: &AVCaptureConnection) {
            for object in objects {
                let Ok(code) = object.downcast::<AVMetadataMachineReadableCodeObject>() else { continue };
                // SAFETY: a getter of a code the system just read.
                if let Some(text) = unsafe { code.stringValue() } {
                    self.saw(text.to_string());
                }
            }
        }
    }

    impl View {
        #[unsafe(method(layoutSubviews))]
        fn layout_subviews(&self) {
            // SAFETY: the superclass's own implementation, on the main thread.
            let _: () = unsafe { msg_send![super(self), layoutSubviews] };
            self.fit();
        }
    }
);

impl View {
    fn saw(&self, text: String) {
        if *self.ivars().last.borrow() == text {
            return;
        }
        if PAIRING.iter().any(|start| text.starts_with(start)) {
            self.ivars().context.emit("code", serde_json::json!({ "text": text }));
        } else {
            self.ivars().context.emit("other", JsonValue::Null);
        }
        self.ivars().last.replace(text);
    }

    /// The picture fills the view, upright however the device is held.
    fn fit(&self) {
        // SAFETY: UIKit, Core Animation and AVFoundation getters and setters on the main thread; an angle is set only
        // where the connection takes it.
        unsafe {
            let bounds: NSRect = msg_send![self, bounds];
            let transaction = objc2::class!(CATransaction);
            let _: () = msg_send![transaction, begin];
            let _: () = msg_send![transaction, setDisableActions: true];
            let _: () = msg_send![&*self.ivars().preview, setFrame: bounds];
            let _: () = msg_send![transaction, commit];
            let window: Option<Retained<AnyObject>> = msg_send![self, window];
            let scene: Option<Retained<AnyObject>> = window.and_then(|w| msg_send![&*w, windowScene]);
            let orientation: isize = scene.map_or(1, |s| msg_send![&*s, interfaceOrientation]);
            // The camera's own picture is upright with the device on its left side (UIInterfaceOrientationLandscapeRight).
            let angle = match orientation {
                2 => 270.0,
                3 => 0.0,
                4 => 180.0,
                _ => 90.0,
            };
            if let Some(connection) = self.ivars().preview.connection()
                && connection.isVideoRotationAngleSupported(angle)
            {
                connection.setVideoRotationAngle(angle);
            }
        }
    }
}

/// Something on its way to the queue that uses it: a camera session, or what the main queue runs.
struct Carried<T>(T);
// SAFETY: a session may be used from any queue, and this one's is used from one at a time ([`CodeScanner::queue`]); what
// is for the main queue is only touched there.
unsafe impl<T> Send for Carried<T> {}

impl<T> Carried<T> {
    fn get(&self) -> &T {
        &self.0
    }
}

/// What starting the camera needs, on whichever thread the system answers.
struct Held {
    session: Retained<AVCaptureSession>,
    /// Some until this is dropped.
    view: Option<Retained<View>>,
}

// SAFETY: as [`Carried`]: the session is used on its own queue, and the view only on the main one, but for being named as
// the codes' delegate, which any thread may do. Its last reference is let go of on the main queue, below.
unsafe impl Send for Held {}
unsafe impl Sync for Held {}

impl Drop for Held {
    fn drop(&mut self) {
        let view = self.view.take();
        on_main(move || drop(view));
    }
}

pub struct CodeScanner {
    view: Retained<View>,
    session: Retained<AVCaptureSession>,
    /// Starting and stopping the camera takes a while: never on the main thread.
    queue: DispatchRetained<DispatchQueue>,
    gone: Arc<AtomicBool>,
}

/// Makes a scanner (the factory registered as [`NAME`]).
pub fn make(context: ComponentContext) -> Box<dyn NativeComponent> {
    let mtm = MainThreadMarker::new().expect("native components are made on the main thread");
    // SAFETY: AVFoundation constructors; the layer is retained by the view's own.
    let (session, view) = unsafe {
        let session = AVCaptureSession::new();
        let preview = AVCaptureVideoPreviewLayer::layerWithSession(&session);
        if let Some(fill) = AVLayerVideoGravityResizeAspectFill {
            preview.setVideoGravity(fill);
        }
        let this = View::alloc(mtm).set_ivars(Ivars { context: context.clone(), preview: preview.clone(), last: RefCell::default() });
        let view: Retained<View> = msg_send![super(this), initWithFrame: NSRect::ZERO];
        let layer: Retained<AnyObject> = msg_send![&*view, layer];
        let _: () = msg_send![&*layer, addSublayer: &*preview];
        // One thing to a screen reader, named by `label`.
        let _: () = msg_send![&*view, setIsAccessibilityElement: true];
        (session, view)
    };
    let scanner = CodeScanner { view, session, queue: DispatchQueue::new("dev.divergent.code-scanner", None), gone: Arc::default() };
    scanner.ask(context);
    Box::new(scanner)
}

impl CodeScanner {
    /// Starts the camera once it may be used, asking for it the first time.
    fn ask(&self, context: ComponentContext) {
        // SAFETY: the system's constant and class methods; the handler may run on any thread, and what it holds may too.
        unsafe {
            let Some(video) = AVMediaTypeVideo else { return state(&context, "unavailable") };
            match AVCaptureDevice::authorizationStatusForMediaType(video) {
                // Before asking: a device with no camera (the Simulator) has nothing to ask for.
                _ if AVCaptureDevice::defaultDeviceWithMediaType(video).is_none() => state(&context, "unavailable"),
                AVAuthorizationStatus::Authorized => self.start(context),
                AVAuthorizationStatus::NotDetermined => {
                    let start = self.starter(context.clone());
                    let answered = RcBlock::new(move |granted: Bool| {
                        if granted.as_bool() {
                            start();
                        } else {
                            state(&context, "denied");
                        }
                    });
                    AVCaptureDevice::requestAccessForMediaType_completionHandler(video, &answered);
                }
                _ => state(&context, "denied"),
            }
        }
    }

    fn start(&self, context: ComponentContext) {
        self.starter(context)();
    }

    /// What starts the camera, from any thread, unless the scanner is gone by then.
    fn starter(&self, context: ComponentContext) -> impl Fn() + 'static {
        let (queue, gone) = (self.queue.clone(), self.gone.clone());
        let held = Arc::new(Held { session: self.session.clone(), view: Some(self.view.clone()) });
        move || {
            let (held, gone, context) = (held.clone(), gone.clone(), context.clone());
            queue.exec_async(move || {
                if gone.load(Ordering::SeqCst) {
                    return;
                }
                let started = held.view.as_ref().is_some_and(|view| configure(&held.session, view));
                if started {
                    // SAFETY: on the session's own queue, as starting blocks.
                    unsafe { held.session.startRunning() };
                }
                on_main(move || {
                    state(&context, if started { "scanning" } else { "unavailable" });
                    // The picture has its connection now: turn it upright.
                    if let Some(view) = &held.view {
                        view.fit();
                    }
                });
            });
        }
    }
}

/// Runs `then` on the main queue, where what it holds is let go of too.
fn on_main(then: impl FnOnce() + 'static) {
    let then = Carried(then);
    DispatchQueue::main().exec_async(move || {
        let then = then;
        (then.0)();
    });
}

fn state(context: &ComponentContext, state: &str) {
    context.emit("state", serde_json::json!({ "state": state }));
}

/// Joins the camera to the session, and the session's codes to the view. Resolves whether it could.
fn configure(session: &AVCaptureSession, view: &View) -> bool {
    // SAFETY: on the session's own queue; each part is added only when the session takes it, and QR codes are asked for
    // only once the output is in the session and offers them, as AVFoundation requires.
    unsafe {
        let Some(video) = AVMediaTypeVideo else { return false };
        let qr = AVMetadataObjectTypeQRCode;
        let Some(input) = AVCaptureDevice::defaultDeviceWithMediaType(video).and_then(|camera| AVCaptureDeviceInput::deviceInputWithDevice_error(&camera).ok()) else {
            return false;
        };
        let output = AVCaptureMetadataOutput::new();
        if !session.canAddInput(&input) || !session.canAddOutput(&output) {
            return false;
        }
        session.beginConfiguration();
        session.addInput(&input);
        session.addOutput(&output);
        let reads = output.availableMetadataObjectTypes().containsObject(qr);
        if reads {
            output.setMetadataObjectsDelegate_queue(Some(ProtocolObject::from_ref(view)), Some(DispatchQueue::main()));
            output.setMetadataObjectTypes(Some(&NSArray::from_slice(&[qr])));
        }
        session.commitConfiguration();
        reads
    }
}

impl Drop for CodeScanner {
    fn drop(&mut self) {
        self.gone.store(true, Ordering::SeqCst);
        let session = Carried(self.session.clone());
        self.queue.exec_async(move || {
            let session = session;
            // SAFETY: on the session's own queue, as stopping blocks; stopping one that isn't running does nothing.
            unsafe { session.get().stopRunning() };
        });
    }
}

impl NativeComponent for CodeScanner {
    fn view(&self) -> &UIView {
        &self.view
    }

    fn set_prop(&mut self, name: &str, value: Option<&JsonValue>) {
        if name == "label" {
            let text = value.and_then(|v| v.as_str()).map(NSString::from_str);
            // SAFETY: UIAccessibility's label setter.
            let _: () = unsafe { msg_send![&*self.view, setAccessibilityLabel: text.as_deref()] };
        }
    }

    fn command(&mut self, _name: &str, _args: &JsonValue) {}
}
