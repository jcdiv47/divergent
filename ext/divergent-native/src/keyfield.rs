//! The secure key field: a native secure text field (`NSSecureTextField` on the Mac, a secure `UITextField` on
//! iPhone and iPad) that saves what is typed into it straight to the Keychain. The key never reaches JavaScript: the
//! UI only hears whether the field holds anything, that Return was pressed, and whether a save worked
//! (docs/architecture/trust.md "Secrets").
//!
//! Props: `service` (the key's service), `purpose` (`kit`: the key is for the setup kit being made, held in Rust until
//! the kit is sealed, never written to this device's Keychain; `relay`: the relay's token for Settings → Devices),
//! `origin` (for an MCP server's token, the address it is bound to), `placeholder`, `label` (for screen readers), `fontSize`, `returnKey`
//! (`done` or `go`, iOS). Events: `filled` `{ filled }`, `editing` `{ active }`, `submit`, `saved` `{ service }`,
//! `failed` `{ message }`. Commands: `save` (authenticates unless it is the first key, then stores it), `clear`.
//! With `focusable` on its element it is a Tab stop, and `ref.focus()` puts the caret in it.

/// The name TSX declares it under (`nativeComponent`).
pub const NAME: &str = "divergent.key-field";

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub use imp::make;

/// Stores `value` as `service`'s key off the main thread, then reports the outcome with `emit`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn save(service: String, origin: String, purpose: String, value: String, emit: impl Fn(&str, nsh_core::JsonValue) + Send + 'static) {
    if purpose == "kit" {
        let value = zeroize::Zeroizing::new(value);
        match crate::kit::custody().draft_key(&service, &value) {
            Ok(()) => emit("saved", serde_json::json!({ "service": service })),
            Err(message) => emit("failed", serde_json::json!({ "message": message })),
        }
        return;
    }
    crate::host::runtime().spawn(async move {
        let stored = if purpose == "relay" {
            crate::store_relay_token(&value).await
        } else {
            crate::store_key(&service, &value, Some(origin.as_str()).filter(|o| !o.is_empty())).await
        };
        match stored {
            Ok(()) => emit("saved", serde_json::json!({ "service": service })),
            Err(message) => emit("failed", serde_json::json!({ "message": message })),
        }
    });
}

#[cfg(target_os = "macos")]
mod imp {
    use std::cell::Cell;

    use nsh_core::JsonValue;
    use nsh_platform_macos::{ComponentContext, FocusDirection, NativeComponent};
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject, Sel};
    use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
    use objc2_app_kit::{
        NSColor, NSControl, NSControlTextEditingDelegate, NSFocusRingType, NSFont, NSResponder, NSSecureTextField,
        NSTextField, NSTextFieldDelegate, NSTextView, NSView,
    };
    use objc2_foundation::{NSNotification, NSObject, NSObjectProtocol, NSRect, NSSize, NSString};

    pub struct Ivars {
        context: ComponentContext,
        filled: Cell<bool>,
        editing: Cell<bool>,
    }

    define_class!(
        /// A borderless secure field: the TSX container around it draws the well, the border and the focus state.
        #[unsafe(super(NSSecureTextField, NSTextField, NSControl, NSView, NSResponder, NSObject))]
        #[thread_kind = MainThreadOnly]
        #[ivars = Ivars]
        #[name = "DivergentKeyField"]
        struct Field;

        unsafe impl NSObjectProtocol for Field {}

        unsafe impl NSControlTextEditingDelegate for Field {
            #[unsafe(method(controlTextDidChange:))]
            fn control_text_did_change(&self, _notification: &NSNotification) {
                self.report_filled();
            }

            #[unsafe(method(controlTextDidEndEditing:))]
            fn control_text_did_end_editing(&self, _notification: &NSNotification) {
                self.report_editing(false);
            }

            /// Tab and Shift-Tab leave the field for the app's next or previous stop, not AppKit's.
            #[unsafe(method(control:textView:doCommandBySelector:))]
            fn control_do_command(&self, _control: &NSControl, _editor: &NSTextView, command: Sel) -> bool {
                let (next, previous) = (command == sel!(insertTab:), command == sel!(insertBacktab:));
                if next {
                    self.ivars().context.focus_next();
                } else if previous {
                    self.ivars().context.focus_previous();
                }
                next || previous
            }
        }

        unsafe impl NSTextFieldDelegate for Field {}

        impl Field {
            #[unsafe(method(becomeFirstResponder))]
            fn become_first_responder(&self) -> bool {
                // SAFETY: the superclass's own implementation, on the main thread.
                let became: bool = unsafe { msg_send![super(self), becomeFirstResponder] };
                if became {
                    self.report_editing(true);
                }
                became
            }

            /// Return (the field's action).
            #[unsafe(method(divergentSubmit:))]
            fn submit(&self, _sender: Option<&AnyObject>) {
                self.ivars().context.emit("submit", JsonValue::Null);
            }
        }
    );

    impl Field {
        fn report_filled(&self) {
            let filled = self.stringValue().length() > 0;
            if self.ivars().filled.replace(filled) != filled {
                self.ivars().context.emit("filled", serde_json::json!({ "filled": filled }));
            }
        }

        fn report_editing(&self, active: bool) {
            if self.ivars().editing.replace(active) != active {
                self.ivars().context.emit("editing", serde_json::json!({ "active": active }));
            }
        }
    }

    pub struct KeyField {
        field: Retained<Field>,
        service: String,
        origin: String,
        purpose: String,
        placeholder: String,
        size: Cell<f64>,
    }

    impl KeyField {
        /// The placeholder in the system's placeholder color: a secure field draws a plain placeholder string in its
        /// text color.
        fn set_placeholder(&self) {
            // SAFETY: Foundation and AppKit constructors and the cell's setter; every object is retained for the call.
            unsafe {
                let text = NSString::from_str(&self.placeholder);
                let color = NSColor::placeholderTextColor();
                let font = NSFont::systemFontOfSize(self.size.get());
                let keys: [&AnyObject; 2] = [&NSString::from_str("NSColor"), &NSString::from_str("NSFont")];
                let values: [&AnyObject; 2] = [&color, &font];
                let attributes: Retained<AnyObject> =
                    msg_send![objc2::class!(NSDictionary), dictionaryWithObjects: values.as_ptr(), forKeys: keys.as_ptr(), count: 2usize];
                let string: objc2::rc::Allocated<AnyObject> = msg_send![objc2::class!(NSAttributedString), alloc];
                let string: Retained<AnyObject> = msg_send![string, initWithString: &*text, attributes: &*attributes];
                let _: () = msg_send![&*self.field, setPlaceholderAttributedString: &*string];
            }
        }

        fn set_font_size(&self, size: f64) {
            self.size.set(size);
            self.field.setFont(Some(&NSFont::systemFontOfSize(size)));
            self.set_placeholder();
            // SAFETY: an NSView getter.
            let natural: NSSize = unsafe { msg_send![&*self.field, intrinsicContentSize] };
            self.field.ivars().context.set_size(120.0, natural.height.max(size * 1.25) as f32);
        }
    }

    /// Makes a key field (the factory registered as [`super::NAME`]).
    pub fn make(context: ComponentContext) -> Box<dyn NativeComponent> {
        let mtm = MainThreadMarker::new().expect("native components are made on the main thread");
        let this = Field::alloc(mtm).set_ivars(Ivars { context, filled: Cell::new(false), editing: Cell::new(false) });
        // SAFETY: NSSecureTextField's designated initializer.
        let field: Retained<Field> = unsafe { msg_send![super(this), initWithFrame: NSRect::ZERO] };
        field.setBezeled(false);
        field.setBordered(false);
        field.setDrawsBackground(false);
        field.setFocusRingType(NSFocusRingType::None);
        field.setTextColor(Some(&NSColor::labelColor()));
        // SAFETY: target and delegate are weak; the field is both, and outlives neither role.
        unsafe {
            field.setDelegate(Some(ProtocolObject::from_ref(&*field)));
            let target: &AnyObject = &field;
            field.setTarget(Some(target));
            field.setAction(Some(sel!(divergentSubmit:)));
            let cell: Option<Retained<AnyObject>> = msg_send![&*field, cell];
            if let Some(cell) = cell {
                let _: () = msg_send![&*cell, setScrollable: true];
                let _: () = msg_send![&*cell, setWraps: false];
                let _: () = msg_send![&*cell, setUsesSingleLineMode: true];
            }
        }
        let component = KeyField { field, service: String::new(), origin: String::new(), purpose: String::new(), placeholder: String::new(), size: Cell::new(13.0) };
        component.set_font_size(13.0);
        Box::new(component)
    }

    impl NativeComponent for KeyField {
        fn view(&self) -> Retained<NSView> {
            let field: Retained<NSSecureTextField> = Retained::into_super(self.field.clone());
            Retained::into_super(Retained::into_super(Retained::into_super(field)))
        }

        fn set_prop(&mut self, name: &str, value: Option<&JsonValue>) {
            match name {
                "service" => self.service = value.and_then(|v| v.as_str()).unwrap_or_default().to_owned(),
                "origin" => self.origin = value.and_then(|v| v.as_str()).unwrap_or_default().to_owned(),
                "purpose" => self.purpose = value.and_then(|v| v.as_str()).unwrap_or_default().to_owned(),
                "placeholder" => {
                    self.placeholder = value.and_then(|v| v.as_str()).unwrap_or_default().to_owned();
                    self.set_placeholder();
                }
                "label" => {
                    let text = value.and_then(|v| v.as_str()).map(NSString::from_str);
                    // SAFETY: NSAccessibility's label setter.
                    let _: () = unsafe { msg_send![&*self.field, setAccessibilityLabel: text.as_deref()] };
                }
                "fontSize" => self.set_font_size(value.and_then(|v| v.as_f64()).unwrap_or(13.0)),
                _ => {}
            }
        }

        fn command(&mut self, name: &str, _args: &JsonValue) {
            match name {
                "save" => {
                    let context = self.field.ivars().context.clone();
                    super::save(self.service.clone(), self.origin.clone(), self.purpose.clone(), self.field.stringValue().to_string(), move |event, data| {
                        context.emit(event, data)
                    });
                }
                "clear" => {
                    self.field.setStringValue(&NSString::new());
                    self.field.report_filled();
                }
                _ => {}
            }
        }

        fn focus(&mut self, _direction: FocusDirection) -> bool {
            // SAFETY: NSView's window and NSWindow's first responder, on the main thread.
            unsafe {
                let window: Option<Retained<AnyObject>> = msg_send![&*self.field, window];
                window.is_some_and(|window| msg_send![&*window, makeFirstResponder: &*self.field])
            }
        }
    }
}

#[cfg(target_os = "ios")]
mod imp {
    use std::cell::Cell;

    use nsh_core::JsonValue;
    use nsh_platform_ios::{ComponentContext, FocusDirection, NativeComponent};
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
    use objc2_foundation::{NSObject, NSObjectProtocol, NSString};
    use objc2_ui_kit::{
        UIColor, UIControlEvents, UIFont, UIReturnKeyType, UITextAutocapitalizationType, UITextAutocorrectionType,
        UITextField, UITextFieldDelegate, UITextInputTraits, UITextSmartDashesType, UITextSmartQuotesType,
        UITextSpellCheckingType, UIView,
    };

    pub struct Ivars {
        context: ComponentContext,
        filled: Cell<bool>,
    }

    define_class!(
        /// The field's delegate and target: reports focus, Return and whether it holds anything.
        #[unsafe(super(NSObject))]
        #[thread_kind = MainThreadOnly]
        #[ivars = Ivars]
        #[name = "DivergentKeyFieldDelegate"]
        struct Delegate;

        unsafe impl NSObjectProtocol for Delegate {}

        unsafe impl UITextFieldDelegate for Delegate {
            #[unsafe(method(textFieldDidBeginEditing:))]
            fn did_begin_editing(&self, _field: &UITextField) {
                self.ivars().context.emit("editing", serde_json::json!({ "active": true }));
            }

            #[unsafe(method(textFieldDidEndEditing:))]
            fn did_end_editing(&self, _field: &UITextField) {
                self.ivars().context.emit("editing", serde_json::json!({ "active": false }));
            }

            #[unsafe(method(textFieldShouldReturn:))]
            fn should_return(&self, _field: &UITextField) -> bool {
                self.ivars().context.emit("submit", JsonValue::Null);
                false
            }
        }

        impl Delegate {
            #[unsafe(method(divergentEditingChanged:))]
            fn editing_changed(&self, field: &UITextField) {
                self.report_filled(field);
            }
        }
    );

    impl Delegate {
        fn report_filled(&self, field: &UITextField) {
            let filled = field.text().is_some_and(|t| t.length() > 0);
            if self.ivars().filled.replace(filled) != filled {
                self.ivars().context.emit("filled", serde_json::json!({ "filled": filled }));
            }
        }
    }

    /// Sets one of the field's text input traits (an NSInteger enum). UITextField forwards these to its traits object,
    /// so they are sent unchecked: objc2's debug check looks the method up on the class and finds none.
    ///
    /// # Safety
    /// `selector` must be a UITextInputTraits setter taking an NSInteger.
    unsafe fn set_trait(field: &UITextField, selector: objc2::runtime::Sel, value: isize) {
        // SAFETY: objc_msgSend called with the setter's own signature.
        unsafe {
            let send: unsafe extern "C-unwind" fn(*const UITextField, objc2::runtime::Sel, isize) =
                std::mem::transmute::<*const (), _>(objc2::ffi::objc_msgSend as *const ());
            send(field, selector, value);
        }
    }

    pub struct KeyField {
        field: Retained<UITextField>,
        delegate: Retained<Delegate>,
        service: String,
        origin: String,
        purpose: String,
    }

    /// Makes a key field (the factory registered as [`super::NAME`]).
    pub fn make(context: ComponentContext) -> Box<dyn NativeComponent> {
        let mtm = MainThreadMarker::new().expect("native components are made on the main thread");
        let delegate: Retained<Delegate> = {
            let this = Delegate::alloc(mtm).set_ivars(Ivars { context, filled: Cell::new(false) });
            // SAFETY: NSObject's initializer.
            unsafe { msg_send![super(this), init] }
        };
        let field = UITextField::new(mtm);
        field.setSecureTextEntry(true);
        // SAFETY: UITextInputTraits setters taking an NSInteger enum.
        unsafe {
            set_trait(&field, sel!(setAutocapitalizationType:), UITextAutocapitalizationType::None.0);
            set_trait(&field, sel!(setAutocorrectionType:), UITextAutocorrectionType::No.0);
            set_trait(&field, sel!(setSpellCheckingType:), UITextSpellCheckingType::No.0);
            set_trait(&field, sel!(setSmartQuotesType:), UITextSmartQuotesType::No.0);
            set_trait(&field, sel!(setSmartDashesType:), UITextSmartDashesType::No.0);
            set_trait(&field, sel!(setReturnKeyType:), UIReturnKeyType::Done.0);
        }
        field.setTextColor(Some(&UIColor::labelColor()));
        field.setFont(Some(&UIFont::systemFontOfSize(16.0)));
        field.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        // SAFETY: the target is weak; the component keeps the delegate alive as long as the field.
        unsafe {
            field.addTarget_action_forControlEvents(
                Some(&delegate),
                sel!(divergentEditingChanged:),
                UIControlEvents::EditingChanged,
            );
        }
        Box::new(KeyField { field, delegate, service: String::new(), origin: String::new(), purpose: String::new() })
    }

    impl NativeComponent for KeyField {
        fn view(&self) -> &UIView {
            &self.field
        }

        fn set_prop(&mut self, name: &str, value: Option<&JsonValue>) {
            match name {
                "service" => self.service = value.and_then(|v| v.as_str()).unwrap_or_default().to_owned(),
                "origin" => self.origin = value.and_then(|v| v.as_str()).unwrap_or_default().to_owned(),
                "purpose" => self.purpose = value.and_then(|v| v.as_str()).unwrap_or_default().to_owned(),
                "placeholder" => {
                    let text = value.and_then(|v| v.as_str()).map(NSString::from_str);
                    self.field.setPlaceholder(text.as_deref());
                }
                "label" => {
                    let text = value.and_then(|v| v.as_str()).map(NSString::from_str);
                    // SAFETY: UIAccessibility's label setter.
                    let _: () = unsafe { msg_send![&*self.field, setAccessibilityLabel: text.as_deref()] };
                }
                "fontSize" => {
                    let size = value.and_then(|v| v.as_f64()).unwrap_or(16.0);
                    self.field.setFont(Some(&UIFont::systemFontOfSize(size)));
                }
                "returnKey" => {
                    let key = match value.and_then(|v| v.as_str()) {
                        Some("go") => UIReturnKeyType::Go,
                        _ => UIReturnKeyType::Done,
                    };
                    // SAFETY: UITextInputTraits' return key setter.
                    unsafe { set_trait(&self.field, sel!(setReturnKeyType:), key.0) };
                }
                _ => {}
            }
        }

        fn command(&mut self, name: &str, _args: &JsonValue) {
            match name {
                "save" => {
                    let value = self.field.text().map(|t| t.to_string()).unwrap_or_default();
                    let context = self.delegate.ivars().context.clone();
                    super::save(self.service.clone(), self.origin.clone(), self.purpose.clone(), value, move |event, data| context.emit(event, data));
                }
                "clear" => {
                    self.field.setText(None);
                    self.delegate.report_filled(&self.field);
                }
                _ => {}
            }
        }

        fn focus(&mut self, _direction: FocusDirection) -> bool {
            self.field.becomeFirstResponder()
        }

        fn blur(&mut self) {
            self.field.resignFirstResponder();
        }
    }
}
