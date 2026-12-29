//! The secure key field: a native secure text field (`NSSecureTextField` on the Mac, a secure `UITextField` on
//! iPhone and iPad, a password `EditText` on Android) whose text goes from here to the space (docs/architecture/server.md
//! "Client protocol", `secret`). The key never reaches JavaScript: the
//! UI only hears whether the field holds anything, that Return was pressed, and whether a save worked
//! (docs/architecture/trust.md "Secrets").
//!
//! Props: `service` (the key's service),
//! `origin` (for an MCP server's token, the address it is bound to), `placeholder`, `label` (for screen readers), `fontSize`, `returnKey`
//! (`done` or `go`, iOS and Android), `color`, `hintColor` and `caretColor` (`#rrggbbaa`, Android, whose views don't
//! follow the app's appearance by themselves). Events: `filled` `{ filled }`, `editing` `{ active }`, `submit`, `saved` `{ service }`,
//! `failed` `{ message }`. Commands: `save`, `clear`.
//! With `focusable` on its element it is a Tab stop, and `ref.focus()` puts the caret in it.

/// The name TSX declares it under (`nativeComponent`).
pub const NAME: &str = "divergent.key-field";

#[cfg(any(target_os = "macos", target_os = "ios", target_os = "android"))]
pub use imp::make;

/// Where a typed key goes: to the space, from this side, once the owner authenticated (docs/architecture/trust.md
/// "Secrets"). The space tries a model key first; one that is refused changes nothing.
#[cfg(any(target_os = "macos", target_os = "ios", target_os = "android"))]
fn save(service: String, origin: String, _purpose: String, value: String, emit: impl Fn(&str, nsh_core::JsonValue) + Send + 'static) {
    let value = zeroize::Zeroizing::new(value);
    // It waits for the person and the server.
    std::thread::spawn(move || match send(&service, &origin, value.trim()) {
        Ok(()) => emit("saved", serde_json::json!({ "service": service })),
        Err(message) => emit("failed", serde_json::json!({ "message": message })),
    });
}

#[cfg(any(target_os = "macos", target_os = "ios", target_os = "android"))]
fn send(service: &str, origin: &str, key: &str) -> Result<(), String> {
    // An MCP server's token can have its scheme before it.
    let token = !origin.is_empty();
    if key.is_empty() {
        return Err("Paste the key first.".into());
    }
    if !key.bytes().all(|byte| byte.is_ascii_graphic() || token && byte == b' ') {
        return Err("That doesn't look like a key: it has spaces or line breaks in it.".into());
    }
    #[cfg(tailcat)]
    {
        let reason = if token { crate::reason::reason("saveToken", &[("address", origin)]) } else { crate::reason::reason("saveKey", &[("service", crate::space::service_name(service))]) };
        if crate::space::get()?.set_key(service, token.then_some(origin), Some(key), &reason)? { Ok(()) } else { Err("Authentication was cancelled".into()) }
    }
    #[cfg(not(tailcat))]
    {
        let _ = service;
        Err(crate::NO_TUNNEL.into())
    }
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

#[cfg(target_os = "android")]
mod imp {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use nsh::jni::JNIEnv;
    use nsh::jni::errors::Result;
    use nsh::jni::objects::{GlobalRef, JObject, JString, JValue};
    use nsh::proxy::{self, Proxy};
    use nsh::{ComponentContext, FocusDirection, NativeComponent};
    use nsh_core::JsonValue;

    /// `InputType`: a password, without suggestions.
    const PASSWORD: i32 = 0x1 | 0x80 | 0x80000;
    const IME_GO: i32 = 2;
    const IME_DONE: i32 = 6;
    /// `EditorInfo`: the keyboard learns nothing from the field, and never covers the screen with an editor of its own.
    const IME_PRIVATE: i32 = 0x0100_0000 | 0x1000_0000;
    /// `View.IMPORTANT_FOR_AUTOFILL_NO`: asks autofill services not to keep the key. Some systems offer them the field
    /// all the same.
    const NO_AUTOFILL: i32 = 2;
    const SP: i32 = 2;

    pub struct KeyField {
        field: GlobalRef,
        context: ComponentContext,
        filled: Arc<AtomicBool>,
        /// The field's listeners, which answer for as long as they are held.
        _listeners: [Proxy; 3],
        service: String,
        origin: String,
        purpose: String,
    }

    /// Makes a key field (the factory registered as [`super::NAME`]).
    pub fn make(context: ComponentContext) -> Box<dyn NativeComponent> {
        let filled = Arc::new(AtomicBool::new(false));
        let (field, listeners) = context.with_env(|env| build(env, &context, &filled)).expect("Android makes a text field");
        Box::new(KeyField { field, context, filled, _listeners: listeners, service: String::new(), origin: String::new(), purpose: String::new() })
    }

    fn build(env: &mut JNIEnv<'_>, context: &ComponentContext, filled: &Arc<AtomicBool>) -> Result<(GlobalRef, [Proxy; 3])> {
        let field = env.new_object("android/widget/EditText", "(Landroid/content/Context;)V", &[JValue::Object(context.android_context().as_obj())])?;
        // The TSX container around it draws the well, the border and the focus state.
        let none = JObject::null();
        env.call_method(&field, "setBackground", "(Landroid/graphics/drawable/Drawable;)V", &[JValue::Object(&none)])?;
        env.call_method(&field, "setPadding", "(IIII)V", &[JValue::Int(0), JValue::Int(0), JValue::Int(0), JValue::Int(0)])?;
        env.call_method(&field, "setSingleLine", "()V", &[])?;
        env.call_method(&field, "setInputType", "(I)V", &[JValue::Int(PASSWORD)])?;
        // A password field starts in a monospaced font; the app's other fields don't.
        let font = env.get_static_field("android/graphics/Typeface", "DEFAULT", "Landroid/graphics/Typeface;")?.l()?;
        env.call_method(&field, "setTypeface", "(Landroid/graphics/Typeface;)V", &[JValue::Object(&font)])?;
        env.call_method(&field, "setImeOptions", "(I)V", &[JValue::Int(IME_DONE | IME_PRIVATE)])?;
        env.call_method(&field, "setTextSize", "(IF)V", &[JValue::Int(SP), JValue::Float(16.0)])?;
        env.call_method(&field, "setImportantForAutofill", "(I)V", &[JValue::Int(NO_AUTOFILL)])?;
        // Never written to the state Android saves for an activity it stops.
        env.call_method(&field, "setSaveEnabled", "(Z)V", &[JValue::Bool(0)])?;

        let (to, was) = (context.clone(), filled.clone());
        let watcher = proxy::implement(env, &["android.text.TextWatcher"], move |env, method, args| {
            if method == "afterTextChanged" {
                let text = env.get_object_array_element(args, 0)?;
                let length = env.call_method(&text, "length", "()I", &[])?.i()?;
                report(&to, &was, length > 0);
            }
            Ok(None)
        })?;
        env.call_method(&field, "addTextChangedListener", "(Landroid/text/TextWatcher;)V", &[JValue::Object(watcher.as_obj())])?;

        let to = context.clone();
        let focus = proxy::implement(env, &["android.view.View$OnFocusChangeListener"], move |env, _, args| {
            let active = env.get_object_array_element(args, 1)?;
            let active = env.call_method(&active, "booleanValue", "()Z", &[])?.z()?;
            to.emit("editing", serde_json::json!({ "active": active }));
            Ok(None)
        })?;
        env.call_method(&field, "setOnFocusChangeListener", "(Landroid/view/View$OnFocusChangeListener;)V", &[JValue::Object(focus.as_obj())])?;

        let to = context.clone();
        let action = proxy::implement(env, &["android.widget.TextView$OnEditorActionListener"], move |env, _, args| {
            // The keyboard's Done or Go comes without a key event; a hardware Return with one for down and one for up.
            let event = env.get_object_array_element(args, 2)?;
            if event.is_null() || env.call_method(&event, "getAction", "()I", &[])?.i()? == 0 {
                to.emit("submit", JsonValue::Null);
            }
            let handled = env.call_static_method("java/lang/Boolean", "valueOf", "(Z)Ljava/lang/Boolean;", &[JValue::Bool(1)])?.l()?;
            Ok(Some(env.new_global_ref(handled)?))
        })?;
        env.call_method(&field, "setOnEditorActionListener", "(Landroid/widget/TextView$OnEditorActionListener;)V", &[JValue::Object(action.as_obj())])?;
        Ok((env.new_global_ref(field)?, [watcher, focus, action]))
    }

    fn report(context: &ComponentContext, was: &AtomicBool, filled: bool) {
        if was.swap(filled, Ordering::Relaxed) != filled {
            context.emit("filled", serde_json::json!({ "filled": filled }));
        }
    }

    /// A theme token's `#rrggbbaa` as Android's ARGB.
    fn argb(value: &str) -> Option<i32> {
        let digits = value.strip_prefix('#').filter(|d| d.len() == 8)?;
        u32::from_str_radix(digits, 16).ok().map(|rgba| rgba.rotate_right(8) as i32)
    }

    impl KeyField {
        fn set_text(&self, env: &mut JNIEnv<'_>, method: &str, text: Option<&str>) -> Result<()> {
            let text = match text {
                Some(text) => JObject::from(env.new_string(text)?),
                None => JObject::null(),
            };
            env.call_method(&self.field, method, "(Ljava/lang/CharSequence;)V", &[JValue::Object(&text)]).map(drop)
        }

        fn text(&self, env: &mut JNIEnv<'_>) -> Result<String> {
            let text = env.call_method(&self.field, "getText", "()Landroid/text/Editable;", &[])?.l()?;
            let text = JString::from(env.call_method(&text, "toString", "()Ljava/lang/String;", &[])?.l()?);
            Ok(env.get_string(&text)?.into())
        }

        /// The cursor in the app's accent: the system's theme would draw its own. Android 9 and before keep that.
        fn caret(&self, env: &mut JNIEnv<'_>, color: i32) -> Result<()> {
            if env.get_static_field("android/os/Build$VERSION", "SDK_INT", "I")?.i()? < 29 {
                return Ok(());
            }
            let resources = env.call_method(&self.field, "getResources", "()Landroid/content/res/Resources;", &[])?.l()?;
            let metrics = env.call_method(&resources, "getDisplayMetrics", "()Landroid/util/DisplayMetrics;", &[])?.l()?;
            let density = env.get_field(&metrics, "density", "F")?.f()?;
            let caret = env.new_object("android/graphics/drawable/GradientDrawable", "()V", &[])?;
            env.call_method(&caret, "setColor", "(I)V", &[JValue::Int(color)])?;
            env.call_method(&caret, "setSize", "(II)V", &[JValue::Int((2.0 * density).round() as i32), JValue::Int(0)])?;
            env.call_method(&self.field, "setTextCursorDrawable", "(Landroid/graphics/drawable/Drawable;)V", &[JValue::Object(&caret)]).map(drop)
        }

        fn keyboard(&self, env: &mut JNIEnv<'_>, show: bool) -> Result<()> {
            let name = env.new_string("input_method")?;
            let manager = env
                .call_method(self.context.android_context(), "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;", &[JValue::Object(&name)])?
                .l()?;
            if show {
                return env.call_method(&manager, "showSoftInput", "(Landroid/view/View;I)Z", &[JValue::Object(self.field.as_obj()), JValue::Int(0)]).map(drop);
            }
            let window = env.call_method(&self.field, "getWindowToken", "()Landroid/os/IBinder;", &[])?.l()?;
            env.call_method(&manager, "hideSoftInputFromWindow", "(Landroid/os/IBinder;I)Z", &[JValue::Object(&window), JValue::Int(0)]).map(drop)
        }

        fn apply(&mut self, env: &mut JNIEnv<'_>, name: &str, value: Option<&JsonValue>) -> Result<()> {
            let text = value.and_then(|v| v.as_str());
            match name {
                "service" => self.service = text.unwrap_or_default().to_owned(),
                "origin" => self.origin = text.unwrap_or_default().to_owned(),
                "purpose" => self.purpose = text.unwrap_or_default().to_owned(),
                "placeholder" => self.set_text(env, "setHint", text)?,
                "label" => self.set_text(env, "setContentDescription", text)?,
                "fontSize" => {
                    let size = value.and_then(|v| v.as_f64()).unwrap_or(16.0) as f32;
                    env.call_method(&self.field, "setTextSize", "(IF)V", &[JValue::Int(SP), JValue::Float(size)])?;
                }
                "returnKey" => {
                    let key = if text == Some("go") { IME_GO } else { IME_DONE };
                    env.call_method(&self.field, "setImeOptions", "(I)V", &[JValue::Int(key | IME_PRIVATE)])?;
                }
                "color" | "hintColor" => {
                    let method = if name == "color" { "setTextColor" } else { "setHintTextColor" };
                    if let Some(color) = text.and_then(argb) {
                        env.call_method(&self.field, method, "(I)V", &[JValue::Int(color)])?;
                    }
                }
                "caretColor" => {
                    if let Some(color) = text.and_then(argb) {
                        self.caret(env, color)?;
                    }
                }
                _ => {}
            }
            Ok(())
        }
    }

    /// Logs what a call into Java failed with, and clears its exception so the next one works.
    fn checked<T>(env: &mut JNIEnv<'_>, what: &str, result: Result<T>) -> Option<T> {
        result
            .inspect_err(|error| {
                if env.exception_check().unwrap_or(false) {
                    let _ = env.exception_clear();
                }
                log::warn!("key field: {what} failed: {error}");
            })
            .ok()
    }

    impl NativeComponent for KeyField {
        fn view(&self) -> &GlobalRef {
            &self.field
        }

        fn set_prop(&mut self, env: &mut JNIEnv<'_>, name: &str, value: Option<&JsonValue>) {
            let done = self.apply(env, name, value);
            checked(env, name, done);
        }

        fn command(&mut self, env: &mut JNIEnv<'_>, name: &str, _args: &JsonValue) {
            match name {
                "save" => {
                    let value = self.text(env);
                    let value = checked(env, "reading it", value).unwrap_or_default();
                    let context = self.context.clone();
                    super::save(self.service.clone(), self.origin.clone(), self.purpose.clone(), value, move |event, data| context.emit(event, data));
                }
                "clear" => {
                    let done = self.set_text(env, "setText", None);
                    checked(env, "clearing it", done);
                    report(&self.context, &self.filled, false);
                }
                _ => {}
            }
        }

        fn focus(&mut self, env: &mut JNIEnv<'_>, _direction: FocusDirection) -> bool {
            let taken = env.call_method(&self.field, "requestFocus", "()Z", &[]).and_then(|v| v.z());
            let taken = checked(env, "focusing it", taken).unwrap_or(false);
            if taken {
                let shown = self.keyboard(env, true);
                checked(env, "showing the keyboard", shown);
            }
            taken
        }

        fn blur(&mut self, env: &mut JNIEnv<'_>) {
            let hidden = self.keyboard(env, false);
            checked(env, "hiding the keyboard", hidden);
            let cleared = env.call_method(&self.field, "clearFocus", "()V", &[]).map(drop);
            checked(env, "leaving it", cleared);
        }
    }
}
