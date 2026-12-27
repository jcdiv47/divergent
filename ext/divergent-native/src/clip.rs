//! Copies a secret in the way each system has for one: Android marks it, so keyboards don't offer it; on iPhone and iPad
//! it stays on the device and goes after two minutes; on the Mac clipboard managers don't keep it.

#[cfg(target_os = "android")]
pub fn copy(text: &str) -> Result<(), String> {
    use nsh::jni::objects::JValue;
    crate::java::with_class("dev.divergent.Private", |env, app, class| {
        let text = env.new_string(text)?;
        env.call_static_method(class, "copy", "(Landroid/content/Context;Ljava/lang/String;)V", &[JValue::Object(app), JValue::Object(&text)]).map(drop)
    })
    .map_err(|error| error.to_string())
}

#[cfg(target_os = "ios")]
pub fn copy(text: &str) -> Result<(), String> {
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};
    use objc2_foundation::{NSArray, NSDate, NSDictionary, NSNumber, NSString};
    let item = NSDictionary::from_slices(&[&*NSString::from_str("public.utf8-plain-text")], &[&*NSString::from_str(text)]);
    let items = NSArray::from_retained_slice(&[item]);
    let (until, here) = (NSDate::dateWithTimeIntervalSinceNow(120.0), NSNumber::new_bool(true));
    // The values of UIPasteboardOptionExpirationDate and UIPasteboardOptionLocalOnly.
    let names = [&*NSString::from_str("expirationDate"), &*NSString::from_str("localOnly")];
    let options = NSDictionary::<NSString, AnyObject>::from_slices(&names, &[&**until, &**here]);
    // SAFETY: the pasteboard's documented method, with the types it takes.
    unsafe {
        let board: Retained<AnyObject> = msg_send![class!(UIPasteboard), generalPasteboard];
        let _: () = msg_send![&*board, setItems: &*items, options: &*options];
    }
    Ok(())
}

#[cfg(target_os = "macos")]
pub fn copy(text: &str) -> Result<(), String> {
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};
    use objc2_foundation::NSString;
    let kind = |name| NSString::from_str(name);
    // SAFETY: the pasteboard's documented methods, with the types they take.
    let done: bool = unsafe {
        let board: Retained<AnyObject> = msg_send![class!(NSPasteboard), generalPasteboard];
        let _: isize = msg_send![&*board, clearContents];
        // What clipboard managers agreed on for a secret (nspasteboard.org).
        let _: bool = msg_send![&*board, setString: &*kind(""), forType: &*kind("org.nspasteboard.ConcealedType")];
        msg_send![&*board, setString: &*kind(text), forType: &*kind("public.utf8-plain-text")]
    };
    if done { Ok(()) } else { Err("It couldn't be copied.".into()) }
}

#[cfg(not(any(target_os = "android", target_os = "ios", target_os = "macos")))]
pub fn copy(_: &str) -> Result<(), String> {
    Err("It couldn't be copied.".into())
}
