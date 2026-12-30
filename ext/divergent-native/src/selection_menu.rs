//! An answer's selection menu on iPhone and iPad (docs/DESIGN.md "Citing an answer"): Cite, Copy, Copy as Markdown, and
//! nothing else, or the last of them is on a second page. NSH puts the app's items after all of the system's and takes no
//! other order, so the menu it makes is put in order as UIKit asks for it. Should NSH make its menu another way, nothing is found
//! here and its own order stays.

use std::sync::OnceLock;

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, Imp, Sel};
use objc2::{MainThreadMarker, sel};
use objc2_foundation::NSArray;
use objc2_ui_kit::{UICommand, UIMenu, UIMenuElement};

/// `editMenuInteraction:menuForConfiguration:suggestedActions:`.
type MenuFor = unsafe extern "C-unwind" fn(&AnyObject, Sel, *mut AnyObject, *mut AnyObject, &NSArray<UIMenuElement>) -> *mut UIMenu;

/// What makes NSH's menu.
static MADE_BY: OnceLock<MenuFor> = OnceLock::new();

/// Has the menus of selected text come in the app's order, from the first one on when an answer calls this as it is laid
/// out. The class that makes them exists only once an answer is on screen, which is a little later: it is looked for
/// again for two seconds.
pub fn order() {
    if MADE_BY.get().is_none() {
        dispatch2::DispatchQueue::main().exec_async(|| look(20));
    }
}

fn look(again: u32) {
    if MADE_BY.get().is_some() || replace().is_some() || again == 0 {
        return;
    }
    if let Ok(soon) = dispatch2::DispatchTime::try_from(std::time::Duration::from_millis(100)) {
        let _ = dispatch2::DispatchQueue::main().after(soon, move || look(again - 1));
    }
}

/// Puts [`ordered`] in the place of what makes NSH's menu, on the main thread, where UIKit calls it.
fn replace() -> Option<()> {
    let classes = AnyClass::classes();
    // Its name ends with NSH's version.
    let class = classes.iter().find(|class| class.name().to_bytes().starts_with(b"nsh_platform_ios::selectable_view::AreaResponder"))?;
    let method = class.instance_method(sel!(editMenuInteraction:menuForConfiguration:suggestedActions:))?;
    // SAFETY: the types of UIKit's delegate method, which both have. No call comes between the two lines: it would be on
    // this thread.
    unsafe {
        MADE_BY.set(std::mem::transmute::<Imp, MenuFor>(method.implementation())).ok()?;
        method.set_implementation(std::mem::transmute::<MenuFor, Imp>(ordered));
    }
    Some(())
}

unsafe extern "C-unwind" fn ordered(this: &AnyObject, selector: Sel, interaction: *mut AnyObject, configuration: *mut AnyObject, suggested: &NSArray<UIMenuElement>) -> *mut UIMenu {
    let Some(made_by) = MADE_BY.get() else { return std::ptr::null_mut() };
    // SAFETY: the method this stands in for, with what it was called with; it returns an autoreleased menu or nil.
    let made = unsafe { made_by(this, selector, interaction, configuration, suggested) };
    // SAFETY: as above.
    let Some(menu) = (unsafe { Retained::retain(made) }) else { return made };
    match MainThreadMarker::new().and_then(|mtm| in_order(&menu, suggested.len(), mtm)) {
        Some(menu) => Retained::autorelease_return(menu),
        None => made,
    }
}

/// `menu`, the system's `system` elements and then the app's, as the app's items with the system's Copy before the last
/// of them. None when the app has no items or the system no Copy.
fn in_order(menu: &UIMenu, system: usize, mtm: MainThreadMarker) -> Option<Retained<UIMenu>> {
    let mut children = menu.children().to_vec();
    if children.len() <= system {
        return None;
    }
    let mut items: Vec<_> = children.split_off(system).into_iter().flat_map(items_of).collect();
    let copy = children.into_iter().find_map(copy_in)?;
    items.insert(items.len().checked_sub(1)?, copy);
    Some(UIMenu::menuWithChildren(&NSArray::from_retained_slice(&items), mtm))
}

/// The items of a section, or the one item it is.
fn items_of(element: Retained<UIMenuElement>) -> Vec<Retained<UIMenuElement>> {
    match element.downcast::<UIMenu>() {
        Ok(section) => section.children().to_vec(),
        Err(item) => vec![item],
    }
}

/// The system's Copy, if it is `element` or in it.
fn copy_in(element: Retained<UIMenuElement>) -> Option<Retained<UIMenuElement>> {
    if let Some(section) = element.downcast_ref::<UIMenu>() {
        return section.children().to_vec().into_iter().find_map(copy_in);
    }
    // SAFETY: a getter of a command UIKit made.
    let copies = element.downcast_ref::<UICommand>().is_some_and(|command| unsafe { command.action() } == sel!(copy:));
    copies.then_some(element)
}
