// Opening an address in another app on iPhone and iPad, and whether one took it.

import Foundation
import UIKit

/// `{ url }` as JSON; answers `{ opened }`, or `{ away: true }` while this app isn't on screen, when iOS lets it open nothing.
@_cdecl("divergent_open_ask")
public func askOpen(_ request: UnsafePointer<CChar>, _ context: UnsafeMutableRawPointer, _ done: @escaping @convention(c) (UnsafeMutableRawPointer, UnsafePointer<CChar>) -> Void) {
    let text = String(cString: request)
    // A pointer Rust waits on; nothing here looks into it.
    nonisolated(unsafe) let context = context
    let url = ((try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])?["url"] as? String).flatMap(URL.init(string:))
    DispatchQueue.main.async {
        guard UIApplication.shared.applicationState == .active else { return "{\"away\":true}".withCString { done(context, $0) } }
        guard let url else { return "{\"opened\":false}".withCString { done(context, $0) } }
        UIApplication.shared.open(url, options: [:]) { opened in "{\"opened\":\(opened)}".withCString { done(context, $0) } }
    }
}
