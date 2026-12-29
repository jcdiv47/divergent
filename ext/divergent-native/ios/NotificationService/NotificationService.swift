// Opens a sealed notification on the device and does nothing else (docs/architecture/devices.md "Notifications"). iOS starts
// it for each that comes through Apple, before it shows. If it can't open one, that one says only that something is new.

import Foundation
import Security
import UserNotifications

private let group = "group.dev.divergent.app"

@objc(NotificationService)
final class NotificationService: UNNotificationServiceExtension {
    private var show: ((UNNotificationContent) -> Void)?
    private var content: UNMutableNotificationContent?

    override func didReceive(_ request: UNNotificationRequest, withContentHandler show: @escaping (UNNotificationContent) -> Void) {
        guard let content = request.content.mutableCopy() as? UNMutableNotificationContent else { return show(request.content) }
        (self.show, self.content) = (show, content)
        let sealed = content.userInfo["sealed"] as? String
        content.userInfo = [:]
        guard let sealed, let opener = opener(),
            let notice = open(sealed, with: opener, texts: Texts(folder: Bundle.main.bundleURL, language: opener.language))
        else { return finish() }
        content.title = notice.title.isEmpty ? content.title : notice.title
        content.body = notice.body
        content.threadIdentifier = notice.bot
        // What a press opens, and what is taken away once it was seen (src/reminders.rs, src/apple_push.rs).
        content.userInfo = ["dev.divergent.bot": notice.bot, "dev.divergent.item": notice.id]
        switch notice.kind {
        case "approval", "reminder": content.interruptionLevel = .timeSensitive
        case "routine": (content.interruptionLevel, content.sound) = (.passive, nil)
        default: content.interruptionLevel = .active
        }
        if notice.kind == "reminder" {
            // The device may have it scheduled itself: this one takes its place.
            let center = UNUserNotificationCenter.current()
            let mirrored = ["divergent-reminder:\(notice.id)"]
            center.removePendingNotificationRequests(withIdentifiers: mirrored)
            center.removeDeliveredNotifications(withIdentifiers: mirrored)
        }
        finish()
    }

    override func serviceExtensionTimeWillExpire() { finish() }

    private func finish() {
        if let content { show?(content) }
        (show, content) = (nil, nil)
    }

    /// The app's own, since a copy under another identifier may be installed beside it.
    private func opener() -> Opener? {
        guard let id = Bundle.main.bundleIdentifier, id.hasSuffix(".NotificationService") else { return nil }
        let app = String(id.dropLast(".NotificationService".count))
        #if targetEnvironment(simulator)
            // Its builds have no Keychain.
            let data = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: group).flatMap { try? Data(contentsOf: $0.appendingPathComponent("\(app).notices")) }
        #else
            var found: CFTypeRef?
            let query: [CFString: Any] = [kSecClass: kSecClassGenericPassword, kSecAttrService: "dev.divergent.app.notices", kSecAttrAccount: app, kSecAttrAccessGroup: group, kSecReturnData: true]
            let data = SecItemCopyMatching(query as CFDictionary, &found) == errSecSuccess ? found as? Data : nil
        #endif
        return data.flatMap { try? JSONDecoder().decode(Opener.self, from: $0) }
    }
}
