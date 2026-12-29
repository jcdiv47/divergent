// What a sealed notification says (docs/architecture/devices.md "Notifications"). The Rust of the module does the same for
// Android (src/space/collect.rs, src/reason.rs); a test there has this file open what the server seals.

import CryptoKit
import Foundation

/// What opens this device's notifications, as the app shares it (src/apple_push.rs), and nothing else.
struct Opener: Decodable {
    /// The private half of the notification key, in base64.
    let `private`: String
    let space: String
    let device: String
    let language: String
}

struct Notice {
    let id: String
    let kind: String
    let bot: String
    let title: String
    let body: String
}

@available(iOS 17.0, macOS 14.0, *)
func open(_ sealed: String, with opener: Opener, texts: Texts) -> Notice? {
    let suite = HPKE.Ciphersuite(kem: .Curve25519_HKDF_SHA256, kdf: .HKDF_SHA256, aead: .chaChaPoly)
    guard let bytes = Data(base64Encoded: sealed), bytes.count > 32,
        let secret = Data(base64Encoded: opener.private),
        let key = try? Curve25519.KeyAgreement.PrivateKey(rawRepresentation: secret),
        var recipient = try? HPKE.Recipient(privateKey: key, ciphersuite: suite, info: Data("divergent-notification/1\n\(opener.space)\n\(opener.device)".utf8), encapsulatedKey: bytes.prefix(32)),
        let plain = try? recipient.open(bytes.dropFirst(32)),
        let said = try? JSONSerialization.jsonObject(with: plain) as? [String: Any],
        let id = said["id"] as? String, let kind = said["kind"] as? String, let bot = said["botId"] as? String
    else { return nil }
    if kind == "locked" {
        return Notice(id: id, kind: kind, bot: bot, title: texts.text("notifications.locked.title"), body: texts.text("notifications.locked.detail"))
    }
    return Notice(id: id, kind: kind, bot: bot, title: texts.said(said["title"]), body: texts.said(said["body"]))
}

/// The app's texts in its language, which are in the extension too.
struct Texts {
    private let all: [String: Any]
    private let english: [String: Any]

    init(folder: URL, language: String) {
        func read(_ name: String) -> [String: Any] {
            guard let data = try? Data(contentsOf: folder.appendingPathComponent("\(name).json")) else { return [:] }
            return (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        }
        english = read("en")
        all = language == "zh" ? read("zh") : english
    }

    /// The text `key` (dots between), with its values filled in. One pass, so a value never becomes a pattern.
    func text(_ key: String, _ values: [String: String] = [:]) -> String {
        func find(_ texts: [String: Any]) -> String? {
            key.split(separator: ".").reduce(texts as Any?) { ($0 as? [String: Any])?[String($1)] } as? String
        }
        var rest = Substring(find(all) ?? find(english) ?? key)
        var out = ""
        while let start = rest.range(of: "%{"), let end = rest[start.upperBound...].firstIndex(of: "}") {
            out += rest[..<start.lowerBound]
            out += values[String(rest[start.upperBound..<end])] ?? String(rest[start.lowerBound...end])
            rest = rest[rest.index(after: end)...]
        }
        return out + rest
    }

    /// What the agent says: text as it is, or `{ key, values }`, `{ lines }` or `{ parts }`.
    func said(_ what: Any?) -> String {
        switch what {
        case let text as String: return text
        case let number as NSNumber: return number.stringValue
        case let said as [String: Any]:
            if let lines = said["lines"] as? [Any] { return lines.map { self.said($0) }.joined(separator: "\n") }
            if let parts = said["parts"] as? [Any] { return parts.map { self.said($0) }.joined(separator: " · ") }
            guard let key = said["key"] as? String else { return "" }
            return text("said.\(key)", (said["values"] as? [String: Any] ?? [:]).mapValues { self.said($0) })
        default: return ""
        }
    }
}
