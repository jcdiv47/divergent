// Alarms on iPhone and iPad (docs/architecture/capabilities.md "Device tools"): AlarmKit has no Objective-C interface, so
// this is a C function over it. What may be set, and what is kept of it, src/alarms.rs decides.

import AlarmKit
import Foundation
import SwiftUI

@available(iOS 26.0, *)
private struct Nothing: AlarmMetadata {}

@_cdecl("divergent_alarms_available")
public func available() -> Bool {
    if #available(iOS 26.0, *) { return true }
    return false
}

private struct Refused: Error, CustomStringConvertible {
    let description: String
}

/// Answers one request, `{ op, id?, title?, at? }` as JSON, with `{ status, ids? }` or `{ error }`, from any thread.
@_cdecl("divergent_alarms_ask")
public func ask(_ request: UnsafePointer<CChar>, _ context: UnsafeMutableRawPointer, _ done: @escaping @convention(c) (UnsafeMutableRawPointer, UnsafePointer<CChar>) -> Void) {
    let text = String(cString: request)
    // A pointer Rust waits on; nothing here looks into it.
    nonisolated(unsafe) let context = context
    Task {
        var said: [String: Any]
        do {
            guard #available(iOS 26.0, *) else { throw Refused(description: "Alarms need iOS 26.") }
            said = try await answer((try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]) ?? [:])
        } catch {
            said = ["error": "\(error)"]
        }
        let json = (try? JSONSerialization.data(withJSONObject: said)).flatMap { String(data: $0, encoding: .utf8) } ?? "{\"error\":\"?\"}"
        json.withCString { done(context, $0) }
    }
}

@available(iOS 26.0, *)
private func answer(_ request: [String: Any]) async throws -> [String: Any] {
    let manager = AlarmManager.shared
    func id() throws -> UUID {
        guard let id = (request["id"] as? String).flatMap(UUID.init(uuidString:)) else { throw Refused(description: "That isn't an alarm's ID.") }
        return id
    }
    func word(_ state: AlarmManager.AuthorizationState) -> String {
        switch state {
        case .authorized: return "granted"
        case .notDetermined: return "default"
        default: return "denied"
        }
    }
    switch request["op"] as? String {
    case "access":
        return ["status": word(manager.authorizationState)]
    case "permit":
        return ["status": word(try await manager.requestAuthorization())]
    case "list":
        return ["status": word(manager.authorizationState), "ids": try manager.alarms.map { $0.id.uuidString.lowercased() }]
    case "set":
        guard let title = request["title"] as? String, let at = request["at"] as? Double else { throw Refused(description: "An alarm needs a title and a time.") }
        let words = LocalizedStringResource(stringLiteral: title.replacingOccurrences(of: "%", with: "%%"))
        let alert: AlarmPresentation.Alert
        if #available(iOS 26.1, *) {
            alert = AlarmPresentation.Alert(title: words)
        } else {
            alert = AlarmPresentation.Alert(title: words, stopButton: AlarmButton(text: "OK", textColor: .white, systemImageName: "stop.circle"))
        }
        let attributes = AlarmAttributes<Nothing>(presentation: AlarmPresentation(alert: alert), tintColor: .blue)
        _ = try await manager.schedule(id: try id(), configuration: .alarm(schedule: .fixed(Date(timeIntervalSince1970: at / 1000)), attributes: attributes))
        return ["status": "granted"]
    case "cancel":
        try manager.cancel(id: try id())
        return ["status": "granted"]
    default:
        throw Refused(description: "There is no such request.")
    }
}
