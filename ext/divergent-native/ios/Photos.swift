// The photo library of an iPhone or iPad (docs/architecture/capabilities.md "Device tools"), and what the system's own
// recognition sees in a photo. What is kept of it, and what finds a photo, src/photos.rs decides.

import Foundation
import Photos
import UIKit
import Vision

private struct Failed: Error, CustomStringConvertible {
    let description: String
}

/// Answers one request, `{ op, … }` as JSON, with an object or `{ error }`, from any thread.
@_cdecl("divergent_photos_ask")
public func askPhotos(_ request: UnsafePointer<CChar>, _ context: UnsafeMutableRawPointer, _ done: @escaping @convention(c) (UnsafeMutableRawPointer, UnsafePointer<CChar>) -> Void) {
    let text = String(cString: request)
    // A pointer Rust waits on; nothing here looks into it.
    nonisolated(unsafe) let context = context
    func say(_ said: [String: Any]) {
        let json = (try? JSONSerialization.data(withJSONObject: said)).flatMap { String(data: $0, encoding: .utf8) } ?? "{\"error\":\"?\"}"
        json.withCString { done(context, $0) }
    }
    let asked = (try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]) ?? [:]
    if asked["op"] as? String == "permit" {
        PHPhotoLibrary.requestAuthorization(for: .readWrite) { say(["status": word($0)]) }
        return
    }
    DispatchQueue.global(qos: .utility).async {
        autoreleasepool {
            do { say(try answer(asked)) } catch { say(["error": "\(error)"]) }
        }
    }
}

private func word(_ status: PHAuthorizationStatus) -> String {
    switch status {
    case .authorized: return "granted"
    case .limited: return "limited"
    case .notDetermined: return "default"
    default: return "denied"
    }
}

private func answer(_ asked: [String: Any]) throws -> [String: Any] {
    switch asked["op"] as? String {
    case "access":
        return ["status": word(PHPhotoLibrary.authorizationStatus(for: .readWrite))]
    case "calm":
        // Looking at photos is work: not while the phone is hot or saves its battery.
        let process = ProcessInfo.processInfo
        return ["calm": !process.isLowPowerModeEnabled && process.thermalState.rawValue < ProcessInfo.ThermalState.serious.rawValue]
    case "protect":
        // Unreadable while the phone is locked, and in no backup.
        var folder = URL(fileURLWithPath: asked["path"] as? String ?? "")
        try FileManager.default.setAttributes([.protectionKey: FileProtectionType.complete], ofItemAtPath: folder.path)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try folder.setResourceValues(values)
        return [:]
    case "list":
        // Hidden photos aren't in it.
        let options = PHFetchOptions()
        options.sortDescriptors = [NSSortDescriptor(key: "creationDate", ascending: false)]
        var photos: [[String: Any]] = []
        PHAsset.fetchAssets(with: .image, options: options).enumerateObjects { photo, _, _ in
            let made = photo.creationDate?.timeIntervalSince1970
            photos.append([
                "id": photo.localIdentifier,
                "made": made.map { Int64($0 * 1000) } as Any? ?? NSNull(),
                "changed": Int64((photo.modificationDate?.timeIntervalSince1970 ?? 0) * 1000),
                "favorite": photo.isFavorite,
                "screenshot": photo.mediaSubtypes.contains(.photoScreenshot),
            ])
        }
        return ["photos": photos]
    case "look":
        guard let image = picture(asked, side: 1600)?.cgImage else { return ["away": true] }
        return try see(image)
    case "picture":
        guard let image = picture(asked, side: asked["side"] as? Int ?? 300), let data = image.jpegData(compressionQuality: 0.8) else { return ["away": true] }
        return ["data": data.base64EncodedString()]
    default:
        throw Failed(description: "There is no such request.")
    }
}

/// A photo as it is on this device; nil when only iCloud has it.
private func picture(_ asked: [String: Any], side: Int) -> UIImage? {
    guard let id = asked["id"] as? String, let photo = PHAsset.fetchAssets(withLocalIdentifiers: [id], options: nil).firstObject else { return nil }
    let options = PHImageRequestOptions()
    options.isSynchronous = true
    options.isNetworkAccessAllowed = false
    options.deliveryMode = .highQualityFormat
    options.resizeMode = .fast
    var found: UIImage?
    PHImageManager.default().requestImage(for: photo, targetSize: CGSize(width: side, height: side), contentMode: .aspectFit, options: options) { image, _ in found = image }
    guard let found else { return nil }
    // Drawn anew: upright, and in a form every reader takes.
    let format = UIGraphicsImageRendererFormat()
    format.scale = 1
    let size = CGSize(width: found.size.width * found.scale, height: found.size.height * found.scale)
    return UIGraphicsImageRenderer(size: size, format: format).image { _ in found.draw(in: CGRect(origin: .zero, size: size)) }
}

private func see(_ image: CGImage) throws -> [String: Any] {
    let text = VNRecognizeTextRequest()
    text.recognitionLevel = .accurate
    // Names, prices and numbers are to be found as they are written.
    text.usesLanguageCorrection = false
    let known = (try? text.supportedRecognitionLanguages()) ?? []
    text.recognitionLanguages = ["zh-Hans", "en-US"].filter(known.contains)
    if #available(iOS 16.0, *) { text.automaticallyDetectsLanguage = true }
    let things = VNClassifyImageRequest()
    let handler = VNImageRequestHandler(cgImage: image)
    try handler.perform([text])
    // The Simulator can't tell things.
    try? handler.perform([things])
    var labels: [String: Double] = [:]
    for thing in things.results ?? [] where thing.confidence >= 0.1 && thing.hasMinimumRecall(0.01, forPrecision: 0.7) {
        labels[thing.identifier] = (Double(thing.confidence) * 100).rounded() / 100
    }
    let lines = (text.results ?? []).compactMap { $0.topCandidates(1).first }.filter { $0.confidence >= 0.3 }.map(\.string)
    return ["text": lines.joined(separator: "\n"), "labels": labels]
}
