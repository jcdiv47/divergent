// Music on iPhone and iPad (docs/architecture/capabilities.md "Device tools"): MusicKit has no Objective-C interface. It plays
// in the Music app, from the person's own library or Apple Music.

import Foundation
import MusicKit

private struct Failed: Error, CustomStringConvertible {
    let description: String
}

/// Answers one request, `{ op, query?, kind?, shuffle?, action? }` as JSON, with an object or `{ error }`, from any thread.
@_cdecl("divergent_music_ask")
public func askMusic(_ request: UnsafePointer<CChar>, _ context: UnsafeMutableRawPointer, _ done: @escaping @convention(c) (UnsafeMutableRawPointer, UnsafePointer<CChar>) -> Void) {
    let text = String(cString: request)
    // A pointer Rust waits on; nothing here looks into it.
    nonisolated(unsafe) let context = context
    Task {
        var said: [String: Any]
        do {
            guard #available(iOS 16.0, *) else { throw Failed(description: "Music needs iOS 16.") }
            said = try await answer((try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]) ?? [:])
        } catch {
            said = ["error": "\(error)"]
        }
        let json = (try? JSONSerialization.data(withJSONObject: said)).flatMap { String(data: $0, encoding: .utf8) } ?? "{\"error\":\"?\"}"
        json.withCString { done(context, $0) }
    }
}

private func word(_ status: MusicAuthorization.Status) -> String {
    switch status {
    case .authorized: return "granted"
    case .notDetermined: return "default"
    default: return "denied"
    }
}

@available(iOS 16.0, *)
private func answer(_ request: [String: Any]) async throws -> [String: Any] {
    let player = SystemMusicPlayer.shared
    switch request["op"] as? String {
    case "access":
        return ["status": word(MusicAuthorization.currentStatus)]
    case "permit":
        return ["status": word(await MusicAuthorization.request())]
    case "now":
        return now(player)
    case "control":
        switch request["action"] as? String {
        case "pause": player.pause()
        case "resume": try await player.play()
        case "next": try await player.skipToNextEntry()
        case "previous": try await player.skipToPreviousEntry()
        default: throw Failed(description: "There is no such control.")
        }
        // The player says what is on a moment later.
        try await Task.sleep(nanoseconds: 700_000_000)
        return now(player)
    case "play":
        return try await play(player, request["query"] as? String ?? "", request["kind"] as? String ?? "song", request["shuffle"] as? Bool ?? false)
    default:
        throw Failed(description: "There is no such request.")
    }
}

@available(iOS 16.0, *)
private func now(_ player: SystemMusicPlayer) -> [String: Any] {
    var said: [String: Any] = ["playing": player.state.playbackStatus == .playing]
    if let entry = player.queue.currentEntry {
        said["title"] = entry.title
        said["artist"] = entry.subtitle
    }
    return said
}

@available(iOS 16.0, *)
private func owned<Item: MusicLibraryRequestable>(_ type: Item.Type, _ query: String) async -> Item? {
    var request = MusicLibraryRequest<Item>()
    request.filter(text: query)
    request.limit = 1
    return try? await request.response().items.first
}

/// Plays the best match: a playlist of the person's own goes first, else what Apple Music finds goes before the library,
/// which is there without a subscription too.
@available(iOS 16.0, *)
private func play(_ player: SystemMusicPlayer, _ query: String, _ kind: String, _ shuffle: Bool) async throws -> [String: Any] {
    var said: [String: Any] = [:]
    func queue<Item: PlayableMusicItem>(_ items: [Item], _ title: String, _ artist: String?, _ from: String) {
        player.queue = SystemMusicPlayer.Queue(for: items)
        said = ["title": title, "from": from]
        said["artist"] = artist
    }
    if kind == "playlist", let list = await owned(Playlist.self, query) { queue([list], list.name, list.curatorName, "library") }
    var refused: Error?
    if said.isEmpty {
        do {
            guard try await MusicSubscription.current.canPlayCatalogContent else { throw Failed(description: "no subscription") }
            var search = MusicCatalogSearchRequest(term: query, types: [Song.self, Album.self, Playlist.self])
            search.limit = 25
            let found = try await search.response()
            switch kind {
            case "album":
                if let album = found.albums.first { queue([album], album.title, album.artistName, "Apple Music") }
            case "playlist":
                if let list = found.playlists.first { queue([list], list.name, list.curatorName, "Apple Music") }
            case "artist":
                // The songs of the one who comes first, in the order Apple Music has them.
                if let artist = found.songs.first?.artistName { queue(found.songs.filter { $0.artistName == artist }, artist, nil, "Apple Music") }
            default:
                if let song = found.songs.first { queue([song], song.title, song.artistName, "Apple Music") }
            }
        } catch {
            refused = error
        }
    }
    if said.isEmpty {
        switch kind {
        case "album":
            if let album = await owned(Album.self, query) { queue([album], album.title, album.artistName, "library") }
        case "artist":
            var request = MusicLibraryRequest<Song>()
            request.filter(text: query)
            request.limit = 100
            let songs = (try? await request.response().items.filter { $0.artistName.localizedCaseInsensitiveContains(query) }) ?? []
            if let first = songs.first { queue(Array(songs), first.artistName, nil, "library") }
        case "playlist":
            break
        default:
            if let song = await owned(Song.self, query) { queue([song], song.title, song.artistName, "library") }
        }
    }
    if said.isEmpty {
        if let refused { return ["none": true, "catalog": "\(refused)"] }
        return ["none": true]
    }
    player.state.shuffleMode = shuffle ? .songs : .off
    try await player.play()
    return said
}
