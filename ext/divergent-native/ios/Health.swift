// Apple Health on iPhone and iPad (docs/architecture/capabilities.md "Device tools"), read only: a day's total or average of one
// metric, and when the person slept. What is asked for and what is made of it, src/health.rs decides.

import Foundation
import HealthKit

private struct Failed: Error, CustomStringConvertible {
    let description: String
}

private let store = HKHealthStore()

/// Answers one request, `{ op, metric, from?, to? }` as JSON, with an object or `{ error }`, from any thread.
@_cdecl("divergent_health_ask")
public func askHealth(_ request: UnsafePointer<CChar>, _ context: UnsafeMutableRawPointer, _ done: @escaping @convention(c) (UnsafeMutableRawPointer, UnsafePointer<CChar>) -> Void) {
    let text = String(cString: request)
    // A pointer Rust waits on; nothing here looks into it.
    nonisolated(unsafe) let context = context
    Task {
        var said: [String: Any]
        do {
            said = try await answer((try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]) ?? [:])
        } catch let error as HKError where error.code == .errorDatabaseInaccessible {
            said = ["locked": true]
        } catch {
            said = ["error": "\(error)"]
        }
        let json = (try? JSONSerialization.data(withJSONObject: said)).flatMap { String(data: $0, encoding: .utf8) } ?? "{\"error\":\"?\"}"
        json.withCString { done(context, $0) }
    }
}

/// A metric's type, and for one that is counted its unit and whether a day adds up.
private func kind(_ metric: String) throws -> (type: HKSampleType, unit: HKUnit?, adds: Bool) {
    func quantity(_ id: HKQuantityTypeIdentifier, _ unit: HKUnit, _ adds: Bool) -> (HKSampleType, HKUnit?, Bool) { (HKQuantityType(id), unit, adds) }
    let beats = HKUnit.count().unitDivided(by: .minute())
    switch metric {
    case "steps": return quantity(.stepCount, .count(), true)
    case "flights": return quantity(.flightsClimbed, .count(), true)
    case "distance": return quantity(.distanceWalkingRunning, .meterUnit(with: .kilo), true)
    case "active_energy": return quantity(.activeEnergyBurned, .kilocalorie(), true)
    case "exercise": return quantity(.appleExerciseTime, .minute(), true)
    case "heart_rate": return quantity(.heartRate, beats, false)
    case "resting_heart_rate": return quantity(.restingHeartRate, beats, false)
    case "weight": return quantity(.bodyMass, .gramUnit(with: .kilo), false)
    case "sleep": return (HKCategoryType(.sleepAnalysis), nil, false)
    default: throw Failed(description: "There is no such metric.")
    }
}

private func answer(_ request: [String: Any]) async throws -> [String: Any] {
    guard HKHealthStore.isHealthDataAvailable() else { return ["none": true] }
    let (type, unit, adds) = try kind(request["metric"] as? String ?? "")
    switch request["op"] as? String {
    case "access":
        // Whether iOS would ask. What the person answered to reading, it tells nobody.
        return ["asks": try await store.statusForAuthorizationRequest(toShare: [], read: [type]) == .shouldRequest]
    case "permit":
        try await store.requestAuthorization(toShare: [], read: [type])
        return [:]
    case "read":
        guard let from = request["from"] as? Double, let to = request["to"] as? Double else { throw Failed(description: "From when to when?") }
        let (start, end) = (Date(timeIntervalSince1970: from / 1000), Date(timeIntervalSince1970: to / 1000))
        guard let unit, let quantity = type as? HKQuantityType else { return ["slept": try await slept(type, start, end)] }
        return ["days": try await days(quantity, unit, adds, start, end)]
    default:
        throw Failed(description: "There is no such request.")
    }
}

/// `[midnight in ms, value]` for each day that has one. The system leaves out what a watch and a phone counted twice.
private func days(_ type: HKQuantityType, _ unit: HKUnit, _ adds: Bool, _ start: Date, _ end: Date) async throws -> [[Double]] {
    try await withCheckedThrowingContinuation { found in
        let query = HKStatisticsCollectionQuery(quantityType: type, quantitySamplePredicate: HKQuery.predicateForSamples(withStart: start, end: end), options: adds ? .cumulativeSum : .discreteAverage, anchorDate: start, intervalComponents: DateComponents(day: 1))
        query.initialResultsHandler = { _, days, error in
            guard let days else { return found.resume(throwing: error ?? Failed(description: "Health didn't answer.")) }
            var values: [[Double]] = []
            days.enumerateStatistics(from: start, to: end) { day, _ in
                guard day.startDate < end, let value = adds ? day.sumQuantity() : day.averageQuantity() else { return }
                values.append([day.startDate.timeIntervalSince1970 * 1000, value.doubleValue(for: unit)])
            }
            found.resume(returning: values)
        }
        store.execute(query)
    }
}

/// `[from, to]` in ms for each stretch of sleep. Lying in bed and being awake aren't.
private func slept(_ type: HKSampleType, _ start: Date, _ end: Date) async throws -> [[Double]] {
    try await withCheckedThrowingContinuation { found in
        let query = HKSampleQuery(sampleType: type, predicate: HKQuery.predicateForSamples(withStart: start, end: end), limit: HKObjectQueryNoLimit, sortDescriptors: nil) { _, samples, error in
            guard let samples else { return found.resume(throwing: error ?? Failed(description: "Health didn't answer.")) }
            let awake = [HKCategoryValueSleepAnalysis.inBed.rawValue, HKCategoryValueSleepAnalysis.awake.rawValue]
            found.resume(returning: samples.compactMap { $0 as? HKCategorySample }.filter { !awake.contains($0.value) }.map { [$0.startDate.timeIntervalSince1970 * 1000, $0.endDate.timeIntervalSince1970 * 1000] })
        }
        store.execute(query)
    }
}
