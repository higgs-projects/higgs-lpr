#if DEBUG
import AppKit

/// Runs inside the real app bundle so the model catalog, image loader and bridge are exercised together.
@MainActor enum Smoke {
    static func runIfRequested(_ batch: Batch) async {
        guard CommandLine.arguments.contains("--smoke-test") else { return }
        do {
            try await check(batch)
            print("PASS: Mac import, queue, inference, recognizer switch, search and CSV")
            NSApp.terminate(nil)
        } catch {
            print("FAIL: \(error)")
            batch.shutdown()
            exit(1)
        }
    }

    private static func wait(_ condition: () -> Bool) async throws {
        for _ in 0..<900 {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(100))
        }
        throw Failure.timeout
    }

    private enum Failure: Error { case timeout, missingSample, unexpectedOutput, recognizer(String), preview }

    private static func check(_ batch: Batch) async throws {
        let custom = RuleSettings.validated(["minDetection": 51, "correctZero": 0, "frames": 5,
                                             "redDelta": 999, "unknown": 2])
        guard custom["minDetection"] == 51, custom["frames"] == 5, custom["correctZero"] == 0,
              custom["redDelta"] == 36, custom["unknown"] == nil, custom["hdScan"] == nil,
              custom["formatRetry"] == 1, custom["formatDetection"] == 70,
              RuleSettings.validated(["formatRetry": 0, "formatDetection": 87])["formatDetection"] == 87,
              RuleSettings.validated(["checkMargin": 6])["checkMargin"] == 8,
              RuleSettings.validated(["minDetection": 81])["minDetection"] == 40
        else { throw Failure.unexpectedOutput }
        let fm = FileManager.default
        let folder = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let inner = folder.appendingPathComponent("子目录")
        try fm.createDirectory(at: inner, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: folder) }
        guard let sample = Bundle.main.url(forResource: "ccpd-green", withExtension: "jpg") else {
            throw Failure.missingSample
        }
        let duplicate = inner.appendingPathComponent("车,牌.jpg")
        try fm.copyItem(at: sample, to: duplicate)
        try Data("broken".utf8).write(to: inner.appendingPathComponent("损坏.jpg"))
        try Data().write(to: folder.appendingPathComponent("ignore.txt"))
        try Data().write(to: folder.appendingPathComponent(".ignore.jpg"))
        let env = ProcessInfo.processInfo.environment
        let cases = try JSONDecoder().decode([String: String].self, from: Data((env["HIGGS_TEST_CASES"] ?? "{}").utf8))
        guard RecognizerCatalog.migratedID("clearlpr") == "clearlpr_ref",
              RecognizerCatalog.migratedID("spatial_attention") == "clearlpr",
              RecognizerCatalog.migratedID("cnn_ctc") == "cnn_ctc" else { throw Failure.unexpectedOutput }
        let previous = UserDefaults.standard.string(forKey: "recognizer.v2")
        defer { UserDefaults.standard.set(previous, forKey: "recognizer.v2") }
        batch.togglePause()
        batch.add([folder, sample, duplicate] + cases.keys.sorted().map { URL(fileURLWithPath: $0) })
        try await wait { batch.importing == 0 }
        guard batch.jobs.count == 3 + cases.count, batch.finished == 0 else { throw Failure.unexpectedOutput }
        batch.togglePause()
        let required: Set<String> = ["clearlpr", "cnn_ctc",
                                     "cnn_ctc_ref", "clearlpr_ref"]
        let ids = batch.recognizers.map(\.id)
        guard required.isSubset(of: Set(ids)), Set(ids).count == ids.count else { throw Failure.unexpectedOutput }
        // End on the baseline so the editing and search assertions are independent of saved preferences.
        let models = batch.recognizers.filter { $0.id != "clearlpr" } +
                     batch.recognizers.filter { $0.id == "clearlpr" }
        for model in models {
            if model.id != batch.recognizer.id { batch.changeRecognizer(model) }
            try await wait { !batch.switching && batch.remaining == 0 }
            guard batch.failed == 1, batch.recognizer.id == model.id, batch.csv().contains(model.name),
                  batch.jobs.first(where: { $0.state == .failed })?.url?.lastPathComponent == "损坏.jpg"
            else { throw Failure.recognizer("\(model.id) batch, failed=\(batch.failed)") }
            var exact = 0, fallback = 0
            for job in batch.jobs where job.state != .failed {
                guard let path = job.url?.path else { throw Failure.unexpectedOutput }
                let expected = cases[path] ?? "皖AD45889"
                if cases[path] == nil {
                    // Every recognizer must return its own plate on the sample. Preview OCR can still be wrong.
                    guard let plate = job.plates.first, !plate.ctcFallback, !plate.number.isEmpty,
                          plate.color.isEmpty == (model.id == "clearlpr_ref") else { throw Failure.recognizer("\(model.id) bundled sample") }
                }
                if let plate = job.plates.first, plate.ctcFallback {
                    guard let note = plate.fallbackNote, batch.csv().contains(note),
                          plate.fallbackReader.map({ batch.csv().contains($0) }) ?? true
                    else { throw Failure.unexpectedOutput }
                    fallback += 1
                }
                if job.numbers.first == expected { exact += 1 }
                else if model.id == "clearlpr" || model.id == "cnn_ctc" ||
                        (cases[path] == nil && model.id != "svtr") {
                    throw Failure.recognizer("\(model.id) mismatch, custom=\(cases[path] != nil), state=\(job.state), fallback=\(job.plates.first?.fallbackNote ?? "none")")
                }
            }
            print(model.name, "matched", batch.matched, "exact", exact, "fallback", fallback,
                  "sample", batch.jobs.first(where: { $0.url == sample })?.numbers.first ?? "—")
        }
        batch.query = "皖ad45889"
        guard batch.visible.count == 2, batch.csv().contains("子目录/车,牌.jpg\""),
              batch.csv().contains("\"失败\"") else { throw Failure.unexpectedOutput }
        try await checkReview(batch, folder: folder, photo: duplicate)
        batch.clear()
        batch.add([sample])
        try await wait { batch.importing == 0 && batch.matched == 1 }
        if let directory = env["HIGGS_PREVIEW_DIR"] {
            try await Task.sleep(for: .milliseconds(900))
            guard let view = NSApp.windows.first(where: { $0.title == "Higgs LPR" })?.contentView,
                  let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { throw Failure.preview }
            view.cacheDisplay(in: view.bounds, to: rep)
            try rep.representation(using: .png, properties: [:])?.write(to:
                URL(fileURLWithPath: directory).appendingPathComponent("macos.png"))
        }
        guard let item = batch.selected else { throw Failure.unexpectedOutput }
        item.numbers[0] = "皖AD45880"
        guard item.hasEdits, batch.csv().contains("\"皖AD45880\",\"皖AD45889\""),
              let good = item.plates.first else { throw Failure.unexpectedOutput }

        // A photo with one successful reading still needs review if a second crop failed.
        let image = try InputFiles.image(sample)
        let missed = PLReading()
        missed.corners = good.corners
        missed.number = ""
        missed.color = ""
        missed.problem = "识别失败"
        batch.clear()
        batch.capture(Scan(image: image, plates: [good, missed], duration: 1))
        batch.capture(Scan(image: image, plates: [], duration: 1))
        batch.filter = .review
        guard PlateImages.crop(image, around: missed) != nil, batch.review == 1, batch.matched == 0,
              batch.finished == 2, batch.visible.count == 1, batch.visible.first?.numbers.count == 2,
              batch.csv().contains("\"识别失败\",\"\",\"\""), batch.csv().contains("\"已识别\""),
              batch.csv().contains("\"未定位\"") else { throw Failure.unexpectedOutput }

        // The saved target follows the inspector, even when it has no valid reading.
        let camera = batch.jobs[0]
        camera.target = 1
        guard let selected = MacCapture(camera, model: batch.recognizer),
              let blank = MacCapture(batch.jobs[1], model: batch.recognizer) else { throw Failure.unexpectedOutput }
        let pending = try selected.encode().0
        var empty = ReviewItem(try blank.encode().0)
        guard pending.source == "摄像头", pending.problem == "识别失败", pending.corners.count == 4,
              pending.number.isEmpty, empty.corners.isEmpty, empty.problem != nil else { throw Failure.unexpectedOutput }
        empty.number = "桂A12345"
        empty.corners = pending.corners
        try empty.accept()
        print("PASS: selected camera target and manual annotation of missed detection")
    }

    private static func checkReview(_ batch: Batch, folder: URL, photo: URL) async throws {
        let review = ReviewSession(store: ReviewStore(root: folder.appending(path: "drafts")))
        let target = folder.appending(path: "custom")
        try FileManager.default.createDirectory(at: target, withIntermediateDirectories: false)
        guard let job = batch.visible.first(where: { $0.url == photo }),
              batch.visible.filter(\.canReview).count == 1 else { throw Failure.recognizer("review filter") }
        job.numbers[0] = "桂AD45889"
        guard !batch.visible.contains(where: { $0.id == job.id }) else { throw Failure.recognizer("edited filter") }
        batch.query = "桂AD45889"
        let captures = batch.visible.compactMap { MacCapture($0, model: batch.recognizer) }
        guard captures.count == 1 else { throw Failure.recognizer("review selection") }
        job.numbers[0] = "皖AD45889"
        review.add(captures + captures)
        try await wait { !review.busy }
        guard review.error == nil, review.items.count == 1, var row = review.items.first,
              row.id == review.selection, row.state == .pending, row.sample.platform == "macos",
              row.sample.predicted == "皖AD45889", row.number == "桂AD45889", row.color == "绿",
              row.sample.weights == batch.recognizer.weights_sha256, row.problem == nil,
              !FileManager.default.fileExists(atPath: target.appending(path: "macos").path)
        else { throw Failure.recognizer("review intake: \(review.error ?? review.message)") }
        row.number = "桂AD45880"
        try row.accept()
        review.decide(row)
        review.add(captures)
        try await wait { !review.busy }
        guard review.confirmed.first?.number == row.number else { throw Failure.recognizer("review duplicate: \(review.message)") }
        review.publishConfirmed(to: target)
        try await wait { !review.busy }
        let batches = try FileManager.default.contentsOfDirectory(at: target.appending(path: "batches"), includingPropertiesForKeys: nil)
        guard batches.count == 1 else { throw Failure.recognizer("review batch count") }
        let data = try Data(contentsOf: batches[0].appending(path: "macos/test/labels.jsonl"))
        guard review.error == nil, review.items.first?.state == .published, !review.update(row),
              let label = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let plates = label["plates"] as? [[String: Any]],
              plates.first?["number"] as? String == row.number else { throw Failure.recognizer("review publish: \(review.message)") }
        // The file is a temporary fixture. A replacement must never inherit the original prediction.
        try (Data(contentsOf: photo) + Data([0])).write(to: photo)
        review.add(captures)
        try await wait { !review.busy }
        guard review.message.contains("原图已变化"), review.items.count == 1 else { throw Failure.recognizer("review stale: \(review.message)") }
        print("PASS: filtered Mac photos, duplicate protection, corrected draft, custom import and stale-file rejection")
    }
}
#endif
