import Foundation

@main enum CollectionTest {
    static func verifyMultiPlate(_ zip: URL, root: URL, excludeFirst: Bool) throws {
        let fm = FileManager.default
        let store = ReviewStore(root: root.appending(path: "review"))
        let custom = root.appending(path: "custom")
        try fm.createDirectory(at: custom, withIntermediateDirectories: true)
        let receipt = try store.ingest([zip, zip])
        precondition(receipt.added == 1 && receipt.duplicates == 1)
        var rows = try store.load()
        precondition(rows.count == 2 && rows[0].id != rows[1].id && store.image(rows[0]) == store.image(rows[1]))
        if excludeFirst { rows[0].state = .rejected } else { try rows[0].accept() }
        try store.save(rows[0])
        let unfinished = try store.publish(rows, custom: custom)
        precondition(unfinished.imported == 0)
        rows[1].number = "粤B88886"
        try store.save(rows[1])
        rows[1].number = "粤B88888"
        try rows[1].accept()
        try store.save(rows[1])
        _ = try store.ingest([zip])
        let reviewed = try store.load()
        precondition(reviewed.count == 2 && reviewed[1].number == "粤B88888")
        let result = try store.publish(reviewed, custom: custom)
        let repeated = try store.publish(reviewed, custom: custom)
        precondition(result.imported == 1 && repeated.imported == 0)
        let files = fm.enumerator(at: custom, includingPropertiesForKeys: nil)!.allObjects.compactMap { $0 as? URL }
        let labels = files.filter { $0.lastPathComponent == "labels.jsonl" }
        precondition(labels.count == 1 && files.filter { $0.pathExtension == "jpg" }.count == 1)
        let row = try JSONSerialization.jsonObject(with: Data(contentsOf: labels[0])) as! [String: Any]
        let plates = row["plates"] as! [[String: Any]]
        let expected = reviewed.filter { $0.state == .accepted }
        precondition(plates.compactMap { $0["number"] as? String } == expected.map(\.number))
        precondition(plates.compactMap { $0["corners"] as? [[Double]] } == expected.map(\.pixels))
        print("PASS · 1 JPEG, \(plates.count) reviewed plates, repeat intake and publication")
    }

    static func main() throws {
        let folder = URL(fileURLWithPath: CommandLine.arguments[1])
        let store = ReviewStore(root: folder.appending(path: "review"))
        let custom = folder.appending(path: "custom")
        let fm = FileManager.default
        try fm.createDirectory(at: custom, withIntermediateDirectories: true)
        _ = try store.load()
        let photo = try Data(contentsOf: URL(fileURLWithPath: "tests/samples/ccpd-green.jpg"))
        let android = folder.appending(path: "android.zip"), ios = folder.appending(path: "ios.zip")
        // Keep the second JPEG visually identical with a distinct file digest for same-number checks.
        let second = photo + Data([0])
        let item = FieldSample(id: UUID().uuidString.lowercased(), platform: "ios", source: "实时扫描", model: "SpatialAttention",
                               weights: nil, capturedAt: 1800000000001, history: false, fallback: false,
                               predicted: "皖AD45880", number: "皖AD45889", color: "绿", doubleRow: false,
                               corners: [[0.25,0.44],[0.72,0.44],[0.71,0.52],[0.25,0.53]],
                               width: 720, height: 1160, sha256: FieldSample.digest(second))
        try CaptureZIP.write([item], to: ios) { _ in second }
        let multi = folder.appending(path: "multi.zip")
        var multiSample = item
        multiSample.additionalPlates = [CapturePlate(predicted: "粤B12346", number: "粤B12346", color: "蓝",
            doubleRow: false, fallback: false, corners: [[0.1,0.1],[0.3,0.1],[0.3,0.2],[0.1,0.2]], problem: nil)]
        try CaptureZIP.write([multiSample], to: multi) { _ in second }
        let pack = CommandLine.arguments.count > 2 ? URL(fileURLWithPath: CommandLine.arguments[2]) : multi
        try verifyMultiPlate(pack, root: folder.appending(path: "both"), excludeFirst: false)
        try verifyMultiPlate(pack, root: folder.appending(path: "one"), excludeFirst: true)
        let bad = folder.appending(path: "bad.zip")
        var bytes = try Data(contentsOf: ios)
        bytes[80] ^= 1
        try bytes.write(to: bad)
        do {
            _ = try store.ingest([android, bad])
            fatalError("corrupt ZIP accepted")
        } catch {}
        let initial = try store.load()
        precondition(initial.isEmpty)
        let result = try store.ingest([ios, android, ios])
        precondition(result.added == 2 && result.duplicates == 1)
        let rows = try store.load()
        precondition(rows.count == 2 && rows.allSatisfy { $0.state == .pending })
        var corrected = rows[0], missed = rows[1]
        precondition(missed.sample.platform == "android" && missed.problem != nil && corrected.problem == nil)
        let pending = try store.publish(rows, custom: custom)
        precondition(pending.imported == 0 && !fm.fileExists(atPath: custom.appending(path: "mobile").path))
        missed.number = " 皖a·d45889 "
        missed.corners = [[0,0],[1,1],[1,0],[0,1]]
        precondition(missed.problem != nil)
        missed.corners = item.corners
        missed.color = "绿"
        try missed.accept()
        try corrected.accept()
        try store.save(missed)
        try store.save(corrected)
        let protected = custom.appending(path: "other/val")
        try fm.createDirectory(at: protected, withIntermediateDirectories: true)
        try Data(#"{"sha256":"other","plates":[{"number":"皖AD45889"}]}"#.utf8)
            .write(to: protected.appending(path: "labels.jsonl"))
        let held = try store.publish([corrected,missed], custom: custom)
        precondition(held.imported == 0)
        try fm.removeItem(at: protected)
        let local = photo + Data([0, 0])
        let mac = FieldSample(id: UUID().uuidString, platform: "macos", source: "本地图片", model: item.model,
                              weights: nil, capturedAt: item.capturedAt+1, history: false, fallback: true,
                              predicted: "皖AD45880", number: "桂AD45880", color: "绿", doubleRow: false,
                              corners: item.corners, width: item.width, height: item.height, sha256: FieldSample.digest(local))
        let receipt = try store.ingest { receive in try receive(mac, local) }
        precondition(receipt.firstID == mac.sha256)
        var desktop = ReviewItem(mac)
        try desktop.accept()
        try store.save(desktop)
        var sameNumber = corrected
        sameNumber.number = desktop.number
        try sameNumber.accept()
        let publication = try store.publish([missed,desktop,corrected,sameNumber], custom: custom)
        precondition(publication.imported == 2 && publication.skipped == 2)
        let repeatResult = try store.publish([missed,corrected,desktop], custom: custom)
        precondition(repeatResult.imported == 0)
        let saved = try store.load()
        precondition(saved.filter { $0.state == .published }.count == 2)
        precondition(saved.first { $0.id == corrected.id }?.state == .accepted)
        try store.remove(missed)
        let batches = try fm.contentsOfDirectory(at: custom.appending(path: "batches"), includingPropertiesForKeys: nil)
        precondition(batches.count == 1)
        precondition(!fm.fileExists(atPath: custom.appending(path: "mobile/train/labels.jsonl").path))
        precondition(fm.fileExists(atPath: batches[0].appending(path: "mobile/test/" + missed.relativePath).path))
        precondition(fm.fileExists(atPath: batches[0].appending(path: "macos/test/" + desktop.relativePath).path))
        print("PASS · Android/iOS ZIP, corrupt package rollback, Mac drafts, review, holdouts and mixed publication")
    }
}
