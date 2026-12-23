import Foundation

@main enum ExportTests {
    static func main() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appending(path: UUID().uuidString)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        let data = Data([1,2,3])
        func row() -> FieldSample {
            FieldSample(id: UUID().uuidString.lowercased(), platform: "ios", source: "拍照识别", model: "fixture",
                        weights: nil, capturedAt: 1, history: false, fallback: false,
                        predicted: "", number: "", color: "", doubleRow: false, corners: [],
                        width: 720, height: 1160, sha256: FieldSample.digest(data), problem: "识别失败")
        }
        precondition([0,1,250,251,500,501].map(SampleExports.parts) == [0,1,1,2,2,3])
        let snapshot = (0..<501).map { _ in row() }
        var first = try SampleExports(root: root)
        var sizes = [Int]()
        var names = Set<String>()
        do {
            try first.export(snapshot) { name, batch in
                precondition(names.insert(name).inserted)
                if sizes.count == 1 { throw SampleError("simulated write error") }
                sizes.append(batch.count)
            } progress: { i, n, ids in
                precondition(i == 1 && n == 3 && ids.count == 250)
            }
            fatalError("expected second package failure")
        } catch is SampleError {}
        var restart = try SampleExports(root: root)
        precondition(restart.ids == Set(snapshot.prefix(250).map(\.id)))
        try restart.export(snapshot) { name, batch in
            precondition(names.insert(name).inserted)
            sizes.append(batch.count)
        } progress: { _, n, _ in precondition(n == 2) }
        precondition(sizes == [250,250,1])
        let new = row()
        let current = [new] + snapshot
        try data.write(to: root.appending(path: new.id + ".jpg"))
        let folder = root.appending(path: "target")
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        try restart.export(current) { name, batch in
            precondition(batch.map(\.id) == [new.id])
            try SampleExports.publish(batch, name: name, from: root, to: folder)
            try CaptureZIP.read(folder.appending(path: name)) { sample, bytes in
                precondition(sample.id == new.id && bytes == data && sample.problem == new.problem)
            }
        } progress: { _, _, ids in precondition(ids.count == 502) }
        try restart.export(current, save: { _,_ in fatalError("duplicate") }, progress: { _,_,_ in fatalError() })
        try restart.forget(Set(snapshot.map(\.id)))
        var cleaned = try SampleExports(root: root)
        precondition(cleaned.ids == [new.id])
        let missing = row()
        do {
            try cleaned.export([missing]) { name, part in
                try SampleExports.publish(part, name: name, from: root, to: folder)
            } progress: { _,_,_ in fatalError("unexpected checkpoint") }
            fatalError("expected missing image failure")
        } catch {}
        let restored = try SampleExports(root: root)
        precondition(restored.ids == [new.id])
        print("PASS · iOS split, failed package, retry, persisted status and verified ZIP")
    }
}
