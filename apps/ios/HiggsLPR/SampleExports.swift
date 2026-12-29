import CryptoKit
import Foundation

/// Keep export state local. No sample labels or archive paths are added to the Mac package.
struct SampleExports {
    static let limit = 250
    static func parts(_ count: Int) -> Int { (count + limit - 1) / limit }
    private let index: URL
    private(set) var ids: Set<String>

    init(root: URL) throws {
        index = root.appending(path: "exported.ids")
        if FileManager.default.fileExists(atPath: index.path) {
            ids = Set(try String(contentsOf: index, encoding: .utf8).split(separator: "\n").map(String.init))
        } else { ids = [] }
    }

    private mutating func replace(_ next: Set<String>) throws {
        try Data(next.joined(separator: "\n").utf8).write(to: index, options: [.atomic, .completeFileProtection])
        ids = next
    }

    mutating func forget(_ removed: Set<String>) throws {
        if !ids.isDisjoint(with: removed) { try replace(ids.subtracting(removed)) }
    }

    mutating func export(_ snapshot: [FieldSample],
                         save: (String, [FieldSample]) throws -> Void,
                         progress: (Int, Int, Set<String>) -> Void) throws {
        var seen = ids
        let pending = snapshot.filter { seen.insert($0.id).inserted }
        let stamp = Int64(Date().timeIntervalSince1970 * 1000)
        let prefix = "Higgs-\(stamp)-\(UUID().uuidString.prefix(8))"
        let count = Self.parts(pending.count)
        for i in 0..<count {
            let part = Array(pending.dropFirst(i * Self.limit).prefix(Self.limit))
            try save(prefix + String(format: "-%03d-of-%03d.zip", i+1, count), part)
            try replace(ids.union(part.map(\.id)))
            progress(i+1, count, ids)
        }
    }

    /// Stage one ZIP at a time. A provider must finish the copy and return the same bytes.
    static func publish(_ part: [FieldSample], name: String, from root: URL, to folder: URL) throws {
        let fm = FileManager.default
        let temp = fm.temporaryDirectory.appending(path: name)
        defer { try? fm.removeItem(at: temp) }
        try CaptureZIP.write(part, to: temp) { sample in
            try Data(contentsOf: root.appending(path: sample.id + ".jpg"))
        }
        let expected = try checksum(temp)
        let target = folder.appending(path: name)
        var coordinationError: NSError?
        var result: Result<Void, Error>?
        NSFileCoordinator().coordinate(writingItemAt: target, options: [], error: &coordinationError) { destination in
            result = Result {
                try fm.copyItem(at: temp, to: destination)
                do {
                    guard try checksum(destination) == expected else { throw SampleError("ZIP 校验失败") }
                } catch {
                    try? fm.removeItem(at: destination)
                    throw error
                }
            }
        }
        if let coordinationError { throw coordinationError }
        guard let result else { throw SampleError("无法写入所选文件夹") }
        try result.get()
    }

    private static func checksum(_ url: URL) throws -> SHA256.Digest {
        var hash = SHA256()
        let input = try FileHandle(forReadingFrom: url)
        defer { try? input.close() }
        while let data = try input.read(upToCount: 256 * 1024), !data.isEmpty { hash.update(data: data) }
        return hash.finalize()
    }
}
