import Foundation
import ImageIO
import UniformTypeIdentifiers

enum ReviewState: String, Codable, CaseIterable {
    case pending = "待复核", accepted = "已确认", rejected = "已排除", published = "已导入"
}

struct ReviewItem: Codable, Identifiable {
    let sample: FieldSample
    var candidateIndex: Int?
    var candidateCount: Int?
    var sealed: Bool?
    var locked: Bool { state == .published || sealed == true }
    var id: String { candidateIndex.map { sample.sha256 + "-" + String($0) } ?? sample.sha256 }
    var draftName: String { candidateIndex.map { "review-\($0).json" } ?? "review.json" }
    var number, color: String
    var doubleRow: Bool
    var corners: [[Double]]
    var state: ReviewState = .pending
    var reviewedAt: Int64?

    static let provinces = "京津冀晋蒙辽吉黑沪苏浙皖闽赣鲁豫鄂湘粤桂琼渝川贵云藏陕甘青宁新"
    static let alphabet = Set(provinces + "警学挂港澳使领民航应急临试超农ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    static let colors = ["", "黑", "蓝", "绿", "白", "黄"]

    init(_ sample: FieldSample) {
        self.sample = sample
        number = sample.number
        color = sample.color
        doubleRow = sample.doubleRow
        corners = sample.corners
    }

    var normalized: String {
        number.uppercased().replacingOccurrences(of: #"[\s·•.\-　]"#, with: "", options: .regularExpression)
    }

    var pixels: [[Double]] {
        corners.map { point in
            [min(Double(sample.width-1), point[0] * Double(sample.width)),
             min(Double(sample.height-1), point[1] * Double(sample.height))]
        }
    }

    var problem: String? {
        let text = normalized
        guard [7, 8].contains(text.count), let first = text.first, Self.provinces.contains(first),
              text.allSatisfy(Self.alphabet.contains) else { return "请输入以省份汉字开头的 7 或 8 位车牌号" }
        guard Self.colors.contains(color) else { return "请选择底色或未知" }
        return cornerProblem
    }

    var cornerProblem: String? {
        guard corners.count == 4, corners.allSatisfy({ $0.count == 2 && $0.allSatisfy { (0...1).contains($0) } })
        else { return "请依次标注左上、右上、右下、左下四角" }
        let q = pixels
        for i in 0..<4 {
            let a = q[i], b = q[(i+1)%4], c = q[(i+2)%4]
            let cross = (b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0])
            if cross <= 4.1 { return "四角交叉、重合或次序不正确" }
        }
        guard q[0][1]+q[1][1] < q[2][1]+q[3][1], q[0][0]+q[3][0] < q[1][0]+q[2][0]
        else { return "请从左上角开始顺时针标注" }
        return nil
    }

    mutating func accept() throws {
        if let problem { throw SampleError(problem) }
        number = normalized
        state = .accepted
        reviewedAt = Int64(Date().timeIntervalSince1970 * 1000)
    }

    var relativePath: String { "images/\(sample.sha256.prefix(2))/\(sample.sha256).jpg" }
    var origin: String { ["macos", "raspberrypi"].contains(sample.platform) ? sample.platform : "mobile" }
    var platformName: String {
        switch sample.platform {
        case "raspberrypi": return "树莓派"
        case "macos": return "Mac"
        case "ios": return "iOS"
        default: return "Android"
        }
    }

    func plateLabel() throws -> [String: Any] {
        guard state == .accepted, reviewedAt != nil, problem == nil, normalized == number else {
            throw SampleError("仍有样本需要人工复核")
        }
        return ["number": number, "double_row": doubleRow, "corners": pixels,
                                    "capture_index": candidateIndex ?? 0,
                                    "color": color.isEmpty ? NSNull() as Any : color]
    }

    func label(for accepted: [ReviewItem]) throws -> Data {
        let prediction = try JSONSerialization.jsonObject(with: JSONEncoder().encode(sample))
        let row: [String: Any] = [
            "schema": "plate/v1", "source": "custom", "origin_source": origin, "kind": "scene",
            "split": ReviewStore.split, "image": relativePath, "sha256": sample.sha256,
            "width": sample.width, "height": sample.height, "plates": try accepted.map { try $0.plateLabel() },
            "capture": prediction, "reviewed_at_ms": accepted.compactMap(\.reviewedAt).max() ?? 0
        ]
        return try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys, .withoutEscapingSlashes])
    }
}

/// Keep draft annotations and frames in Application Support. No dataset writes until explicit publication.
struct ReviewStore {
    static let split = "test"
    let root: URL
    private var fm: FileManager { .default }
    private func folder(_ item: ReviewItem) -> URL { root.appending(path: item.sample.sha256) }
    func image(_ item: ReviewItem) -> URL { folder(item).appending(path: "scene.jpg") }

    private func prepare() throws {
        var dir = root
        try fm.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        var flags = URLResourceValues()
        flags.isExcludedFromBackup = true
        try dir.setResourceValues(flags)
    }

    func load() throws -> [ReviewItem] {
        try prepare()
        let urls = try fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)
        return try urls.filter { $0.lastPathComponent.count == 64 }.flatMap { dir -> [ReviewItem] in
            let files = try fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
            let rows = try files.filter { $0.pathExtension == "json" }.map { file in
                let item = try JSONDecoder().decode(ReviewItem.self, from: Data(contentsOf: file))
                guard dir.lastPathComponent == item.sample.sha256, item.sample.sha256.allSatisfy(\.isHexDigit),
                      file.lastPathComponent == item.draftName, item.corners.count <= 4,
                      item.corners.allSatisfy({ $0.count == 2 }) else { throw SampleError("本机复核记录异常") }
                return item
            }
            return rows
        }.sorted {
            if $0.sample.sha256 == $1.sample.sha256 { return ($0.candidateIndex ?? 0) < ($1.candidateIndex ?? 0) }
            if $0.sample.capturedAt == $1.sample.capturedAt { return $0.sample.sha256 < $1.sample.sha256 }
            return $0.sample.capturedAt > $1.sample.capturedAt
        }
    }

    func save(_ item: ReviewItem) throws {
        try JSONEncoder().encode(item).write(to: folder(item).appending(path: item.draftName), options: .atomic)
    }

    func remove(_ item: ReviewItem) throws {
        try fm.removeItem(at: folder(item))
    }

    private func verify(_ data: Data, _ sample: FieldSample) throws {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil),
              CGImageSourceGetType(src) as String? == UTType.jpeg.identifier,
              let info = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              info[kCGImagePropertyPixelWidth] as? Int == sample.width,
              info[kCGImagePropertyPixelHeight] as? Int == sample.height,
              (info[kCGImagePropertyOrientation] as? Int ?? 1) == 1,
              CGImageSourceCreateImageAtIndex(src, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary) != nil,
              CGImageSourceGetStatusAtIndex(src, 0) == .statusComplete else {
            throw SampleError("JPEG 已损坏，或尺寸、方向与采集信息不一致")
        }
    }

    struct Intake {
        var added = 0
        var duplicates = 0
        var firstID: String?
    }

    func ingest(_ urls: [URL]) throws -> Intake {
        try ingest { receive in
            for url in urls { try CaptureZIP.read(url, receive: receive) }
        }
    }

    /// Stage one frame at a time. Neither a repeat import nor a damaged ZIP may overwrite existing edits.
    func ingest(_ read: (_ receive: (FieldSample, Data) throws -> Void) throws -> Void) throws -> Intake {
        try prepare()
        let stage = root.appending(path: ".incoming-" + UUID().uuidString)
        try fm.createDirectory(at: stage, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: stage) }
        var pending = [String]()
        var result = Intake()
        try read { sample, data in
            try autoreleasepool {
                let item = ReviewItem(sample)
                let tmp = stage.appending(path: item.id)
                if result.firstID == nil { result.firstID = item.id }
                if fm.fileExists(atPath: folder(item).path) || fm.fileExists(atPath: tmp.path) {
                    result.duplicates += 1
                    return
                }
                try verify(data, sample)
                try fm.createDirectory(at: tmp, withIntermediateDirectories: false)
                try data.write(to: tmp.appending(path: "scene.jpg"))
                let candidates = [sample] + (sample.additionalPlates ?? []).map { sample.withPlate($0) }
                for (index, candidate) in candidates.enumerated() {
                    var row = ReviewItem(candidate)
                    if index > 0 { row.candidateIndex = index }
                    if candidates.count > 1 { row.candidateCount = candidates.count }
                    try JSONEncoder().encode(row).write(to: tmp.appending(path: row.draftName))
                }
                pending.append(item.id)
            }
        }
        for id in pending { try fm.moveItem(at: stage.appending(path: id), to: root.appending(path: id)) }
        result.added = pending.count
        result.firstID = pending.first ?? result.firstID
        return result
    }

    /// Rename one complete batch into view. Earlier manifests and queued experiments remain unchanged.
    func publish(_ items: [ReviewItem], custom: URL) throws -> (imported: Int, skipped: Int) {
        guard custom.lastPathComponent == "custom" else { throw SampleError("请选择 datasets 下的 custom 目录") }
        var reserved = try CustomIndex(custom)
        var candidateIDs = Set<String>()
        let distinct = items.filter { candidateIDs.insert($0.id).inserted }
        let frames = Dictionary(grouping: distinct, by: { $0.sample.sha256 })
        let requested = frames.count + items.count - distinct.count
        var chosen = [[ReviewItem]]()
        var visited = Set<String>()
        for first in items where visited.insert(first.sample.sha256).inserted {
            let frame = (frames[first.sample.sha256] ?? []).sorted { ($0.candidateIndex ?? 0) < ($1.candidateIndex ?? 0) }
            let accepted = frame.filter { $0.state == .accepted }
            guard !accepted.isEmpty, frame.count == (first.candidateCount ?? 1),
                  frame.allSatisfy({ $0.state == .accepted || $0.state == .rejected }),
                  !accepted.contains(where: reserved.contains) else { continue }
            for candidate in accepted { reserved.insert(candidate) }
            chosen.append(frame)
        }
        guard !chosen.isEmpty else { return (0, requested) }
        let batches = custom.appending(path: "batches")
        guard batches.resolvingSymlinksInPath().standardizedFileURL.path ==
                custom.resolvingSymlinksInPath().appending(path: "batches").standardizedFileURL.path
        else { throw SampleError("采集批次不能写入符号链接") }
        let id = UUID().uuidString
        let draft = batches.appending(path: "." + id)
        try fm.createDirectory(at: batches, withIntermediateDirectories: true)
        try fm.createDirectory(at: draft, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: draft) }
        var manifests = [String: Data]()
        for frame in chosen {
            let item = frame[0]
            let data = try Data(contentsOf: image(item))
            guard FieldSample.digest(data) == item.sample.sha256 else { throw SampleError("复核照片已变化，请重新加入复核") }
            let url = draft.appending(path: "\(item.origin)/\(Self.split)/\(item.relativePath)")
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
            manifests[item.origin, default: Data()].append(try item.label(for: frame.filter { $0.state == .accepted }))
            manifests[item.origin]?.append(10)
        }
        for (origin, data) in manifests {
            try data.write(to: draft.appending(path: "\(origin)/\(Self.split)/labels.jsonl"))
        }
        try fm.moveItem(at: draft, to: batches.appending(path: id))
        for var item in chosen.joined() {
            item.sealed = true
            if item.state == .accepted { item.state = .published }
            try save(item)
        }
        return (chosen.count, requested - chosen.count)
    }
}

/// Reserve existing custom images, numbers and holdouts. The recipe separately protects public holdouts.
private struct CustomIndex {
    private var numbers = Set<String>(), hashes = Set<String>()
    mutating func insert(_ item: ReviewItem) {
        numbers.insert(item.number)
        hashes.insert(item.sample.sha256)
    }
    func contains(_ item: ReviewItem) -> Bool {
        numbers.contains(item.number) || hashes.contains(item.sample.sha256) ||
            hashes.contains(FieldSample.digest(Data(item.number.utf8)))
    }

    init(_ root: URL) throws {
        let fm = FileManager.default
        var folders = try fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)
        let batches = root.appending(path: "batches")
        if fm.fileExists(atPath: batches.path) {
            guard try batches.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink != true
            else { throw SampleError("批次目录不能是符号链接") }
            let published = try fm.contentsOfDirectory(at: batches, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)
            for batch in published {
                folders += ["mobile", "macos", "raspberrypi"].map { batch.appending(path: $0) }
            }
        }
        var paths = [root.appending(path: "index.jsonl")]
        for folder in [root] + folders {
            for split in ["train", "val", "test"] {
                paths.append(folder.appending(path: split + "/labels.jsonl"))
            }
        }
        for url in paths where fm.fileExists(atPath: url.path) {
            let data = try Data(contentsOf: url, options: .mappedIfSafe)
            for line in data.split(separator: 10) {
                try autoreleasepool {
                    guard let row = try JSONSerialization.jsonObject(with: line) as? [String: Any],
                          let sha = row["sha256"] as? String, let plates = row["plates"] as? [[String: Any]] else {
                        throw SampleError("已有清单无法解析 · " + url.path)
                    }
                    hashes.insert(sha)
                    for plate in plates {
                        if let n = plate["number"] as? String { numbers.insert(n.uppercased()) }
                        if let digest = plate["number_sha256"] as? String { hashes.insert(digest) }
                    }
                }
            }
        }
        for split in ["train", "val", "test"] {
            let loose = root.appending(path: split)
            guard !fm.fileExists(atPath: loose.appending(path: "labels.jsonl").path),
                  let files = fm.enumerator(at: loose, includingPropertiesForKeys: nil,
                                            options: .skipsHiddenFiles) else { continue }
            for case let url as URL in files where ["jpg","jpeg","png","bmp"].contains(url.pathExtension.lowercased()) {
                let stem = url.deletingPathExtension().lastPathComponent
                if let number = stem.split(separator: "_").first { numbers.insert(number.uppercased()) }
                hashes.insert(FieldSample.digest(try Data(contentsOf: url, options: .mappedIfSafe)))
            }
        }
    }
}
