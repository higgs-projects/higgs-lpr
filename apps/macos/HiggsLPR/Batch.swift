import AppKit
import ImageIO
import Observation
import UniformTypeIdentifiers

enum InputFiles {
    static let types = Set(CGImageSourceCopyTypeIdentifiers() as? [String] ?? [])
    static let example = Bundle.main.url(forResource: "ccpd-green", withExtension: "jpg")

    struct Version: Equatable {
        let size, inode: Int?
        let modified: Date?

        init(_ url: URL) throws {
            let info = try FileManager.default.attributesOfItem(atPath: url.path)
            size = info[.size] as? Int
            inode = info[.systemFileNumber] as? Int
            modified = info[.modificationDate] as? Date
        }
    }

    struct Entry {
        let url: URL
        let name: String
    }

    static func collect(_ roots: [URL]) -> (entries: [Entry], skipped: Int) {
        var entries = [Entry]()
        var skipped = 0
        let manager = FileManager.default
        func add(_ url: URL, root: URL?) {
            guard let type = UTType(filenameExtension: url.pathExtension), types.contains(type.identifier) ||
                    type.conforms(to: .image) && !type.conforms(to: .rawImage) else { return }
            let name = root.map { String(url.path.dropFirst($0.path == "/" ? 1 : $0.path.count + 1)) }
                ?? url.lastPathComponent
            entries.append(Entry(url: url.standardizedFileURL, name: name))
        }
        for root in roots where root.isFileURL {
            var directory: ObjCBool = false
            guard manager.fileExists(atPath: root.path, isDirectory: &directory) else { skipped += 1; continue }
            guard directory.boolValue else { add(root, root: nil); continue }
            let keys: Set<URLResourceKey> = [.isRegularFileKey, .isSymbolicLinkKey]
            guard let files = manager.enumerator(at: root, includingPropertiesForKeys: Array(keys),
                   options: [.skipsHiddenFiles, .skipsPackageDescendants],
                   errorHandler: { _, _ in skipped += 1; return true }) else { skipped += 1; continue }
            for case let file as URL in files {
                guard !Task.isCancelled else { return ([], 0) }
                guard let flags = try? file.resourceValues(forKeys: keys) else { skipped += 1; continue }
                if flags.isRegularFile == true && flags.isSymbolicLink != true { add(file, root: root) }
            }
        }
        entries.sort { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
        return (entries, skipped)
    }

    static func image(_ url: URL) throws -> CGImage {
        try Camera.decode(CGImageSourceCreateWithURL(url as CFURL, nil))
    }
}

enum JobState: String {
    case queued = "等待中", running = "识别中", matched = "已识别", review = "待核对", empty = "未定位", failed = "失败"
}

@Observable final class PhotoJob: Identifiable {
    let id = UUID()
    let name: String
    let url: URL?
    let snapshot: CGImage?
    var state: JobState = .queued
    var plates: [PLReading] = []
    var numbers: [String] = []
    var target = 0
    var version: InputFiles.Version?
    private(set) var scannedAt: Int64 = 0
    var canReview: Bool {
        (state == .matched || state == .review || state == .empty) &&
            (snapshot != nil || (url != nil && url != InputFiles.example))
    }
    var duration = 0
    var error = ""
    var hasEdits: Bool { numbers != plates.map(\.number) }

    init(name: String, url: URL? = nil, snapshot: CGImage? = nil) {
        self.name = name
        self.url = url
        self.snapshot = snapshot
    }

    func update(_ result: Scan) {
        plates = result.plates
        numbers = plates.map(\.number)
        target = plates.firstIndex { $0.problem == nil } ?? 0
        scannedAt = Int64(Date().timeIntervalSince1970 * 1000)
        duration = result.duration
        state = plates.isEmpty ? .empty : plates.contains { $0.problem != nil } ? .review : .matched
    }

    func reset() {
        plates = []
        numbers = []
        target = 0
        version = nil
        duration = 0
        error = ""
        state = .queued
    }

    static func clean(_ value: String) -> String? {
        let number = value.uppercased().replacingOccurrences(of: #"[\s·•.\-　]"#, with: "", options: .regularExpression)
        return number.range(of: #"^[A-Z0-9一-龥]{5,10}$"#, options: .regularExpression) == nil ? nil : number
    }
}

/// Freeze the selected prediction and edits before continuing the batch or changing models.
struct MacCapture {
    private let url: URL?
    private let version: InputFiles.Version?
    private let snapshot: CGImage?
    private let model: Recognizer
    private let time: Int64
    private let predicted, number, color: String
    private let doubleRow, fallback: Bool
    private let corners: [[Double]]
    private let additionalPlates: [CapturePlate]
    private let problem: String?

    @MainActor init?(_ job: PhotoJob, model: Recognizer) {
        guard job.canReview else { return nil }
        url = job.url
        version = job.version
        snapshot = job.snapshot
        self.model = model
        time = job.scannedAt
        let plate = job.plates.indices.contains(job.target) ? job.plates[job.target] : nil
        var raw = Array(plate?.number ?? "")
        if plate?.correctedZero == true && raw.count > 1 { raw[1] = "0" }
        predicted = String(raw)
        number = job.numbers.indices.contains(job.target) ? job.numbers[job.target] : ""
        color = String((plate?.color ?? "").prefix(1))
        fallback = plate?.ctcFallback ?? false
        doubleRow = plate?.doubleRow ?? false
        corners = (plate?.corners ?? []).map { point in
            [point.pointValue.x, point.pointValue.y].map { min(1, max(0, Double($0))) }
        }
        additionalPlates = job.plates.enumerated().compactMap { i, p in
            guard i != job.target else { return nil }
            var raw = Array(p.number)
            if p.correctedZero && raw.count > 1 { raw[1] = "0" }
            return CapturePlate(predicted: String(raw), number: job.numbers[i], color: String(p.color.prefix(1)),
                                doubleRow: p.doubleRow, fallback: p.ctcFallback, corners: p.corners.map {
                                    [Double($0.pointValue.x), Double($0.pointValue.y)].map { min(1,max(0,$0)) }
                                }, problem: p.problem)
        }
        problem = plate == nil ? "未定位到车牌" : plate?.problem
    }

    func encode() throws -> (FieldSample, Data) {
        let image: CGImage
        if let url {
            image = try InputFiles.image(url)
            guard let version, try InputFiles.Version(url) == version else {
                throw SampleError("原图已变化，请重新识别")
            }
        } else if let snapshot {
            image = snapshot
        } else { throw Camera.Failure.image }
        let bytes = NSMutableData()
        guard min(image.width, image.height) >= 10,
              let writer = CGImageDestinationCreateWithData(bytes, UTType.jpeg.identifier as CFString, 1, nil)
        else { throw Camera.Failure.image }
        CGImageDestinationAddImage(writer, image, [kCGImageDestinationLossyCompressionQuality: 0.95] as CFDictionary)
        guard CGImageDestinationFinalize(writer) else { throw Camera.Failure.image }
        let data = bytes as Data
        let sample = FieldSample(id: UUID().uuidString.lowercased(), platform: "macos",
            source: snapshot == nil ? "本地图片" : "摄像头", model: model.name, weights: model.weights_sha256,
            capturedAt: time, history: false, fallback: fallback, predicted: predicted, number: number,
            color: color, doubleRow: doubleRow, corners: corners, width: image.width, height: image.height,
            sha256: FieldSample.digest(data), problem: problem,
            additionalPlates: additionalPlates.isEmpty ? nil : additionalPlates)
        return (sample, data)
    }
}

@MainActor @Observable final class Batch {
    let recognizers: [Recognizer]
    private(set) var recognizer: Recognizer
    private(set) var jobs: [PhotoJob] = []
    private(set) var matched = 0
    private(set) var review = 0
    private(set) var finished = 0
    private(set) var failed = 0
    private(set) var importing = 0
    private(set) var switching = false
    private(set) var paused = false
    var selection: UUID?
    var message: String?
    var capturing = false
    var query = ""
    var filter: JobState?
    var selected: PhotoJob? { jobs.first { $0.id == selection } }
    var remaining: Int { jobs.count - finished }
    var visible: [PhotoJob] {
        if query.isEmpty && filter == nil { return jobs }
        return jobs.filter { job in
            (filter == nil || filter == job.state) && (query.isEmpty || job.name.localizedCaseInsensitiveContains(query)
                || job.numbers.contains { $0.localizedCaseInsensitiveContains(query) })
        }
    }

    private let scanner = Camera()
    private var known = Set<URL>()
    private var cursor = 0
    private var active: UUID?
    private var generation = 0
    private var captureCount = 0
    @ObservationIgnored private var imports: [UUID: Task<Void, Never>] = [:]

    init(catalog: RecognizerCatalog, initial: Recognizer) {
        recognizers = catalog.recognizers
        recognizer = initial
    }

    func choose(folder: Bool) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseFiles = !folder
        panel.canChooseDirectories = folder
        if !folder { panel.allowedContentTypes = [.image] }
        panel.prompt = folder ? "导入文件夹" : "导入图片"
        if panel.runModal() == .OK { add(panel.urls) }
    }

    func add(_ urls: [URL]) {
        let token = UUID()
        importing += 1
        imports[token] = Task {
            let worker = Task.detached(priority: .userInitiated) { InputFiles.collect(urls) }
            let found = await withTaskCancellationHandler { await worker.value } onCancel: { worker.cancel() }
            guard !Task.isCancelled else { return }
            importing -= 1
            imports[token] = nil
            var added = [PhotoJob]()
            for entry in found.entries where known.insert(entry.url).inserted {
                added.append(PhotoJob(name: entry.name, url: entry.url))
            }
            if !added.isEmpty {
                jobs.append(contentsOf: added)
                query = ""
                filter = nil
                if selection == nil { selection = added[0].id }
                advance()
            }
            if found.skipped > 0 { message = "有 \(found.skipped) 个路径不可读取，已跳过。" }
            else if added.isEmpty { message = found.entries.isEmpty ? "没有找到支持的图片。" : "这些图片已在列表中。" }
        }
    }

    func capture(_ scan: Scan) {
        captureCount += 1
        let item = PhotoJob(name: "相机拍摄 \(captureCount)", snapshot: scan.image)
        jobs.append(item)
        filter = nil
        query = ""
        selection = item.id
        item.update(scan)
        record(item)
    }

    func clear() {
        generation += 1
        imports.values.forEach { $0.cancel() }
        imports.removeAll()
        importing = 0
        scanner.stop()
        jobs = []
        known.removeAll()
        query = ""
        filter = nil
        selection = nil
        active = nil
        paused = false
        cursor = 0
        matched = 0
        review = 0
        finished = 0
        failed = 0
    }

    func togglePause() {
        paused.toggle()
        advance()
    }

    func shutdown() {
        generation += 1
        imports.values.forEach { $0.cancel() }
        scanner.shutdown()
    }

    func changeRecognizer(_ next: Recognizer) {
        guard !switching, next.id != recognizer.id else { return }
        switching = true
        scanner.select(next, image: nil) { [self] result in
            switching = false
            switch result {
            case .success:
                generation += 1
                recognizer = next
                UserDefaults.standard.set(next.id, forKey: "recognizer.v2")
                active = nil
                cursor = 0
                matched = 0
                review = 0
                finished = 0
                failed = 0
                filter = nil
                query = ""
                jobs.forEach { $0.reset() }
                paused = false
            case .failure(let error): message = error.localizedDescription
            }
            advance()
        }
    }

    private func record(_ job: PhotoJob) {
        finished += 1
        if job.state == .matched { matched += 1 }
        if job.state == .review { review += 1 }
        if job.state == .failed { failed += 1 }
    }

    // Only the active file and the selected preview are decoded. Each result keeps text and corners.
    func advance() {
        guard !switching, !paused, !capturing, active == nil else { return }
        while cursor < jobs.count && jobs[cursor].state != .queued { cursor += 1 }
        guard cursor < jobs.count else { return }
        let job = jobs[cursor]
        let token = generation
        active = job.id
        job.state = .running
        Task {
            do {
                // Keep the full photo pipeline, but leave cooling time between files.
                if cursor > 0 {
                    switch ProcessInfo.processInfo.thermalState {
                    case .serious: try await Task.sleep(nanoseconds: 300_000_000)
                    case .critical: try await Task.sleep(nanoseconds: 1_000_000_000)
                    default: break
                    }
                    guard token == generation else { return }
                }
                let image: CGImage
                if let url = job.url {
                    let file = try await Task.detached {
                        (try? InputFiles.Version(url), try InputFiles.image(url))
                    }.value
                    guard token == generation else { return }
                    job.version = file.0
                    image = file.1
                } else if let snapshot = job.snapshot {
                    image = snapshot
                } else { throw Camera.Failure.image }
                guard token == generation else { return }
                let result: Scan? = try await withCheckedThrowingContinuation { continuation in
                    scanner.select(recognizer, image: image) { continuation.resume(with: $0) }
                }
                guard token == generation else { return }
                guard let result else { throw Camera.Failure.image }
                job.update(result)
            } catch {
                guard token == generation else { return }
                job.state = .failed
                job.error = error.localizedDescription
            }
            record(job)
            cursor += 1
            active = nil
            advance()
        }
    }

    func export() {
        let save = NSSavePanel()
        save.allowedContentTypes = [.commaSeparatedText]
        save.nameFieldStringValue = "Higgs LPR.csv"
        guard save.runModal() == .OK, let url = save.url else { return }
        do { try csv().write(to: url, atomically: true, encoding: .utf8) }
        catch { message = error.localizedDescription }
    }

    func csv() -> String {
        func field(_ text: String) -> String {
            let value = "=+-@".contains(text.trimmingCharacters(in: .whitespacesAndNewlines).first ?? " ") ? "'" + text : text
            return "\"" + value.replacingOccurrences(of: "\"", with: "\"\"") + "\""
        }
        var text = "\u{FEFF}图片,状态,号码,修正前号码,底色,布局,字符均分,识别模型,处理毫秒,备注\r\n"
        for job in jobs {
            let name = job.url?.path ?? job.name
            if job.plates.isEmpty {
                text += [name, job.state.rawValue, "", "", "", "", "", recognizer.name,
                         job.state == .empty ? String(job.duration) : "", job.error].map(field).joined(separator: ",") + "\r\n"
            }
            for (i, plate) in job.plates.enumerated() {
                var notes = [String]()
                if let note = plate.fallbackNote { notes.append(note) }
                if plate.correctedZero { notes.append("第二位 0 按 O 显示") }
                if plate.number != job.numbers[i] { notes.append("已修正") }
                let reader = plate.fallbackReader ??
                    (plate.ctcFallback && recognizer.id != "cnn_ctc_ref" ? "CNN + CTC" : recognizer.name)
                let row = [name, plate.problem ?? JobState.matched.rawValue, job.numbers[i], plate.number, plate.color,
                           plate.doubleRow ? "双层" : "单层", String(format: "%.4f", plate.mean),
                           reader, String(job.duration), notes.joined(separator: " · ")]
                text += row.map(field).joined(separator: ",") + "\r\n"
            }
        }
        return text
    }
}
