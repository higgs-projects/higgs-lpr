import SwiftUI
import UniformTypeIdentifiers

/// Still images and verified scans stay on this device until explicitly exported.
final class SampleCollection: ObservableObject {
    @Published private(set) var items: [FieldSample] = []
    @Published var continuous = UserDefaults.standard.object(forKey: "autoCollect") as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(continuous, forKey: "autoCollect")
            if !continuous { resetSession() }
        }
    }

    func resetSession() { seen.removeAll() }
    @Published var notice: String?
    @Published private(set) var exported = Set<String>()
    @Published private(set) var progress: String?
    var busy: Bool { progress != nil }
    var pending: [FieldSample] { items.filter { !exported.contains($0.id) } }
    var exportedCount: Int { items.lazy.filter { self.exported.contains($0.id) }.count }
    private var seen = Set<String>()
    private let io = DispatchQueue(label: "dev.higgs.lpr.samples", qos: .utility)
    private let root: URL

    init(root: URL = URL.applicationSupportDirectory.appending(path: "FieldSamples")) {
        self.root = root
        io.async {
            do {
                var folder = root
                let fm = FileManager.default
                try fm.createDirectory(at: folder, withIntermediateDirectories: true)
                var flags = URLResourceValues()
                flags.isExcludedFromBackup = true
                try folder.setResourceValues(flags)
                let files = try fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
                var rows = [FieldSample]()
                for file in files where file.pathExtension == "json" {
                    let row = try JSONDecoder().decode(FieldSample.self, from: Data(contentsOf: file))
                    guard UUID(uuidString: row.id) != nil, file.lastPathComponent == row.id + ".json" else {
                        throw SampleError("采集记录不完整")
                    }
                    rows.append(row)
                }
                let sorted = rows.sorted { $0.capturedAt > $1.capturedAt }
                let saved = try SampleExports(root: folder).ids
                DispatchQueue.main.async { self.exported = saved; self.items = sorted }
            } catch { self.failed(error) }
        }
    }

    private func failed(_ error: Error) {
        DispatchQueue.main.async {
            self.continuous = false
            self.notice = "采集操作失败 · " + error.localizedDescription
        }
    }

    @discardableResult
    func collect(_ scan: Scan, index: Int, source: ScanSource, model: Recognizer, edit: String? = nil,
                 history: PlateRecord? = nil, live: Bool = false, automatic: Bool = false) -> String? {
        let plate = scan.plates.indices.contains(index) ? scan.plates[index] : nil
        let reading = history?.original ?? plate?.number ?? ""
        if live && (!continuous || plate?.problem != nil || reading.isEmpty || !seen.insert(reading).inserted) { return nil }
        var raw = Array(reading)
        if (history?.correctedZero ?? plate?.correctedZero ?? false) && raw.count > 1 { raw[1] = "0" }
        let predicted = String(raw)
        let image = scan.image
        let points = (plate?.corners ?? []).map { p in
            [p.cgPointValue.x, p.cgPointValue.y].map { min(1, max(0, Double($0))) }
        }
        let others = scan.plates.enumerated().compactMap { i, p -> CapturePlate? in
            guard i != index else { return nil }
            var raw = Array(p.number)
            if p.correctedZero && raw.count > 1 { raw[1] = "0" }
            return CapturePlate(predicted: String(raw), number: p.number, color: String(p.color.prefix(1)),
                                doubleRow: p.doubleRow, fallback: p.ctcFallback,
                                corners: p.corners.map { [min(1,max(0,Double($0.cgPointValue.x))),
                                                          min(1,max(0,Double($0.cgPointValue.y)))] }, problem: p.problem)
        }
        let captured = Int64((history?.date ?? Date()).timeIntervalSince1970 * 1000)
        let id = UUID().uuidString.lowercased()
        let problem = history == nil ? (plate == nil ? "未定位到车牌" : plate?.problem) : history?.problem
        io.async {
            let path = self.root.appending(path: id + ".jpg")
            do {
                guard let data = UIImage(cgImage: image).jpegData(compressionQuality: 0.95)
                else { throw Camera.Failure.image }
                let sample = FieldSample(id: id, platform: "ios", source: source.rawValue,
                    model: history?.model ?? model.name, weights: history == nil ? model.weights_sha256 : history?.weights,
                    capturedAt: captured, history: history != nil,
                    fallback: history?.ctcFallback ?? plate?.ctcFallback ?? false,
                    predicted: predicted, number: edit ?? reading, color: String((plate?.color ?? "").prefix(1)),
                    doubleRow: plate?.doubleRow ?? false, corners: points,
                    width: image.width, height: image.height, sha256: FieldSample.digest(data), problem: problem,
                    additionalPlates: others.isEmpty ? nil : others)
                try data.write(to: path, options: [.atomic, .completeFileProtection])
                try JSONEncoder().encode(sample).write(to: self.root.appending(path: id + ".json"),
                                                       options: [.atomic, .completeFileProtection])
                DispatchQueue.main.async {
                    self.items.insert(sample, at: 0)
                    if !live && !automatic { self.notice = "已加入采集，等待 Mac 复核" }
                }
            } catch {
                try? FileManager.default.removeItem(at: path)
                self.failed(error)
            }
        }
        return id
    }

    func cleanExported() {
        remove(items.filter { exported.contains($0.id) })
    }

    func remove(_ rows: [FieldSample]) {
        guard !busy, !rows.isEmpty else { return }
        progress = "正在清理…"
        io.async {
            var removed = Set<String>()
            do {
                for item in rows {
                    for ext in [".jpg", ".json"] {
                        let url = self.root.appending(path: item.id + ext)
                        if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) }
                    }
                    removed.insert(item.id)
                }
                var journal = try SampleExports(root: self.root)
                try journal.forget(removed)
            } catch { self.failed(error) }
            DispatchQueue.main.async { [removed] in
                self.items.removeAll { removed.contains($0.id) }
                self.exported.subtract(removed)
                self.progress = nil
            }
        }
    }

    func export(_ snapshot: [FieldSample], to folder: URL) {
        guard !busy, !snapshot.isEmpty else { return }
        progress = "正在导出 1 / \(SampleExports.parts(snapshot.count)) 包"
        io.async {
            let access = folder.startAccessingSecurityScopedResource()
            defer { if access { folder.stopAccessingSecurityScopedResource() } }
            do {
                var journal = try SampleExports(root: self.root)
                try journal.export(snapshot) { name, rows in
                    try autoreleasepool { try SampleExports.publish(rows, name: name, from: self.root, to: folder) }
                } progress: { part, count, ids in
                    DispatchQueue.main.async {
                        self.exported = ids
                        self.progress = part == count ? "正在完成导出…" : "正在导出 \(part+1) / \(count) 包"
                    }
                }
                DispatchQueue.main.async {
                    self.progress = nil
                    self.notice = "已导出 \(snapshot.count) 张，共 \(SampleExports.parts(snapshot.count)) 个 ZIP"
                }
            } catch {
                DispatchQueue.main.async {
                    let left = snapshot.filter { !self.exported.contains($0.id) }.count
                    self.progress = nil
                    self.notice = "本次还有 \(left) 张未导出，请检查目标文件夹和剩余空间后重试。\n" + error.localizedDescription
                }
            }
        }
    }
}

struct CollectionPage: View {
    @ObservedObject var samples: SampleCollection
    @State private var clear = false
    @State private var cleanup = false
    @State private var choosing = false
    @State private var snapshot: [FieldSample] = []

    var body: some View {
        let done = samples.exportedCount
        let waiting = samples.items.count - done
        List {
            Section {
                Toggle("自动采集", isOn: $samples.continuous)
                Text("相册选图和拍照每张保存一份整车图，含未定位或识别失败的照片。实时扫描由已确认的新号码触发，同时保存该帧的其他候选供 Mac 复核。仅保存在本机，开关会记住上次选择。")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("待导出 \(waiting) 张 · 已导出 \(done) 张") {
                Button {
                    snapshot = samples.pending
                    choosing = true
                } label: {
                    let title = waiting == 0 ? "暂无待导出样本" : "导出 \(waiting) 张 · \(SampleExports.parts(waiting)) 个 ZIP"
                    Label(samples.progress ?? title, systemImage: "square.and.arrow.up")
                }.disabled(waiting == 0 || samples.busy)
                Text("选择一次文件夹，每包最多 \(SampleExports.limit) 张。ZIP 含整车照片和号码，请妥善保管。")
                    .font(.caption).foregroundStyle(.secondary)
                Button("清理已导出样本（\(done)）", role: .destructive) { cleanup = true }
                    .disabled(done == 0 || samples.busy)
                    .confirmationDialog("清理 \(done) 张已导出样本？", isPresented: $cleanup, titleVisibility: .visible) {
                        Button("清理已导出", role: .destructive) { samples.cleanExported() }
                    } message: {
                        Text("请先确认 ZIP 已在 Mac 打开。未导出样本、识别历史和导出的文件都会保留。")
                    }
            }
            Section("本机采集 · \(samples.items.count) 张") {
                ForEach(samples.items) { item in
                    let saved = samples.exported.contains(item.id)
                    VStack(alignment: .leading, spacing: 5) {
                        HStack {
                            Text(item.number.isEmpty ? "未读出 · 待标注" : item.number).font(.headline.monospaced())
                            Spacer()
                            Text(saved ? "已导出" : "待导出").font(.caption)
                                .foregroundStyle(saved ? Color.secondary : Color.mint)
                        }
                        if let problem = item.problem { Text(problem).foregroundStyle(.orange) }
                        Text("\(item.source)\(item.history ? " · 历史" : "") · \(item.width)×\(item.height) · " +
                             Date(timeIntervalSince1970: Double(item.capturedAt)/1000).formatted(date: .numeric, time: .shortened))
                            .font(.caption).foregroundStyle(.secondary)
                    }.swipeActions {
                        if !samples.busy { Button("删除", role: .destructive) { samples.remove([item]) } }
                    }
                }
            }
            if !samples.items.isEmpty {
                Button("清空全部采集", role: .destructive) { clear = true }
                    .disabled(samples.busy)
                    .confirmationDialog("清空全部采集照片和记录？", isPresented: $clear, titleVisibility: .visible) {
                        Button("全部删除", role: .destructive) { samples.remove(samples.items) }
                    } message: { Text("包含 \(waiting) 张未导出样本，删除后无法恢复。") }
            }
        }
        .navigationTitle("样本采集")
        .fileImporter(isPresented: $choosing, allowedContentTypes: [.folder]) { result in
            defer { snapshot = [] }
            do { samples.export(snapshot, to: try result.get()) }
            catch { samples.notice = error.localizedDescription }
        }
        .sampleNotice(samples)
    }
}

extension View {
    func sampleNotice(_ samples: SampleCollection) -> some View {
        alert(samples.notice ?? "", isPresented: Binding(get: { samples.notice != nil },
                                                         set: { if !$0 { samples.notice = nil } })) {
            Button("知道了") { samples.notice = nil }
        }
    }
}
