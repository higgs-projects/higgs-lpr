import SwiftUI

enum ScanSource: String, Codable {
    case live = "实时扫描", camera = "拍照识别", album = "相册识别"
}

struct PlateRecord: Identifiable, Codable {
    let id: UUID
    let date: Date
    let source: ScanSource
    let model: String
    let weights: String?
    let original: String
    var number: String
    let color: String
    let doubleRow, correctedZero, ctcFallback: Bool
    let fallbackNote: String?
    let problem: String?
    let sceneID: UUID?
    let corners: [CGPoint]?
    let jpeg: Data?
    var thumbnail: CGImage? { jpeg.flatMap { UIImage(data: $0)?.cgImage } }

    init(scan: Scan, plate: PLReading, source: ScanSource, model: String, weights: String?, sceneID: UUID) {
        id = UUID()
        self.sceneID = sceneID
        corners = plate.corners.map(\.cgPointValue)
        date = Date()
        self.source = source
        self.model = model
        self.weights = weights
        original = plate.number
        number = plate.number
        color = plate.color
        doubleRow = plate.doubleRow
        correctedZero = plate.correctedZero
        ctcFallback = plate.ctcFallback
        fallbackNote = plate.fallbackNote
        problem = plate.problem
        jpeg = PlateImages.crop(scan.image, around: plate).flatMap { UIImage(cgImage: $0).jpegData(compressionQuality: 0.88) }
    }
}

final class ScanHistory: ObservableObject {
    private static let writer = DispatchQueue(label: "dev.higgs.lpr.history")
    private let file: URL
    @Published private(set) var entries: [PlateRecord] = []
    @Published var storageError = false
    private var liveIDs: [UUID] = []
    var recent: [PlateRecord] {
        let ids = Set(liveIDs)
        return entries.filter { ids.contains($0.id) }
    }

    init(directory: URL = URL.applicationSupportDirectory.appending(path: "ScanHistory")) {
        file = directory.appending(path: "records.plist")
        do {
            if FileManager.default.fileExists(atPath: file.path) {
                entries = try PropertyListDecoder().decode([PlateRecord].self, from: Data(contentsOf: file))
            }
        } catch { storageError = true }
    }

    @discardableResult
    func add(_ scan: Scan, source: ScanSource, model: String, weights: String? = nil) -> [UUID] {
        // Only the leading match was verified across frames. Photos can contain several plates.
        let plates = scan.plates.prefix(source == .live ? 1 : scan.plates.count)
        guard let first = plates.first else { return [] }
        if source == .live && recent.contains(where: { $0.original == first.number }) { return [] }
        let sceneID = UUID()
        let rows = plates.map { PlateRecord(scan: scan, plate: $0, source: source, model: model, weights: weights, sceneID: sceneID) }
        if source == .live { liveIDs = Array(([rows[0].id] + liveIDs).prefix(50)) }
        entries = Array((rows + entries).prefix(200))
        persist(scene: (sceneID, scan.image))
        return rows.map(\.id)
    }

    func edit(_ id: UUID, to number: String) {
        guard let i = entries.firstIndex(where: { $0.id == id }), entries[i].number != number else { return }
        entries[i].number = number
        persist()
    }

    func remove(_ id: UUID) {
        liveIDs.removeAll { $0 == id }
        entries.removeAll { $0.id == id }
        persist()
    }

    func clear() {
        liveIDs = []
        entries = []
        persist()
    }

    func load(_ entry: PlateRecord, completion: @escaping (Scan?) -> Void) {
        Self.writer.async { [file] in
            let image = entry.sceneID.flatMap {
                UIImage(contentsOfFile: file.deletingLastPathComponent().appending(path: $0.uuidString + ".jpg").path)?.cgImage
            }
            DispatchQueue.main.async {
                guard let image, let points = entry.corners, points.count == 4 else { completion(nil); return }
                let plate = PLReading()
                plate.number = entry.number
                plate.color = entry.color
                plate.doubleRow = entry.doubleRow
                plate.corners = points.map { NSValue(cgPoint: $0) }
                completion(Scan(image: image, plates: [plate], duration: 0))
            }
        }
    }

    private func persist(scene: (id: UUID, image: CGImage)? = nil) {
        Self.writer.async { [file, entries, weak self] in
            do {
                let manager = FileManager.default
                var directory = file.deletingLastPathComponent()
                try manager.createDirectory(at: directory, withIntermediateDirectories: true)
                var flags = URLResourceValues()
                flags.isExcludedFromBackup = true
                try directory.setResourceValues(flags)
                if let scene {
                    guard let image = PlateImages.scaled(scene.image, width: 1280, height: 1280),
                          let jpeg = UIImage(cgImage: image).jpegData(compressionQuality: 0.82)
                    else { throw Camera.Failure.image }
                    try jpeg.write(to: directory.appending(path: scene.id.uuidString + ".jpg"),
                                   options: [.atomic, .completeFileProtection])
                }
                if entries.isEmpty {
                    if manager.fileExists(atPath: file.path) { try manager.removeItem(at: file) }
                } else {
                    let encoder = PropertyListEncoder()
                    encoder.outputFormat = .binary
                    try encoder.encode(entries).write(to: file, options: [.atomic, .completeFileProtection])
                }
                // Publish metadata first; a scene can be shared by multiple plates in one photo.
                let retained = Set(entries.compactMap(\.sceneID))
                for path in try manager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
                    where path.pathExtension == "jpg" {
                    if let id = UUID(uuidString: path.deletingPathExtension().lastPathComponent), !retained.contains(id) {
                        try manager.removeItem(at: path)
                    }
                }
            } catch {
                DispatchQueue.main.async { [weak self] in self?.storageError = true }
            }
        }
    }
}

struct HistoryView: View {
    @ObservedObject var history: ScanHistory
    @ObservedObject var samples: SampleCollection
    let model: Recognizer
    @Environment(\.dismiss) private var dismiss
    @State private var selected: PlateRecord?
    @State private var clear = false

    var body: some View {
        NavigationStack {
            List {
                NavigationLink { CollectionPage(samples: samples) } label: {
                    Label("样本采集 · \(samples.items.count)", systemImage: "tray.full")
                }
                if history.entries.isEmpty {
                    ContentUnavailableView("暂无识别记录", systemImage: "clock")
                }
                ForEach(history.entries) { item in
                    Button { selected = item } label: {
                        HStack(spacing: 12) {
                            ZStack {
                                RoundedRectangle(cornerRadius: 7).fill(.black.opacity(0.35))
                                if let image = item.thumbnail {
                                    Image(decorative: image, scale: 1).resizable().scaledToFit()
                                }
                            }.frame(width: 92, height: 48).clipShape(.rect(cornerRadius: 7))
                            VStack(alignment: .leading, spacing: 5) {
                                Text(item.number.isEmpty ? "未读出" : item.number).font(.headline.monospaced()).foregroundStyle(.primary)
                                if let problem = item.problem {
                                    Text(item.number == item.original ? problem : "已修正").font(.caption).foregroundStyle(.orange)
                                }
                                Text(item.source.rawValue + " · " + item.date.formatted(.dateTime.month().day().hour().minute()))
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                            Image(systemName: "chevron.right").font(.caption).foregroundStyle(.secondary)
                        }.padding(.vertical, 4).contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .swipeActions {
                        Button("删除", role: .destructive) { history.remove(item.id) }
                    }
                }
                if !history.entries.isEmpty {
                    Text("仅本机保留最近 200 条记录和压缩照片。点开看大图，左滑删除。")
                        .font(.caption).foregroundStyle(.secondary).listRowBackground(Color.clear)
                }
            }
            .navigationTitle("识别历史")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("返回") { dismiss() } }
                ToolbarItem(placement: .primaryAction) {
                    Button("清空") { clear = true }.disabled(history.entries.isEmpty)
                        .confirmationDialog("清空本机全部识别记录和关联图片？", isPresented: $clear, titleVisibility: .visible) {
                            Button("全部清空", role: .destructive) { history.clear() }
                        }
                }
            }
            .fullScreenCover(item: $selected) { item in
                ScanDetail(entry: item, history: history, samples: samples, model: model)
            }
        }
    }
}

struct ScanRail: View {
    let entries: [PlateRecord]
    let select: (PlateRecord) -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        GeometryReader { geometry in
            ScrollViewReader { reader in
                ScrollView {
                    VStack(spacing: 6) {
                        ForEach(entries) { item in
                            Button { select(item) } label: {
                                VStack(spacing: 3) {
                                    if let crop = item.thumbnail {
                                        Image(decorative: crop, scale: 1).resizable().scaledToFit()
                                            .frame(width: 102, height: 32)
                                    }
                                    Text(item.number).font(.system(size: 15, weight: .bold, design: .monospaced))
                                        .lineLimit(1).minimumScaleFactor(0.7).foregroundStyle(.white)
                                }
                                .frame(width: 112, height: 62)
                                .background(Color(red: 0.04, green: 0.1, blue: 0.13).opacity(0.94),
                                            in: .rect(cornerRadius: 11))
                                .overlay {
                                    RoundedRectangle(cornerRadius: 11)
                                        .strokeBorder(item.id == entries.first?.id ? Color.mint : .white.opacity(0.28))
                                }
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("核对 \(item.number)")
                            .id(item.id)
                            .transition(reduceMotion ? .opacity : .scale(scale: 1.2, anchor: .trailing).combined(with: .opacity))
                        }
                    }
                }
                .scrollIndicators(.hidden)
                .frame(width: 112, height: CGFloat(min(entries.count, max(1, Int(geometry.size.height * 0.38 / 68)))) * 68 - 6)
                .onChange(of: entries.first?.id) { _, id in
                    if let id { reader.scrollTo(id, anchor: .top) }
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing)
        }
    }
}

func normalizedNumber(_ text: String) -> String {
    text.uppercased().replacingOccurrences(of: #"[\s·•.\-　]"#, with: "", options: .regularExpression)
}

@MainActor func copyNumber(_ value: String) {
    UIPasteboard.general.setItems([["public.utf8-plain-text": value]],
        options: [.localOnly: true, .expirationDate: Date().addingTimeInterval(120)])
}

struct ScanDetail: View {
    let entry: PlateRecord
    @ObservedObject var history: ScanHistory
    let samples: SampleCollection
    let model: Recognizer
    var recentOnly = false
    @State private var selectedID: UUID?
    @State private var prefetched: Scan?

    var body: some View {
        let entries = recentOnly ? history.recent : history.entries
        let index = entries.firstIndex { $0.id == (selectedID ?? entry.id) }
        let current = index.map { entries[$0] } ?? entry
        ScanDetailPage(entry: current, history: history, samples: samples, model: model,
                       previous: index.flatMap { $0 > 0 ? entries[$0 - 1] : nil },
                       next: index.flatMap { $0 + 1 < entries.count ? entries[$0 + 1] : nil },
                       prefetched: prefetched, position: index.map { "\($0 + 1)/\(entries.count)" } ?? "") { destination, value, preview in
            guard entries.contains(where: { $0.id == destination }) else { return }
            if let value { history.edit(current.id, to: value) }
            prefetched = preview
            selectedID = destination
        }.id(current.id)
    }
}

private struct ScanDetailPage: View {
    let entry: PlateRecord
    let history: ScanHistory
    @ObservedObject var samples: SampleCollection
    let model: Recognizer
    @Environment(\.dismiss) private var dismiss
    @State private var number: String
    @State private var scene: Scan?
    @State private var loaded = false

    let position: String
    let previous, next: PlateRecord?
    let move: (UUID, String?, Scan?) -> Void
    @State private var offset: CGFloat = 0
    @State private var neighbor: PlateRecord?
    @State private var preview: Scan?
    @State private var thumbnail: CGImage?
    @State private var neighborThumbnail: CGImage?
    @State private var settling = false

    init(entry: PlateRecord, history: ScanHistory, samples: SampleCollection, model: Recognizer,
         previous: PlateRecord?, next: PlateRecord?, prefetched: Scan?, position: String,
         move: @escaping (UUID, String?, Scan?) -> Void) {
        self.previous = previous
        self.next = next
        _scene = State(initialValue: prefetched)
        self.position = position
        self.move = move
        self.samples = samples
        self.model = model
        self.entry = entry
        self.history = history
        _number = State(initialValue: entry.number)
    }

    var body: some View {
        let value = normalizedNumber(number)
        let valid = value.range(of: #"^[A-Z0-9一-龥]{5,10}$"#, options: .regularExpression) != nil
        VStack(spacing: 14) {
            HStack {
                Button { dismiss() } label: { Label("返回", systemImage: "chevron.left") }
                Spacer()
                Text("核对车牌  \(position)").font(.headline)
                Spacer()
                Button("完成") { history.edit(entry.id, to: value); dismiss() }.disabled(!valid)
            }
            Text(entry.source.rawValue + " · " + entry.date.formatted(date: .numeric, time: .standard))
                .font(.caption).foregroundStyle(.secondary)
            GeometryReader { geometry in
                let width = geometry.size.width
                let swipe: (CGFloat, Bool) -> Void = { delta, ended in
                    guard !settling else { return }
                    let target = delta < 0 ? next : previous
                    if !ended {
                        if target?.id != neighbor?.id {
                            neighbor = target
                            neighborThumbnail = target?.thumbnail
                            preview = nil
                            if let target {
                                history.load(target) { image in
                                    if neighbor?.id == target.id { preview = image }
                                }
                            }
                        }
                        offset = max(-width, min(width, delta)) * (target == nil ? 0.22 : 1)
                    } else {
                        let commit = abs(delta) >= 48 && target != nil && (number == entry.number || valid)
                        guard offset != 0 || commit else { return }
                        settling = true
                        withAnimation(.easeOut(duration: 0.19), completionCriteria: .removed) {
                            offset = commit ? (delta < 0 ? -width : width) : 0
                        } completion: {
                            if commit, let target {
                                move(target.id, number == entry.number ? nil : value, neighbor?.id == target.id ? preview : nil)
                            }
                            settling = false
                        }
                    }
                }
                ZStack {
                    if let neighbor {
                        ZStack {
                            if let preview {
                                PhotoPreview(scan: preview, selected: 0)
                            } else if let thumb = neighborThumbnail {
                                Image(decorative: thumb, scale: 1).resizable().scaledToFit()
                            }
                        }.frame(width: width, height: geometry.size.height)
                            .offset(x: offset + (neighbor.id == next?.id ? width : -width))
                            .allowsHitTesting(false)
                    }
                    ZStack {
                        Color(red: 0.1, green: 0.16, blue: 0.20)
                        if let scene {
                            PhotoPreview(scan: scene, selected: 0, onPage: swipe)
                        } else if !loaded {
                            ProgressView()
                        } else if let image = thumbnail {
                            Image(decorative: image, scale: 1).resizable().scaledToFit()
                        } else {
                            Text("图片不可用")
                        }
                    }.overlay {
                        if scene == nil {
                            Color.clear.contentShape(Rectangle()).gesture(DragGesture(coordinateSpace: .global)
                                .onChanged { drag in
                                    let d = drag.translation
                                    swipe(abs(d.width) > 1.5 * abs(d.height) ? d.width : 0, false)
                                }.onEnded { drag in
                                    let d = drag.translation
                                    swipe(abs(d.width) > 1.5 * abs(d.height) ? d.width : 0, true)
                                })
                        }
                    }.offset(x: offset)
                }.clipped()
            }.clipShape(.rect(cornerRadius: 20))
            if let image = thumbnail, scene != nil {
                Image(decorative: image, scale: 1).resizable().scaledToFit().frame(height: 58)
            } else if loaded && scene == nil {
                Text("这条记录没有可用的大图").font(.caption).foregroundStyle(.secondary)
            }
            Text([entry.model, entry.color, entry.doubleRow ? "双层" : "单层"]
                .filter { !$0.isEmpty }.joined(separator: " · ")).font(.subheadline).foregroundStyle(.secondary)
            if let problem = entry.problem {
                Text("原始结果 · " + problem).font(.caption).foregroundStyle(.orange)
            }
            if entry.ctcFallback || entry.correctedZero {
                Text([entry.ctcFallback ? entry.fallbackNote ?? "CNN + CTC 补读" : nil,
                      entry.correctedZero ? "第二位 0 按字母 O 显示" : nil, "请核对"]
                    .compactMap { $0 }.joined(separator: "，"))
                    .font(.caption).foregroundStyle(.orange)
            }
            HStack {
                TextField("修正号码", text: $number).textInputAutocapitalization(.characters)
                    .autocorrectionDisabled().font(.title2.bold().monospaced())
                Button("复制") { history.edit(entry.id, to: value); copyNumber(value); dismiss() }.disabled(!valid)
            }.padding().background(.thinMaterial, in: .rect(cornerRadius: 14))
            if let scene {
                Button("加入采集 · 历史压缩图") {
                    samples.collect(scene, index: 0, source: entry.source, model: model, edit: value, history: entry)
                }.frame(minHeight: 44)
            }
            if !valid { Text("请输入 5 至 10 位汉字、字母或数字").foregroundStyle(.orange) }
        }
        .padding(18).tint(Color(red: 0.41, green: 0.95, blue: 0.76))
        .background(Color(red: 0.05, green: 0.09, blue: 0.12).ignoresSafeArea())
        .sampleNotice(samples)
        .onAppear {
            thumbnail = entry.thumbnail
            if scene == nil { history.load(entry) { scene = $0; loaded = true } }
        }
    }
}
