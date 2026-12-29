import SwiftUI
import UniformTypeIdentifiers
import CoreImage

/// Both windows share a single writer, selection and list of review drafts.
@MainActor @Observable final class ReviewSession {
    let store: ReviewStore
    var items: [ReviewItem] = []
    var selection: String?
    var state: ReviewState?
    var query = ""
    var message = "从识别列表加入照片或打开手机采集包"
    private(set) var busy = false
    private var loaded = false
    var error: String?

    init(store: ReviewStore = ReviewStore(root: URL.applicationSupportDirectory.appending(path: "Higgs LPR/Review"))) {
        self.store = store
    }

    var filtered: [ReviewItem] {
        items.filter { row in
            (state == nil || row.state == state) &&
            (query.isEmpty || row.number.localizedCaseInsensitiveContains(query) ||
                row.sample.predicted.localizedCaseInsensitiveContains(query))
        }
    }
    var confirmed: [ReviewItem] {
        let frames = Dictionary(grouping: items, by: { $0.sample.sha256 })
        return items.filter { item in
            guard !item.locked, let frame = frames[item.sample.sha256] else { return false }
            return frame.contains { $0.state == .accepted } && !frame.contains { $0.state == .pending }
        }
    }
    var confirmedFrames: Int { Set(confirmed.map { $0.sample.sha256 }).count }

    var destinations: String {
        Set(confirmed.map(\.origin)).sorted().map { $0 + "/" + ReviewStore.split }.joined(separator: "、")
    }

    func load() {
        guard !loaded, !busy else { return }
        run("正在读取复核记录…") { ("仅在本机保存 · 导入前请逐张核对", nil) }
    }

    func add(_ photos: [MacCapture]) {
        guard !photos.isEmpty, !busy else { return }
        state = nil
        query = ""
        run("正在保存 \(photos.count) 张整车图…") { [store] in
            var failed = 0
            var reason = ""
            let result = try store.ingest { receive in
                for photo in photos {
                    try autoreleasepool {
                        let pair: (FieldSample, Data)
                        do { pair = try photo.encode() }
                        catch {
                            failed += 1
                            if reason.isEmpty { reason = error.localizedDescription }
                            return
                        }
                        try receive(pair.0, pair.1)
                    }
                }
            }
            var summary = "新增 \(result.added) 张"
            if result.duplicates > 0 { summary += " · 重复 \(result.duplicates) 张，保留已有标注" }
            if failed > 0 { summary += " · \(failed) 张未加入（\(reason)）" }
            return (summary, result.firstID)
        }
    }

    func ingest(_ urls: [URL]) {
        guard !busy else { return }
        state = .pending
        query = ""
        run("正在校验采集包…") { [store] in
            let result = try store.ingest(urls)
            return ("新增 \(result.added) 张 · 跳过 \(result.duplicates) 张重复画面 · 逐块确认或排除同帧候选", result.firstID)
        }
    }

    func publishConfirmed(to custom: URL) {
        let rows = confirmed
        run("正在校验已有号码和图片…") { [store] in
            let result = try store.publish(rows, custom: custom)
            return ("已导入 \(result.imported) 张 · \(result.skipped) 张重复样本保留在已确认列表 · 已纳入独立测试集", nil)
        }
    }

    private func run(_ text: String, operation: @escaping () throws -> (String, String?)) {
        guard !busy else { return }
        busy = true
        message = text
        let previous = selection
        DispatchQueue.global(qos: .userInitiated).async { [store] in
            let result = Result { try operation() }
            let refreshed = Result { try store.load() }
            DispatchQueue.main.async { [self] in
                busy = false
                do {
                    items = try refreshed.get()
                    loaded = true
                    let visible = filtered
                    let focus = (try? result.get().1) ?? previous
                    selection = visible.first(where: { $0.id == focus })?.id ?? visible.first?.id
                    message = try result.get().0
                } catch {
                    message = "请检查上次操作和本机存储空间"
                    self.error = error.localizedDescription
                }
            }
        }
    }

    @discardableResult func update(_ row: ReviewItem) -> Bool {
        guard !busy, let index = items.firstIndex(where: { $0.id == row.id }),
              !items[index].locked else { return false }
        do {
            try store.save(row)
            items[index] = row
            return true
        } catch {
            self.error = error.localizedDescription
            return false
        }
    }

    func decide(_ row: ReviewItem) {
        let list = filtered
        let start = (list.firstIndex(where: { $0.id == row.id }) ?? -1) + 1
        let next = (list.dropFirst(start) + list.prefix(max(0, start-1))).first { $0.state == .pending }
        guard update(row) else { return }
        if let next { selection = next.id }
        else if !filtered.contains(where: { $0.id == row.id }) { selection = filtered.first?.id }
    }
}

struct ReviewWorkspace: View {
    @Bindable var review: ReviewSession
    @State private var publish = false
    @State private var removing: ReviewItem?
    @State private var statistics = false
    @AppStorage("customDataset") private var custom = FileManager.default.homeDirectoryForCurrentUser
        .appending(path: "Documents/data/datasets/lpr/datasets/custom").path

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 14) {
                Image(systemName: "viewfinder").foregroundStyle(Palette.tint).font(.title)
                Text("样本复核").font(.title2.bold())
                Text("\(Set(review.items.map { $0.sample.sha256 }).count) 张 · \(review.confirmedFrames) 张已确认").foregroundStyle(Palette.muted)
                Spacer()
                Button { statistics = true } label: { Label("省份分布", systemImage: "chart.bar") }
                    .buttonStyle(ActionStyle()).popover(isPresented: $statistics) { distribution }
                Button(action: openPackages) { Label("打开采集包", systemImage: "tray.and.arrow.down") }
                    .buttonStyle(ActionStyle()).keyboardShortcut("i", modifiers: [.command, .shift])
                Button { publish = true } label: { Label("导入测试集", systemImage: "folder.badge.plus") }
                    .buttonStyle(ActionStyle(primary: true)).disabled(review.confirmed.isEmpty)
            }.padding(.horizontal, 20).frame(height: 72)
            Divider()
            HSplitView {
                sidebar.frame(minWidth: 280, idealWidth: 320, maxWidth: 420)
                if let item = review.items.first(where: { $0.id == review.selection }) {
                    ReviewEditor(item: item, url: review.store.image(item), edit: { _ = review.update($0) },
                                 decide: review.decide, remove: { removing = item })
                        .id(item.id).frame(minWidth: 620, maxWidth: .infinity)
                } else {
                    ContentUnavailableView("等待复核", systemImage: "photo.stack",
                        description: Text("从识别列表加入照片，或拖入手机导出的 ZIP 采集包。"))
                        .frame(minWidth: 620, maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            Divider()
            HStack(spacing: 12) {
                if review.busy { ProgressView().controlSize(.small) }
                Text(review.message).lineLimit(2).help(review.message)
                Spacer()
                Button { chooseFolder() } label: { Label("更改 custom 目录", systemImage: "folder") }
                    .buttonStyle(.plain).help(custom)
            }.font(.callout).foregroundStyle(Palette.muted).frame(height: 46).padding(.horizontal, 20)
        }
        .disabled(review.busy).background(Palette.base).tint(Palette.tint).preferredColorScheme(.dark)
        .frame(minWidth: 990, minHeight: 630)
        .onAppear { review.load() }
        .dropDestination(for: URL.self) { files, _ in
            guard !review.busy, !files.isEmpty, files.allSatisfy({ $0.isFileURL && $0.pathExtension.lowercased() == "zip" })
            else { return false }
            review.ingest(files)
            return true
        }
        .alert("导入全部 \(review.confirmedFrames) 张已确认样本？", isPresented: $publish) {
            Button("取消", role: .cancel) {}
            Button("导入测试集") { review.publishConfirmed(to: URL(fileURLWithPath: custom)) }
        } message: {
            Text("写入 \(custom)/batches 下的新批次（\(review.destinations)）。跳过同图或同号样本。此批次只用于测试，不参与训练。")
        }
        .alert("删除整张照片和该图全部候选标注？", isPresented: Binding(
            get: { removing != nil }, set: { if !$0 { removing = nil } }), presenting: removing) { row in
            Button("取消", role: .cancel) {}
            Button("删除", role: .destructive) {
                do {
                    guard !review.busy else { return }
                    try review.store.remove(row)
                    review.items.removeAll { $0.sample.sha256 == row.sample.sha256 }
                    review.selection = review.filtered.first?.id
                } catch { review.error = error.localizedDescription }
            }
        } message: { _ in Text("原始文件和已导入 custom 的数据保留。") }
        .alert("复核操作未完成", isPresented: Binding(get: { review.error != nil }, set: { if !$0 { review.error = nil } })) {
            Button("知道了") { review.error = nil }
        } message: { Text(review.error ?? "") }
    }

    private var sidebar: some View {
        VStack(spacing: 12) {
            TextField("搜索读数或修正号码", text: $review.query)
                .textFieldStyle(.roundedBorder).padding(.horizontal, 14).padding(.top, 16)
            Picker("状态", selection: $review.state) {
                Text("全部").tag(ReviewState?.none)
                ForEach(ReviewState.allCases, id: \.self) { Text($0.rawValue).tag(Optional($0)) }
            }.pickerStyle(.segmented).labelsHidden().padding(.horizontal, 12)
            List(review.filtered, selection: $review.selection) { item in
                VStack(alignment: .leading, spacing: 7) {
                    HStack {
                        Text(item.number.isEmpty ? "未读出" : item.number).font(.headline.monospaced())
                        Spacer()
                        Text(item.state.rawValue).font(.caption).foregroundStyle(
                            item.state == .accepted ? Palette.tint : Palette.muted)
                    }
                    HStack {
                        if let count = item.candidateCount { Text("候选 \((item.candidateIndex ?? 0)+1)/\(count)") }
                        Text(item.platformName)
                        Text(item.sample.history ? "历史压缩图" : item.sample.source)
                        Spacer()
                        Text(Date(timeIntervalSince1970: Double(item.sample.capturedAt)/1000), format: .dateTime.month().day().hour().minute())
                    }.font(.caption).foregroundStyle(Palette.muted)
                }.padding(.vertical, 6).tag(item.id)
            }.scrollContentBackground(.hidden)
            if let row = review.items.first(where: { $0.id == review.selection }) {
                PlatePreview(item: row, url: review.store.image(row))
            }
        }.background(Palette.panel)
        .onChange(of: review.state) { _, _ in syncSelection() }
        .onChange(of: review.query) { _, _ in syncSelection() }
    }

    private func syncSelection() {
        let list = review.filtered
        if !list.contains(where: { $0.id == review.selection }) { review.selection = list.first?.id }
    }

    private var distribution: some View {
        let groups = Dictionary(grouping: review.items.filter { $0.state == .accepted || $0.state == .published }) {
            String($0.number.prefix(1))
        }.mapValues { Set($0.map(\.number)).count }
        return VStack(alignment: .leading, spacing: 16) {
            Text("已确认和已导入 · 按不同号码统计").font(.headline)
            LazyVGrid(columns: Array(repeating: GridItem(.flexible()), count: 5), spacing: 14) {
                ForEach(ReviewItem.provinces.map(String.init), id: \.self) { key in
                    HStack { Text(key); Text("\(groups[key, default: 0])").foregroundStyle(Palette.tint) }
                }
            }
        }.padding(20).frame(width: 430).preferredColorScheme(.dark)
    }

    private func openPackages() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.zip]
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK { review.ingest(panel.urls) }
    }

    private func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.message = "选择数据集中的 custom 目录"
        panel.directoryURL = URL(fileURLWithPath: custom)
        if panel.runModal() == .OK, let folder = panel.url {
            guard folder.lastPathComponent == "custom" else { review.error = "请选中名为 custom 的目录"; return }
            custom = folder.path
            review.message = "导入目录 · " + custom
        }
    }

}

private struct ReviewEditor: View {
    let item: ReviewItem
    let url: URL
    let edit: (ReviewItem) -> Void
    let decide: (ReviewItem) -> Void
    let remove: () -> Void
    @State private var image: NSImage?
    @State private var zoom = 1.0
    @State private var dragIndex: Int?
    @State private var draft: [[Double]]?
    private var points: [[Double]] { draft ?? item.corners }
    private var locked: Bool { item.locked }

    private func binding<T>(_ path: WritableKeyPath<ReviewItem, T>) -> Binding<T> {
        Binding(get: { item[keyPath: path] }, set: { value in
            var row = item
            row[keyPath: path] = value
            row.state = .pending
            row.reviewedAt = nil
            edit(row)
        })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("模型读数").foregroundStyle(Palette.muted)
                Text(item.sample.predicted.isEmpty ? "未读出" : item.sample.predicted).font(.headline.monospaced())
                if let problem = item.sample.problem { Text(problem).foregroundStyle(.orange) }
                Text(item.sample.model + (item.sample.fallback ? " · CTC 补读" : ""))
                    .foregroundStyle(Palette.muted).help(item.sample.weights ?? "历史版本未知")
                Spacer()
                Text("\(item.sample.width) × \(item.sample.height)").foregroundStyle(Palette.muted)
                Button(action: remove) { Image(systemName: "trash") }.help("删除本机复核副本")
            }
            canvas
            HStack(spacing: 12) {
                Button("重画四角") { binding(\.corners).wrappedValue = [] }.disabled(locked)
                Button("还原定位") { binding(\.corners).wrappedValue = item.sample.corners }.disabled(locked)
                Text(points.count == 4 ? "拖动角点微调" : "点选" + ["左上角","右上角","右下角","左下角"][points.count])
                    .foregroundStyle(Palette.muted)
                Spacer()
                Image(systemName: "magnifyingglass")
                Slider(value: $zoom, in: 1...6).frame(width: 115)
                Button("适应") { zoom = 1 }
            }
            HStack(spacing: 14) {
                TextField("输入完整车牌号", text: binding(\.number))
                    .font(.title2.monospaced().bold()).textFieldStyle(.roundedBorder)
                Picker("底色", selection: binding(\.color)) {
                    ForEach(ReviewItem.colors, id: \.self) { Text($0.isEmpty ? "未知" : $0).tag($0) }
                }.frame(width: 135)
                Picker("版式", selection: binding(\.doubleRow)) {
                    Text("单层").tag(false)
                    Text("双层").tag(true)
                }.labelsHidden().pickerStyle(.segmented).frame(width: 130)
            }.disabled(locked)
            HStack {
                Text(locked ? "已写入 custom，标注已锁定" : item.problem ?? "请核对四角、号码、底色及版式")
                    .foregroundStyle(item.problem == nil ? Palette.muted : .orange)
                Spacer()
                if !locked {
                    Button("排除") {
                        var row = item
                        row.state = .rejected
                        row.reviewedAt = nil
                        decide(row)
                    }.buttonStyle(ActionStyle())
                    Button("确认并继续") {
                        var row = item
                        if (try? row.accept()) != nil { decide(row) }
                    }.keyboardShortcut(.return, modifiers: .command)
                        .buttonStyle(ActionStyle(primary: true)).disabled(item.problem != nil || draft != nil)
                }
            }.frame(height: 40)
        }.padding(20)
        .onAppear { image = NSImage(contentsOf: url) }
    }

    private var canvas: some View {
        GeometryReader { geo in
            let ratio = min(geo.size.width / CGFloat(item.sample.width), geo.size.height / CGFloat(item.sample.height)) * zoom
            let size = CGSize(width: CGFloat(item.sample.width)*ratio, height: CGFloat(item.sample.height)*ratio)
            ScrollView([.horizontal, .vertical]) {
                ZStack(alignment: .topLeading) {
                    if let image { Image(nsImage: image).resizable().frame(width: size.width, height: size.height) }
                    Path { path in
                        for (i, point) in points.enumerated() {
                            let p = CGPoint(x: point[0]*size.width, y: point[1]*size.height)
                            if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
                        }
                        if points.count == 4 { path.closeSubpath() }
                    }.stroke(Palette.tint, lineWidth: 2)
                    ForEach(points.indices, id: \.self) { i in
                        Circle().fill(Palette.tint).stroke(.black, lineWidth: 1).frame(width: 14, height: 14)
                            .position(x: points[i][0]*size.width, y: points[i][1]*size.height)
                    }
                }.frame(width: size.width, height: size.height).contentShape(Rectangle())
                    .gesture(mark(size), including: locked ? .none : .all)
                    .frame(minWidth: geo.size.width, minHeight: geo.size.height)
            }.defaultScrollAnchor(.center)
        }.background(.black.opacity(0.45), in: .rect(cornerRadius: 12)).clipped()
    }

    private func mark(_ size: CGSize) -> some Gesture {
        DragGesture(minimumDistance: 0).onChanged { value in
            guard !locked else { return }
            if draft == nil {
                let p = value.startLocation
                let q = item.corners
                let distances = q.map { hypot($0[0] * size.width - p.x, $0[1] * size.height - p.y) }
                if q.count < 4 {
                    dragIndex = q.count
                    draft = q + [[0,0]]
                } else if let i = distances.indices.min(by: { distances[$0] < distances[$1] }), distances[i] < 22 {
                    dragIndex = i
                    draft = q
                }
            }
            if let i = dragIndex {
                draft?[i] = [max(0, min(1, value.location.x/size.width)), max(0, min(1, value.location.y/size.height))]
            }
        }.onEnded { _ in
            if let draft { binding(\.corners).wrappedValue = draft }
            dragIndex = nil
            draft = nil
        }
    }
}

/// Preview only. Training still samples the full JPEG at each model's input resolution.
private struct PlatePreview: View {
    let item: ReviewItem
    let url: URL
    @State private var result: CGImage?
    private static let context = CIContext(options: [.useSoftwareRenderer: true, .cacheIntermediates: false])
    private struct Key: Equatable { let id: String; let corners: [[Double]] }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Divider()
            Text("四角校正预览").font(.caption).foregroundStyle(Palette.muted)
            ZStack {
                RoundedRectangle(cornerRadius: 9).fill(Palette.base)
                if let result {
                    Image(decorative: result, scale: 1).resizable().interpolation(.high).scaledToFit().padding(8)
                } else {
                    Text("标注四角后显示车牌").foregroundStyle(Palette.muted)
                }
            }.frame(height: 120)
        }.padding([.horizontal, .bottom], 16)
        .task(id: Key(id: item.id, corners: item.corners)) {
            result = nil
            guard item.cornerProblem == nil, let image = CIImage(contentsOf: url) else { return }
            let pts = item.pixels.map { CIVector(x: $0[0], y: image.extent.height - $0[1]) }
            let output = image.applyingFilter("CIPerspectiveCorrection", parameters: [
                "inputTopLeft": pts[0], "inputTopRight": pts[1], "inputBottomRight": pts[2], "inputBottomLeft": pts[3]
            ])
            let rect = output.extent
            guard rect.width > 0, rect.height > 0, rect.width <= 16384, rect.height <= 16384 else { return }
            let scale = min(1, 640/rect.width, 260/rect.height)
            let preview = output.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            result = Self.context.createCGImage(preview, from: preview.extent)
        }
    }
}
