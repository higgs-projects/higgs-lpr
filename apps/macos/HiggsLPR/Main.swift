import SwiftUI

enum Palette {
    static let base = Color(red: 0.049, green: 0.084, blue: 0.11)
    static let panel = Color(red: 0.084, green: 0.134, blue: 0.17)
    static let tint = Color(red: 0.41, green: 0.95, blue: 0.76)
    static let line = Color.white.opacity(0.09)
    static let muted = Color(red: 0.62, green: 0.71, blue: 0.76)
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let review = ReviewSession()
    let batch: Batch? = {
        guard let catalog = RecognizerCatalog.bundled, let initial = catalog.initial else { return nil }
        return Batch(catalog: catalog, initial: initial)
    }()

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) { batch?.shutdown() }
}

@main
struct HiggsLPR: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    private var batch: Batch? { delegate.batch }

    var body: some Scene {
        Window("Higgs LPR", id: "library") {
            Group {
                if let batch {
                    Workspace(batch: batch, review: delegate.review)
                        .onOpenURL { batch.add([$0]) }
                } else {
                    ContentUnavailableView("无法读取模型清单", systemImage: "exclamationmark.triangle",
                                           description: Text("请检查应用内的 models 目录并重新构建。"))
                }
            }
            .frame(minWidth: 1020, minHeight: 630)
            .preferredColorScheme(.dark)
        }
        .defaultSize(width: 1240, height: 780)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("添加图片…") { batch?.choose(folder: false) }.keyboardShortcut("o")
                Button("导入文件夹…") { batch?.choose(folder: true) }.keyboardShortcut("o", modifiers: [.command,.shift])
                Divider()
                Button("导出全部结果…") { batch?.export() }.keyboardShortcut("e")
                    .disabled(batch?.finished == 0)
            }
        }
        Window("Higgs LPR · 样本复核", id: "review") {
            ReviewWorkspace(review: delegate.review)
        }.defaultSize(width: 1190, height: 790).windowResizability(.contentMinSize)
    }
}

struct Workspace: View {
    @Environment(\.openWindow) private var openWindow
    @Bindable var batch: Batch
    let review: ReviewSession
    @State private var targeted = false
    @State private var confirmClear = false
    @State private var showRules = false
    @State private var nextRecognizer: Recognizer?
    @State private var showHelp = false

    var body: some View {
        VStack(spacing: 0) {
            toolbar
            Divider()
            HSplitView {
                Library(batch: batch, reviewBusy: review.busy, submit: submit)
                    .frame(minWidth: 438, idealWidth: 500, maxWidth: 700)
                Inspector(job: batch.selected, empty: batch.jobs.isEmpty, reviewBusy: review.busy || batch.switching,
                          addToReview: { job in
                              if let photo = MacCapture(job, model: batch.recognizer) { submit([photo]) }
                          }) {
                    if let example = InputFiles.example { batch.add([example]) }
                }.frame(minWidth: 550, maxWidth: .infinity)
            }
            Divider()
            progress
        }
        .background(Palette.base).tint(Palette.tint)
        .overlay {
            if targeted {
                RoundedRectangle(cornerRadius: 14).fill(Palette.tint.opacity(0.07))
                    .strokeBorder(Palette.tint, lineWidth: 3).padding(6).allowsHitTesting(false)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            let files = urls.filter(\.isFileURL)
            guard !files.isEmpty else { return false }
            batch.add(files)
            return true
        } isTargeted: { targeted = $0 }
        .sheet(isPresented: $showRules) { RuleSettings().tint(Palette.tint) }
        .sheet(isPresented: $batch.capturing, onDismiss: { batch.advance() }) {
            CapturePanel(recognizer: batch.recognizer) { batch.capture($0) }
        }
        .alert("清空识别列表？", isPresented: $confirmClear) {
            Button("取消", role: .cancel) {}
            Button("清空", role: .destructive) { batch.clear() }
        } message: { Text("结果和手动修正将被清除。原始图片会保留。") }
        .alert("重新识别全部图片？", isPresented: Binding(
            get: { nextRecognizer != nil }, set: { if !$0 { nextRecognizer = nil } }), presenting: nextRecognizer) { recognizer in
            Button("取消", role: .cancel) {}
            Button("切换并重新识别") { batch.changeRecognizer(recognizer) }
        } message: { recognizer in
            Text("将用 \(recognizer.name) 重新处理 \(batch.jobs.count) 张图片。现有结果和手动修正将被替换。")
        }
        .alert("Higgs LPR", isPresented: Binding(get: { batch.message != nil },
                                             set: { if !$0 { batch.message = nil } })) {
            Button("好") { batch.message = nil }
        } message: { Text(batch.message ?? "") }
        .alert("使用说明", isPresented: $showHelp) {
            Button("知道了") {}
        } message: {
            Text("用 ⌘O 多选照片，或用 ⇧⌘O 递归导入文件夹。也可以从 Finder 拖入文件和目录。\n\n选中一行编辑号码，点「加入复核」保存该图的全部候选。点「批量复核」保存筛选出的照片。复核确认后可导入自采测试集。\n\n⌘E 导出完整列表，包含文件路径，每块车牌一行。退出应用会清除识别列表，复核记录保存在本机。")
        }
#if DEBUG
        .task { await Smoke.runIfRequested(batch) }
#endif
    }

    private func submit(_ photos: [MacCapture]) {
        review.add(photos)
        openWindow(id: "review")
    }

    private var toolbar: some View {
        HStack(spacing: 14) {
            Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 46, height: 46)
            Text("Higgs LPR").font(.system(size: 21, weight: .bold, design: .rounded))
            Divider().frame(height: 22).padding(.horizontal, 4)
            Text("识别模型").foregroundStyle(Palette.muted)
            Menu {
                ForEach(batch.recognizers) { option in
                    Button {
                        guard option.id != batch.recognizer.id else { return }
                        if batch.jobs.isEmpty { batch.changeRecognizer(option) }
                        else { nextRecognizer = option }
                    } label: {
                        if batch.recognizer.id == option.id { Label(option.name, systemImage: "checkmark") }
                        else { Text(option.name) }
                    }
                }
            } label: {
                HStack(spacing: 9) {
                    Text(batch.recognizer.name).fontWeight(.medium)
                    Image(systemName: "chevron.down").font(.caption)
                }
                .padding(.horizontal, 12).frame(height: 32)
                .background(Palette.tint.opacity(0.1), in: .rect(cornerRadius: 8))
            }
            .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
            .foregroundStyle(Palette.tint).disabled(batch.switching)
            Button { showRules = true } label: {
                Label("识别设置", systemImage: "slider.horizontal.3").labelStyle(.iconOnly)
            }
            .disabled(batch.switching || batch.importing > 0 || batch.remaining > 0)
            .keyboardShortcut(",", modifiers: .command)
            .help("识别设置 ⌘, · 当前批次完成后可修改")
            Spacer()
            Button { openWindow(id: "review") } label: { Label("样本复核", systemImage: "checklist") }
                .buttonStyle(ActionStyle())
            Button { batch.capturing = true } label: { Label("摄像头", systemImage: "camera") }
                .buttonStyle(ActionStyle()).disabled(batch.switching)
            Button { batch.choose(folder: false) } label: { Label("添加图片", systemImage: "photo.on.rectangle") }
                .buttonStyle(ActionStyle()).help("多选图片 ⌘O")
            Button { batch.choose(folder: true) } label: { Label("导入文件夹", systemImage: "folder.badge.plus") }
                .buttonStyle(ActionStyle(primary: true)).help("包含子目录 ⇧⌘O")
            Button { showHelp = true } label: { Image(systemName: "questionmark.circle").font(.title3) }
                .buttonStyle(.plain).foregroundStyle(Palette.muted).help("使用说明")
        }
        .padding(.horizontal, 20).frame(height: 76)
    }

    private var progress: some View {
        HStack(spacing: 14) {
            if batch.importing > 0 || batch.switching {
                ProgressView().controlSize(.small)
                Text(batch.switching ? "正在加载模型…" : "正在查找图片…")
            } else if batch.jobs.isEmpty {
                Label("本机离线识别", systemImage: "lock.shield")
            } else {
                Image(systemName: batch.remaining == 0 ? "checkmark.circle.fill" : batch.paused ? "pause.circle" : "clock")
                    .foregroundStyle(Palette.tint)
                Text(batch.remaining == 0 ? "处理完成" : batch.paused ? "已暂停" : "正在识别")
                ProgressView(value: Double(batch.finished), total: Double(batch.jobs.count)).frame(width: 142)
                Text("\(batch.finished) / \(batch.jobs.count) 张").monospacedDigit()
                if batch.remaining > 0 {
                    Button(batch.paused ? "继续" : "暂停") { batch.togglePause() }.controlSize(.small)
                }
            }
            Spacer()
            if !batch.jobs.isEmpty {
                Text("已识别 \(batch.matched)   ·   待核对 \(batch.review)   ·   未定位 \(batch.finished - batch.matched - batch.review - batch.failed)   ·   失败 \(batch.failed)")
                    .monospacedDigit()
                Divider().frame(height: 14)
                Button { confirmClear = true } label: { Label("清空列表", systemImage: "trash") }
                    .buttonStyle(.plain).disabled(batch.switching)
            } else { Text("⌘O  添加图片     ⇧⌘O  导入文件夹") }
        }.font(.callout).foregroundStyle(Palette.muted).padding(.horizontal, 22).frame(height: 44)
    }
}

struct ActionStyle: ButtonStyle {
    var primary = false
    @Environment(\.isEnabled) private var enabled
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.font(.system(size: 13, weight: .semibold))
            .foregroundStyle(primary ? Palette.base : Color.white)
            .padding(.horizontal, 15).frame(height: 34)
            .background(primary ? Palette.tint : Color.white.opacity(0.09), in: .rect(cornerRadius: 8))
            .opacity(enabled ? (configuration.isPressed ? 0.66 : 1) : 0.38)
            .contentShape(Rectangle())
    }
}

struct Library: View {
    @Bindable var batch: Batch
    let reviewBusy: Bool
    let submit: ([MacCapture]) -> Void
    @State private var pending = [MacCapture]()

    var body: some View {
        let rows = batch.visible
        VStack(spacing: 0) {
            listHeader(rows)
            Table(rows, selection: $batch.selection) {
                TableColumn("文件名") { item in
                    HStack(spacing: 8) {
                        Image(systemName: item.snapshot == nil ? "photo" : "camera").foregroundStyle(Palette.muted)
                        Text(item.name).lineLimit(1).truncationMode(.middle)
                    }.frame(height: 38).help(item.url?.path ?? item.name)
                }.width(min: 130, ideal: 200)
                TableColumn("车牌号码") { item in
                    HStack(spacing: 5) {
                        Text(item.numbers.first.map { $0.isEmpty ? "未读出" : $0 } ?? "—").font(.system(size: 13, weight: .medium, design: .monospaced))
                        if item.plates.count > 1 { Text("+\(item.plates.count - 1)").font(.caption) }
                        if item.hasEdits { Image(systemName: "pencil").font(.caption) }
                    }.lineLimit(1)
                }.width(min: 115, ideal: 132, max: 180)
                TableColumn("状态") { item in
                    HStack(spacing: 6) {
                        Circle().frame(width: 6, height: 6)
                        Text(item.state.rawValue)
                    }.foregroundStyle(color(item.state)).font(.callout)
                }.width(76)
            }.scrollContentBackground(.hidden).alternatingRowBackgrounds(.disabled)
            .overlay {
                if rows.isEmpty {
                    VStack(spacing: 12) {
                        Image(systemName: batch.jobs.isEmpty ? "rectangle.stack" : "magnifyingglass")
                            .font(.system(size: 28, weight: .light))
                        Text(batch.jobs.isEmpty ? "导入后，这里会逐张显示结果" : "没有符合条件的图片")
                    }.foregroundStyle(Palette.muted)
                }
            }
        }.background(Palette.panel)
        .onChange(of: batch.query) { syncSelection() }
        .onChange(of: batch.filter) { syncSelection() }
        .onChange(of: batch.finished) { if batch.filter != nil || !batch.query.isEmpty { syncSelection() } }
        .alert("将当前列表的 \(pending.count) 张照片加入复核？", isPresented: Binding(
            get: { !pending.isEmpty }, set: { if !$0 { pending = [] } }), presenting: pending) { photos in
            Button("取消", role: .cancel) {}
            Button("加入复核") { submit(photos) }.disabled(reviewBusy)
        } message: { _ in
            Text("只保存筛选范围内已处理的照片，包括未定位的图片。每张原图保存一次，同帧候选可逐块复核，跳过内置示例和读取失败的文件。人工确认并导入后才写入自采测试集。")
        }
    }

    private func syncSelection() {
        let rows = batch.visible
        if !rows.contains(where: { $0.id == batch.selection }) { batch.selection = rows.first?.id }
    }

    private func color(_ state: JobState) -> Color {
        switch state {
        case .matched: return Palette.tint
        case .review: return .orange
        case .empty: return .secondary
        case .failed: return .red
        case .running: return .cyan
        case .queued: return Palette.muted
        }
    }

    private func listHeader(_ rows: [PhotoJob]) -> some View {
        VStack(spacing: 0) {
            HStack {
                Text("识别列表").font(.title3.bold())
                Text("\(batch.jobs.count)").monospacedDigit().foregroundStyle(Palette.muted)
                    .padding(.horizontal, 8).padding(.vertical, 2).background(.white.opacity(0.07), in: .capsule)
                Spacer()
                Button {
                    pending = rows.compactMap { MacCapture($0, model: batch.recognizer) }
                } label: { Label("批量复核", systemImage: "checklist") }
                    .buttonStyle(.plain).foregroundStyle(Palette.tint)
                    .disabled(reviewBusy || batch.switching || !rows.contains(where: \.canReview))
                    .help("将当前筛选中的已处理照片加入样本复核")
                Button { batch.export() } label: { Label("导出 CSV", systemImage: "square.and.arrow.up") }
                    .buttonStyle(.plain).foregroundStyle(Palette.tint)
                    .disabled(batch.finished == 0).help("导出完整列表 ⌘E")
            }.padding(.bottom, 15)
            HStack(spacing: 10) {
                HStack {
                    Image(systemName: "magnifyingglass").foregroundStyle(Palette.muted)
                    TextField("搜索文件名或车牌号", text: $batch.query).textFieldStyle(.plain)
                    if !batch.query.isEmpty {
                        Button { batch.query = "" } label: { Image(systemName: "xmark.circle.fill") }.buttonStyle(.plain)
                    }
                }.padding(.horizontal, 10).frame(height: 32).background(Palette.base, in: .rect(cornerRadius: 8))
                Picker("筛选状态", selection: $batch.filter) {
                    Text("全部状态").tag(JobState?.none)
                    ForEach([JobState.matched, .review, .empty, .failed, .queued, .running], id: \.self) { state in
                        Text(state.rawValue).tag(Optional(state))
                    }
                }.labelsHidden().frame(width: 108)
            }
        }.padding(18).background(Palette.panel)
    }
}
