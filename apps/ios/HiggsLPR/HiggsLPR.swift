import AVFoundation
import PhotosUI
import SwiftUI

@main
struct HiggsLPRApp: App {
    var body: some Scene {
        WindowGroup {
            if let catalog = RecognizerCatalog.bundled, let initial = catalog.initial {
                RecognitionView(recognizers: catalog.recognizers, initial: initial).preferredColorScheme(.dark)
            } else {
                ContentUnavailableView("识别模型不可用", systemImage: "exclamationmark.triangle",
                                       description: Text("请检查模型清单或重新安装应用。"))
            }
        }
    }
}

struct RecognitionView: View {
    @Environment(\.scenePhase) private var phase
    let recognizers: [Recognizer]
    @State private var recognizer: Recognizer
    @State private var pendingRecognizer: Recognizer?
    @State private var camera = Camera()
    @State private var zoom = CameraZoom()
    @State private var pinchBase: CGFloat?
    @State private var auto = true
    @State private var live = false
    @State private var busy = false
    @State private var generation = 0
    @State private var photo: PhotosPickerItem?
    @State private var scan: Scan?
    @StateObject private var samples = SampleCollection()
    @State private var scanSource: ScanSource = .camera
    @StateObject private var history = ScanHistory()
    @State private var historyVisible = true
    @State private var selectedEntry: PlateRecord?
    @State private var showHistory = false
    @State private var showRules = false
    @State private var recordIDs: [UUID] = []
    @State private var index = 0
    @State private var liveProblem: LiveProblem?
    @State private var sampleID: String?
    @State private var edits: [String] = []
    @State private var status = "让车牌四角完整入镜，避开强反光"
    @State private var help = false
    private let mint = Color(red: 0.41, green: 0.95, blue: 0.76)
    private let panel = Color(red: 0.10, green: 0.16, blue: 0.20)

    init(recognizers: [Recognizer], initial: Recognizer) {
        self.recognizers = recognizers
        _recognizer = State(initialValue: initial)
    }

    var body: some View {
        VStack(spacing: 16) {
            HStack {
                Button { help = true } label: {
                    HStack(spacing: 7) {
                        Image(systemName: "viewfinder").foregroundStyle(mint).font(.title2.weight(.semibold))
                        Text("Higgs LPR").font(.title2.bold()).foregroundStyle(.white)
                    }.frame(minHeight: 44).contentShape(Rectangle())
                }.buttonStyle(.plain).accessibilityLabel("Higgs LPR 使用说明")
                Spacer(minLength: 2)
                modelMenu
                Button {
                    commitEdits()
                    showHistory = true
                } label: {
                    Image(systemName: "clock.arrow.circlepath").font(.title2.weight(.medium)).frame(width: 44, height: 44)
                }.accessibilityLabel("识别历史").disabled(busy)
            }.lineLimit(1).minimumScaleFactor(0.72)
            ZStack {
                RoundedRectangle(cornerRadius: 22).fill(panel)
                if let scan {
                    PhotoPreview(scan: scan, selected: index)
                } else if live {
                    CameraPreview(session: camera.session)
                        .gesture(MagnifyGesture().onChanged { gesture in
                            guard !busy else { return }
                            let base = pinchBase ?? zoom.ratio
                            pinchBase = base
                            camera.setZoom(base * gesture.magnification, smooth: false)
                        }.onEnded { _ in pinchBase = nil })
                    RoundedRectangle(cornerRadius: 12).stroke(mint, style: StrokeStyle(lineWidth: 2, dash: [14, 7]))
                        .aspectRatio(3.2, contentMode: .fit).padding(.horizontal, 42)
                        .allowsHitTesting(false)
                    if auto, let liveProblem { liveProblem }
                    if auto && zoom.automatic && !busy {
                        Text(zoom.searchStatus)
                            .font(.caption.weight(.medium)).monospacedDigit()
                            .foregroundStyle(.white).lineLimit(1).minimumScaleFactor(0.8)
                            .padding(.horizontal, 10).padding(.vertical, 6)
                            .background(.black.opacity(0.66), in: Capsule())
                            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomLeading)
                            .padding(12).allowsHitTesting(false)
                    }
                    if historyVisible && !history.recent.isEmpty {
                        ScanRail(entries: history.recent) { selectedEntry = $0 }
                            .disabled(busy)
                    }
                } else if !busy {
                    VStack(spacing: 16) {
                        Image(systemName: "car.front.waves.up").font(.system(size: 54)).foregroundStyle(mint)
                        Text("拍摄车辆或选择整车照片").font(.headline)
                        Text("支持多车牌与双层牌").foregroundStyle(.secondary)
                    }
                }
                if busy { ProgressView().padding().background(.thinMaterial, in: .circle) }
            }
            .frame(minHeight: 120, maxHeight: .infinity)
            .clipShape(RoundedRectangle(cornerRadius: 22))
            if live && zoom.limits.upperBound > zoom.limits.lowerBound {
                zoomControls.disabled(busy)
            }
            if let scan, scan.plates.indices.contains(index),
               edits.indices.contains(index), edits[index] == scan.plates[index].number, !busy {
                let plate = scan.plates[index]
                if let note = plate.fallbackNote {
                    Text(note + (plate.correctedZero ? "，第二位 0 按 O 显示，请核对" : "，请核对号码和底色"))
                        .font(.subheadline).foregroundStyle(.orange)
                } else if plate.correctedZero {
                    Text("第二位 0 按字母 O 显示，请核对").font(.subheadline).foregroundStyle(.orange)
                }
            }
            HStack {
                Text(status).font(.subheadline).foregroundStyle(.secondary).multilineTextAlignment(.center)
                if let scan {
                    let saved = sampleID.flatMap { id in samples.items.first { $0.id == id } }
                    let number = edits.indices.contains(index) ? edits[index] : ""
                    let collected = saved.map { row in
                        row.model == recognizer.name && (row.number == number ||
                            row.additionalPlates?.contains { $0.number == number } == true)
                    } ?? false
                    Button(collected ? "已采集" : "加入采集") {
                        sampleID = samples.collect(scan, index: index, source: scanSource, model: recognizer,
                                                   edit: normalizedNumber(number))
                    }.font(.subheadline.bold()).fixedSize().frame(minHeight: 44).disabled(busy || collected)
                } else if samples.continuous {
                    Button("停止采集 · \(samples.items.count)") { samples.continuous = false }
                        .font(.subheadline.bold()).foregroundStyle(.orange).fixedSize().frame(minHeight: 44)
                }
            }
            if let scan, !scan.plates.isEmpty {
                controls(scan).disabled(busy)
            } else if scan == nil {
                HStack(spacing: 10) {
                    if live && !history.recent.isEmpty {
                        Button { historyVisible.toggle() } label: {
                            Label("已扫 \(history.recent.count)", systemImage: historyVisible ? "eye" : "eye.slash")
                        }
                        .accessibilityHint(historyVisible ? "收起扫描列表" : "展开扫描列表")
                        Spacer()
                    }
                    Toggle(live ? "自动识别" : "多帧一致后自动复核", isOn: $auto)
                        .fixedSize(horizontal: live && !history.recent.isEmpty, vertical: false)
                        .onChange(of: auto) { _, value in
                            liveProblem = nil
                            camera.mode(value && !showHistory && !showRules && selectedEntry == nil)
                            if live { status = value ? "对准下一块车牌，多帧读数一致后复核" : "点拍照识别当前画面" }
                        }
                }.lineLimit(1).minimumScaleFactor(0.75).frame(minHeight: 44).disabled(busy)
            }
            HStack(spacing: 12) {
                PhotosPicker(selection: $photo, matching: .images) {
                    Label("相册", systemImage: "photo").frame(maxWidth: .infinity, minHeight: 52)
                        .background(panel, in: .rect(cornerRadius: 16))
                }
                Button {
                    if live { shoot() }
                    else { start() }
                } label: {
                    Label(live ? "拍照识别" : "开启相机", systemImage: "camera.fill")
                        .frame(maxWidth: .infinity, minHeight: 52).foregroundStyle(.black)
                        .background(mint, in: .rect(cornerRadius: 16))
                }
            }.font(.headline).disabled(busy)
        }
        .padding(18).tint(mint)
        .background(Color(red: 0.05, green: 0.09, blue: 0.12).ignoresSafeArea())
        .fullScreenCover(item: $selectedEntry) { item in
            ScanDetail(entry: item, history: history, samples: samples, model: recognizer, recentOnly: true).preferredColorScheme(.dark)
        }
        .sheet(isPresented: $showRules) {
            RuleSettings().tint(mint).preferredColorScheme(.dark)
        }
        .sheet(isPresented: $showHistory, onDismiss: {
            for (i, id) in recordIDs.enumerated() where edits.indices.contains(i) {
                if let item = history.entries.first(where: { $0.id == id }) { edits[i] = item.number }
            }
        }) {
            HistoryView(history: history, samples: samples, model: recognizer).tint(mint).preferredColorScheme(.dark)
        }
        .onChange(of: showHistory || showRules || selectedEntry != nil) { _, covered in
            if covered { liveProblem = nil }
            if live { camera.mode(auto && !covered) }
        }
        .alert("无法读写本机识别历史", isPresented: $history.storageError) {
            Button("知道了", role: .cancel) {}
        } message: { Text("请检查存储空间，最近的改动可能未保存。") }
        .sampleNotice(samples)
        .overlay { if phase != .active { Color.black.ignoresSafeArea() } }
        .onChange(of: photo) { _, item in
            guard let item else { return }
            let id = begin()
            status = "正在读取照片…"
            Task {
                do {
                    guard let data = try await item.loadTransferable(type: Data.self) else { throw Camera.Failure.image }
                    guard id == generation else { return }
                    camera.photo(data, recognizer: recognizer) { complete($0, id: id, source: .album) }
                } catch { complete(.failure(error), id: id) }
            }
        }
        .onChange(of: phase) { _, next in
            if next == .background {
                samples.resetSession()
                liveProblem = nil
                commitEdits()
                selectedEntry = nil
                generation += 1
                camera.stop()
                live = false
                busy = false
                photo = nil
                status = scan == nil ? "相机已暂停，点开启相机继续" : "请对照原图核对号码"
            }
        }
        .alert("使用说明", isPresented: $help) {
            Button("知道了", role: .cancel) {}
        } message: {
            Text("默认四帧内三次读到同一号码后自动复核，成功后继续扫描。远处车牌请对准画面中央。自动变焦会逐渐放大寻找车牌，复核成功后平滑缩回 1×。途中发现新车牌会停下复核。倍率下方显示当前镜头和变焦方式，弱光下系统可能改用主摄裁切。双指缩放或点倍率可锁定，点「手动变焦」恢复自动。设备发热时会降低扫描频率。右下方可滚动查看最近 50 块不同车牌，点缩略图核对、修正或复制。点已扫可收起列表。\n\n拍照或选相册可查看大图，双指或双击缩放，单指拖动。点顶部模型名可切换模型并重读照片，也可进入识别设置。\n\n点顶部时钟查看记录或进入样本采集，默认在本机采集相册选图、拍照和实时复核通过的车牌，可在采集页关闭。本机保留最近 200 条记录和压缩照片，点记录可看大图，左滑删除或全部清空。系统可能从 iCloud 取图，复制会写入本机剪贴板。\n\nYOLO26 · 离线识别 · ONNX Runtime 1.22.0")
        }
    }

    private var zoomControls: some View {
        let available = auto && zoom.canSearch
        let searching = available && zoom.automatic
        return HStack(spacing: 3) {
            Button {
                camera.setZoom(searching ? zoom.ratio : 1, search: !searching, smooth: !searching)
            } label: {
                VStack(spacing: 1) {
                    Text((available ? (searching ? "自动变焦" : "手动变焦") : "当前倍率")
                         + String(format: " %.1f×", zoom.ratio)).monospacedDigit()
                    Text(zoom.lensStatus).foregroundStyle(.white)
                }
                .font(.caption.bold()).lineLimit(1).minimumScaleFactor(0.75).frame(width: 106, height: 44)
                .foregroundStyle(searching ? mint : .white)
                .background(panel, in: .rect(cornerRadius: 14))
            }
            .disabled(!available)
            .accessibilityHint(searching ? "锁定当前倍率" : "从一倍开始自动变焦")
            ForEach(zoom.presets, id: \.self) { value in
                let label = String(format: value == value.rounded() ? "%.0f" : "%.1f", value)
                Button { camera.setZoom(value) } label: {
                    Text("\(label)×").font(.subheadline.bold()).frame(width: 44, height: 44)
                        .foregroundStyle(abs(zoom.ratio - value) < 0.05 ? mint : .white)
                        .contentShape(Rectangle())
                }
                .accessibilityLabel("固定为\(label)倍")
            }
        }.buttonStyle(.plain)
    }

    private var modelMenu: some View {
        Menu {
            Section("选择识别模型") {
                ForEach(recognizers) { option in
                    Button {
                        guard option.id != recognizer.id else { return }
                        if let scan, edits != scan.plates.map(\.number) { pendingRecognizer = option }
                        else { switchModel(to: option) }
                    } label: {
                        if option.id == recognizer.id { Label(option.name, systemImage: "checkmark") }
                        else { Text(option.name) }
                    }
                }
            }
            Button { showRules = true } label: { Label("识别设置", systemImage: "slider.horizontal.3") }
        } label: {
            HStack(spacing: 6) {
                Text(recognizer.name)
                Image(systemName: "chevron.down").font(.caption2)
            }
            .font(.subheadline.weight(.semibold)).foregroundStyle(mint)
            .padding(.horizontal, 12).padding(.vertical, 9)
            .background(mint.opacity(0.12), in: .capsule).frame(minHeight: 44)
        }
        .disabled(busy)
        .accessibilityLabel("选择识别模型")
        .accessibilityValue(recognizer.name)
        .alert("重新识别这张照片？", isPresented: Binding(
            get: { pendingRecognizer != nil }, set: { if !$0 { pendingRecognizer = nil } }
        ), presenting: pendingRecognizer) { next in
            Button("切换到 \(next.name)", role: .destructive) { switchModel(to: next) }
            Button("取消", role: .cancel) {}
        } message: { _ in
            Text("切换模型后会清除手动修正。")
        }
    }

    private func switchModel(to next: Recognizer) {
        guard !busy else { return }
        generation += 1
        let id = generation
        let resume = live
        busy = true
        status = scan == nil ? "正在切换模型…" : "正在用 \(next.name) 重新识别…"
        camera.select(next, image: scan?.image) { result in
            guard id == generation else { return }
            busy = false
            switch result {
            case .success(let refreshed):
                recognizer = next
                UserDefaults.standard.set(next.id, forKey: "recognizer.v2")
                if let refreshed {
                    index = 0
                    recordIDs = []
                    complete(.success(refreshed), id: id)
                } else { status = "已切换到 \(next.name)" }
                if resume { start() }
            case .failure:
                let message = "切换失败，仍使用 \(recognizer.name)"
                if resume { start(message: message) }
                else { status = message }
            }
        }
    }

    private func controls(_ s: Scan) -> some View {
        let plate = s.plates[index]
        return VStack(spacing: 12) {
            HStack {
                if let crop = PlateImages.crop(s.image, around: plate) {
                    Image(decorative: crop, scale: 1).resizable().scaledToFit().frame(width: 86, height: 42)
                }
                VStack(alignment: .leading, spacing: 3) {
                    Text((edits[index] == plate.number ? "" : "原始结果 · ") + (plate.problem ?? "识别正常")).bold().foregroundStyle(plate.problem == nil ? mint : .orange)
                    HStack(spacing: 4) {
                        Text((plate.color.isEmpty ? "底色未知" : plate.color) + (plate.doubleRow ? " · 双层" : " · 单层"))
                        if !plate.number.isEmpty { Text("· 均分 \(plate.mean, specifier: "%.2f")") }
                    }.font(.caption).foregroundStyle(.secondary).lineLimit(1).minimumScaleFactor(0.7)
                }
                Spacer(minLength: 0)
                if s.plates.count > 1 {
                    Button("\(index+1)/\(s.plates.count)  下一块") {
                        index = (index + 1) % s.plates.count
                        status = "请对照高亮框核对号码"
                    }
                }
            }.font(.subheadline)
            HStack {
                TextField(plate.number.isEmpty ? "未读出，点此修正" : "修正号码", text: editBinding(index))
                    .textInputAutocapitalization(.characters).autocorrectionDisabled()
                    .font(.title.bold().monospaced()).minimumScaleFactor(0.6)
                    .submitLabel(.done).onSubmit { commitEdits() }
                Button("复制") {
                    let value = edits[index].uppercased()
                        .replacingOccurrences(of: #"[\s·•.\-　]"#, with: "", options: .regularExpression)
                    guard value.range(of: #"^[A-Z0-9一-龥]{5,10}$"#, options: .regularExpression) != nil else {
                        status = "请输入 5 至 10 位汉字、字母或数字"
                        return
                    }
                    edits[index] = value
                    commitEdits()
                    copyNumber(value)
                    status = "号码已复制到本机剪贴板"
                }.disabled(edits[index].isEmpty)
            }.padding().background(panel, in: .rect(cornerRadius: 14))
        }
    }

    private func editBinding(_ i: Int) -> Binding<String> {
        let id = generation
        return Binding(
            get: { id == generation && edits.indices.contains(i) ? edits[i] : "" },
            set: { if id == generation && edits.indices.contains(i) { edits[i] = $0 } }
        )
    }

    private func shoot() {
        let id = generation
        busy = true
        status = "正在识别…"
        camera.shoot()
        Task {
            try? await Task.sleep(for: .seconds(10))
            if id == generation && live && busy {
                generation += 1
                camera.stop()
                live = false
                busy = false
                status = "相机响应超时，请重试或从相册选图"
            }
        }
    }

    private func commitEdits() {
        for (i, id) in recordIDs.enumerated() where edits.indices.contains(i) {
            let value = normalizedNumber(edits[i])
            if value.range(of: #"^[A-Z0-9一-龥]{5,10}$"#, options: .regularExpression) != nil {
                history.edit(id, to: value)
            }
        }
    }

    private func begin() -> Int {
        commitEdits()
        recordIDs = []
        generation += 1
        camera.stop()
        zoom = CameraZoom()
        pinchBase = nil
        samples.resetSession()
        liveProblem = nil
        sampleID = nil
        live = false
        busy = true
        scan = nil
        edits = []
        index = 0
        return generation
    }

    private func start(message: String? = nil) {
        let id = begin()
        status = "正在开启相机…"
        Task {
            let allowed = await AVCaptureDevice.requestAccess(for: .video)
            guard id == generation else { return }
            guard allowed else { complete(.failure(Camera.Failure.camera), id: id); return }
            busy = false
            live = true
            status = message ?? (auto ? "对准车牌，多帧读数一致后自动复核" : "点拍照识别当前画面")
            camera.start(auto: auto, recognizer: recognizer, onPreview: { preview in
                guard id == generation, live, auto, !busy, !showHistory, !showRules, selectedEntry == nil else { return }
                liveProblem = preview
            }, onVerified: { result in
                guard id == generation, live, auto, !busy, !showHistory, !showRules, selectedEntry == nil else { return }
                samples.collect(result, index: 0, source: .live, model: recognizer, live: true)
                withAnimation(.easeOut(duration: 0.22)) { _ = history.add(result, source: .live, model: recognizer.name, weights: recognizer.weights_sha256) }
                status = "继续扫描 · 点时钟查看识别历史"
            }) { complete($0, id: id, source: .camera) }
            camera.observeZoom { value in
                guard id == generation, live else { return }
                if zoom.ratio != value.ratio { liveProblem = nil }
                zoom = value
            }
        }
    }

    private func complete(_ result: Result<Scan, Error>, id: Int, source: ScanSource? = nil) {
        guard id == generation else { return }
        live = false
        busy = false
        photo = nil
        switch result {
        case .success(let result):
            scan = result
            if let source {
                scanSource = source
                recordIDs = history.add(result, source: source, model: recognizer.name, weights: recognizer.weights_sha256)
                if samples.continuous {
                    sampleID = samples.collect(result, index: 0, source: source, model: recognizer, automatic: true)
                }
            }
            edits = result.plates.map(\.number)
            status = edits.isEmpty ? "未定位到车牌，请靠近或调整光线" :
                "本帧处理 \(result.duration) ms · 点击号码可修正"
        case .failure(let error): status = error.localizedDescription
        }
    }
}
