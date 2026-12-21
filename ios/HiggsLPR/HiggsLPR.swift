import AVFoundation
import PhotosUI
import SwiftUI

@main
struct HiggsLPRApp: App {
    var body: some Scene {
        WindowGroup { ReaderView().preferredColorScheme(.dark) }
    }
}

struct ReaderView: View {
    @Environment(\.scenePhase) private var phase
    @State private var camera = Camera()
    @State private var auto = true
    @State private var live = false
    @State private var busy = false
    @State private var generation = 0
    @State private var photo: PhotosPickerItem?
    @State private var scan: Scan?
    @State private var index = 0
    @State private var edits: [String] = []
    @State private var status = "让车牌四角完整入镜，避开强反光"
    @State private var help = false
    private let mint = Color(red: 0.41, green: 0.95, blue: 0.76)
    private let panel = Color(red: 0.10, green: 0.16, blue: 0.20)

    var body: some View {
        VStack(spacing: 16) {
            HStack {
                Image(systemName: "viewfinder").foregroundStyle(mint)
                Text("Higgs LPR").font(.title2.bold())
                Spacer()
                Label("本机识别", systemImage: "iphone").font(.caption).foregroundStyle(mint)
                Button { help = true } label: { Image(systemName: "questionmark.circle").font(.title2) }
                    .accessibilityLabel("帮助")
            }
            ZStack {
                RoundedRectangle(cornerRadius: 22).fill(panel)
                if let scan {
                    still(scan)
                } else if live {
                    CameraPreview(session: camera.session)
                    RoundedRectangle(cornerRadius: 12).stroke(mint, style: StrokeStyle(lineWidth: 2, dash: [14, 7]))
                        .aspectRatio(3.2, contentMode: .fit).padding(.horizontal, 42)
                } else if !busy {
                    VStack(spacing: 16) {
                        Image(systemName: "car.front.waves.up").font(.system(size: 54)).foregroundStyle(mint)
                        Text("拍摄车辆或选择整车照片").font(.headline)
                        Text("支持多车牌与双层牌").foregroundStyle(.secondary)
                    }
                }
                if busy { ProgressView().padding().background(.thinMaterial, in: .circle) }
            }
            .clipShape(RoundedRectangle(cornerRadius: 22))
            .frame(minHeight: 120, maxHeight: .infinity)
            Text(status).font(.subheadline).foregroundStyle(.secondary).multilineTextAlignment(.center)
            if let scan, !scan.plates.isEmpty {
                controls(scan)
            } else if scan == nil {
                Toggle("三帧一致后自动复核", isOn: $auto)
                    .onChange(of: auto) { _, value in camera.mode(value) }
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
        .overlay { if phase != .active { Color.black.ignoresSafeArea() } }
        .onChange(of: photo) { _, item in
            guard let item else { return }
            let id = begin()
            status = "正在读取照片…"
            Task {
                do {
                    guard let data = try await item.loadTransferable(type: Data.self) else { throw Camera.Failure.image }
                    guard id == generation else { return }
                    camera.photo(data) { complete($0, id: id) }
                } catch { complete(.failure(error), id: id) }
            }
        }
        .onChange(of: phase) { _, next in
            if next == .background {
                generation += 1
                camera.stop()
                live = false
                busy = false
                photo = nil
                if scan == nil { status = "相机已暂停，点开启相机继续" }
            }
        }
        .alert("使用说明", isPresented: $help) {
            Button("知道了", role: .cancel) {}
        } message: {
            Text("打开相机后将车牌放在画面中央，或选取相册照片。多块车牌可切换核对。颜色和字符分数仅作参考，复制前请人工确认。\n\n应用不上传照片或保存历史。系统可能从 iCloud 取图，复制会写入本机剪贴板。\n\nYOLO26 · 离线识别 · ONNX Runtime 1.22.0")
        }
    }

    private func still(_ s: Scan) -> some View {
        Image(decorative: s.image, scale: 1).resizable().aspectRatio(contentMode: .fit)
            .overlay {
                GeometryReader { box in
                    ForEach(s.plates.indices, id: \.self) { i in
                        Path { path in
                            for (j, corner) in s.plates[i].corners.enumerated() {
                                let p = corner.cgPointValue
                                let pt = CGPoint(x: p.x * box.size.width, y: p.y * box.size.height)
                                if j == 0 { path.move(to: pt) } else { path.addLine(to: pt) }
                            }
                            path.closeSubpath()
                        }.stroke(i == index ? mint : .white.opacity(0.65), lineWidth: i == index ? 3 : 1)
                    }
                }
            }
    }

    private func controls(_ s: Scan) -> some View {
        let plate = s.plates[index]
        return VStack(spacing: 12) {
            HStack {
                Text(plate.color + (plate.doubleRow ? " · 双层" : " · 单层"))
                Spacer()
                Text("字符均分 \(plate.mean, specifier: "%.2f")").foregroundStyle(.secondary)
                if s.plates.count > 1 {
                    Button("\(index+1)/\(s.plates.count)  下一块") {
                        index = (index + 1) % s.plates.count
                        status = "请对照高亮框核对号码"
                    }
                }
            }.font(.subheadline)
            HStack {
                TextField("修正号码", text: editBinding(index))
                    .textInputAutocapitalization(.characters).autocorrectionDisabled()
                    .font(.title.bold().monospaced()).minimumScaleFactor(0.6)
                    .submitLabel(.done)
                Button("复制") {
                    let value = edits[index].uppercased()
                        .replacingOccurrences(of: #"[\s·•.\-　]"#, with: "", options: .regularExpression)
                    guard value.range(of: #"^[A-Z0-9一-龥]{5,10}$"#, options: .regularExpression) != nil else {
                        status = "请输入 5 至 10 位汉字、字母或数字"
                        return
                    }
                    edits[index] = value
                    UIPasteboard.general.setItems([["public.utf8-plain-text": value]],
                        options: [.localOnly: true, .expirationDate: Date().addingTimeInterval(120)])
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

    private func begin() -> Int {
        generation += 1
        camera.stop()
        live = false
        busy = true
        scan = nil
        edits = []
        index = 0
        return generation
    }

    private func start() {
        let id = begin()
        status = "正在开启相机…"
        Task {
            let allowed = await AVCaptureDevice.requestAccess(for: .video)
            guard id == generation else { return }
            guard allowed else { complete(.failure(Camera.Failure.camera), id: id); return }
            busy = false
            live = true
            status = "保持车牌居中，也可以点拍照识别"
            camera.start(auto: auto) { complete($0, id: id) }
        }
    }

    private func complete(_ result: Result<Scan, Error>, id: Int) {
        guard id == generation else { return }
        live = false
        busy = false
        photo = nil
        switch result {
        case .success(let result):
            scan = result
            edits = result.plates.map(\.number)
            status = edits.isEmpty ? "未读到可用号码，请靠近或调整光线" :
                "本帧处理 \(result.duration) ms · 点击号码可修正"
        case .failure(let error): status = error.localizedDescription
        }
    }
}
