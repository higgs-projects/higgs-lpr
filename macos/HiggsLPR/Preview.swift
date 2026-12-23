import AVFoundation
import SwiftUI

struct Inspector: View {
    let job: PhotoJob?
    let empty: Bool
    let reviewBusy: Bool
    let addToReview: (PhotoJob) -> Void
    let demo: () -> Void
    @State private var image: CGImage?
    private var selected: Int { job?.target ?? 0 }
    @State private var loadFailed = false
    @State private var copied = false
    @State private var editing = false
    @State private var draft = ""

    var body: some View {
        VStack(spacing: 16) {
            HStack(spacing: 12) {
                Text("图片预览").font(.title3.bold())
                if let job {
                    Text(job.name).lineLimit(1).truncationMode(.middle).foregroundStyle(Palette.muted)
                }
                Spacer()
                if let job, job.canReview {
                    Button { addToReview(job) } label: { Label("加入复核", systemImage: "plus.rectangle.on.folder") }
                        .buttonStyle(.plain).foregroundStyle(Palette.tint).disabled(reviewBusy)
                        .help("保留整车图和当前车牌标注，确认后可导入自采测试集")
                }
                if let job, let url = job.url {
                    Button { NSWorkspace.shared.activateFileViewerSelecting([url]) } label: {
                        Image(systemName: "folder")
                    }.help("在 Finder 中显示").buttonStyle(.plain)
                }
            }.frame(height: 24)
            ZStack {
                RoundedRectangle(cornerRadius: 14).fill(Color.black.opacity(0.26))
                if let job, let image {
                    AnnotatedImage(image: image, plates: job.plates,
                                   selected: Binding(get: { job.target }, set: { job.target = $0 }))
                } else if job != nil {
                    if loadFailed { Label("图片无法预览", systemImage: "photo.badge.exclamationmark") }
                    else { ProgressView() }
                } else if empty {
                    welcome
                } else { Text("从列表中选择一张图片").foregroundStyle(Palette.muted) }
            }.frame(maxWidth: .infinity, maxHeight: .infinity)
            .clipShape(.rect(cornerRadius: 14))
            if let job {
                if job.plates.indices.contains(selected) {
                    details(job, job.plates[selected])
                } else {
                    HStack {
                        Image(systemName: job.state == .failed ? "exclamationmark.triangle" : "viewfinder")
                        Text(job.error.isEmpty ? (job.state == .empty && job.canReview
                            ? "未定位到车牌，可点「加入复核」手动标注四角" : job.state.rawValue) : job.error)
                        Spacer()
                    }.padding(20).frame(minHeight: 92).background(Palette.panel, in: .rect(cornerRadius: 12))
                }
            }
        }
        .padding(22)
        .task(id: job?.id) {
            copied = false
            loadFailed = false
            image = job?.snapshot
            guard let url = job?.url else { return }
            let source = await Task.detached(priority: .userInitiated) { try? InputFiles.image(url) }.value
            guard !Task.isCancelled else { return }
            image = source
            loadFailed = source == nil
        }
        .onChange(of: job?.state) { copied = false }
        .onChange(of: selected) { copied = false }
        .alert("修正车牌号码", isPresented: $editing) {
            TextField("车牌号", text: $draft)
            Button("取消", role: .cancel) {}
            Button("保存") {
                guard let value = PhotoJob.clean(draft), let job, job.numbers.indices.contains(selected) else { return }
                job.numbers[selected] = value
                copied = false
            }.disabled(PhotoJob.clean(draft) == nil)
        } message: { Text("请输入 5 至 10 位汉字、字母或数字。修正会用于导出和新加入的复核样本，已有复核记录保持不变。") }
    }

    private var welcome: some View {
        ZStack {
            RadialGradient(colors: [Palette.tint.opacity(0.08), .clear], center: .center, startRadius: 0, endRadius: 290)
            RoundedRectangle(cornerRadius: 13)
                .strokeBorder(Palette.muted.opacity(0.28), style: StrokeStyle(lineWidth: 1.4, dash: [6,6]))
            VStack(spacing: 14) {
                Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 118, height: 118)
                Text("拖入图片或文件夹").font(.title2.bold())
                Text("支持多选图片，自动扫描子目录").foregroundStyle(Palette.muted)
                Button(action: demo) { Label("试用示例照片", systemImage: "play.circle") }
                    .buttonStyle(ActionStyle()).padding(.top, 10)
            }
        }
    }

    private func details(_ job: PhotoJob, _ plate: PLReading) -> some View {
        VStack(alignment: .leading, spacing: 13) {
            HStack {
                if !plate.color.isEmpty {
                    Circle().fill(plateColor(plate.color)).frame(width: 10).overlay(Circle().stroke(.white.opacity(0.3)))
                }
                Text((plate.color.isEmpty ? "未提供底色" : plate.color) + (plate.doubleRow ? "  ·  双层" : "  ·  单层"))
                    .fontWeight(.medium)
                Spacer()
                Text("字符均分 \(plate.mean, specifier: "%.2f")   ·   \(job.duration) ms")
                    .font(.callout.monospacedDigit()).foregroundStyle(Palette.muted)
                if job.plates.count > 1 {
                    Button { job.target = (selected + job.plates.count - 1) % job.plates.count } label: {
                        Image(systemName: "chevron.left")
                    }.help("上一块车牌")
                    Text("\(selected + 1)/\(job.plates.count)")
                    Button { job.target = (selected + 1) % job.plates.count } label: {
                        Image(systemName: "chevron.right")
                    }.help("下一块车牌")
                }
            }.buttonStyle(.plain)
            HStack(spacing: 14) {
                if let image, let crop = PlateImages.crop(image, around: plate) {
                    Image(decorative: crop, scale: 1).resizable().scaledToFit()
                        .frame(width: 133, height: 52).background(.black.opacity(0.24), in: .rect(cornerRadius: 6))
                        .clipShape(.rect(cornerRadius: 6))
                }
                Text(job.numbers[selected].isEmpty ? "未读出" : job.numbers[selected]).font(.system(size: 28, weight: .bold, design: .monospaced))
                    .lineLimit(1).minimumScaleFactor(0.65).textSelection(.enabled)
                Spacer(minLength: 2)
                Button { draft = job.numbers[selected]; editing = true } label: {
                    Image(systemName: "pencil").font(.title3)
                }.buttonStyle(.plain).help("修正号码")
                Button {
                    NSPasteboard.general.clearContents()
                    copied = NSPasteboard.general.setString(job.numbers[selected], forType: .string)
                } label: { Label(copied ? "已复制" : "复制", systemImage: copied ? "checkmark" : "doc.on.doc") }
                    .buttonStyle(ActionStyle(primary: true)).disabled(job.numbers[selected].isEmpty)
            }
            Text("原始结果 · " + (plate.problem ?? "识别正常")).font(.callout.bold())
                .foregroundStyle(plate.problem == nil ? Palette.tint : Color.orange)
            if job.numbers[selected] != plate.number {
                HStack {
                    Text("已修正 · 原读数 \(plate.number)")
                    Button("恢复") { job.numbers[selected] = plate.number; copied = false }.buttonStyle(.link)
                }.foregroundStyle(Palette.muted)
            } else if plate.ctcFallback || plate.correctedZero {
                Label([plate.fallbackNote,
                       plate.correctedZero ? "第二位 0 按字母 O 显示" : nil, "请核对"].compactMap { $0 }.joined(separator: "，"),
                      systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
            }
        }.padding(18).background(Palette.panel, in: .rect(cornerRadius: 14))
    }

    private func plateColor(_ value: String) -> Color {
        switch value {
        case "蓝牌": return .blue
        case "绿牌": return .green
        case "黄牌": return .yellow
        case "白牌": return .white
        default: return .black
        }
    }

}

private struct AnnotatedImage: View {
    let image: CGImage
    let plates: [PLReading]
    @Binding var selected: Int

    var body: some View {
        Image(decorative: image, scale: 1).resizable().scaledToFit()
            .overlay {
                GeometryReader { geo in
                    ForEach(plates.indices, id: \.self) { i in
                        let polygon = Path { path in
                            for (j, corner) in plates[i].corners.enumerated() {
                                let p = corner.pointValue
                                let xy = CGPoint(x: p.x * geo.size.width, y: p.y * geo.size.height)
                                if j == 0 { path.move(to: xy) } else { path.addLine(to: xy) }
                            }
                            path.closeSubpath()
                        }
                        polygon.stroke(.black.opacity(0.42), lineWidth: 4)
                        polygon.stroke(i == selected ? Palette.tint : .white, lineWidth: i == selected ? 2.5 : 1.5)
                            .contentShape(polygon).onTapGesture { selected = i }
                    }
                }
            }
    }
}

private struct FinderView: NSViewRepresentable {
    let session: AVCaptureSession
    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        let layer = AVCaptureVideoPreviewLayer(session: session)
        layer.videoGravity = .resizeAspect
        if let link = layer.connection, link.isVideoMirroringSupported {
            link.automaticallyAdjustsVideoMirroring = false
            link.isVideoMirrored = false
        }
        view.layer = layer
        view.wantsLayer = true
        return view
    }
    func updateNSView(_ nsView: NSView, context: Context) {}
}

struct CapturePanel: View {
    let recognizer: Recognizer
    let onCapture: (Scan) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var camera = Camera()
    @State private var auto = true
    @State private var liveProblem: LiveProblem?
    @State private var ready = false
    @State private var closed = false
    @State private var error: String?

    var body: some View {
        VStack(spacing: 16) {
            HStack {
                Text("摄像头识别").font(.title3.bold())
                Spacer()
                Toggle("连续多帧一致后自动确认", isOn: $auto).onChange(of: auto) { _, value in liveProblem = nil; camera.mode(value) }
            }
            ZStack {
                Color.black
                if ready {
                    FinderView(session: camera.session)
                    RoundedRectangle(cornerRadius: 12).stroke(Palette.tint, style: StrokeStyle(lineWidth: 2, dash: [8,6]))
                        .aspectRatio(3.2, contentMode: .fit).padding(.horizontal, 80)
                }
                if auto, let liveProblem { liveProblem }
                if let error { Text(error).padding() }
                else if !ready { ProgressView() }
            }.frame(width: 720, height: 405).clipShape(.rect(cornerRadius: 14))
            HStack {
                Button("取消") { closed = true; dismiss() }.keyboardShortcut(.cancelAction)
                Spacer()
                Button("拍照识别") { camera.shoot() }.disabled(!ready).keyboardShortcut(.defaultAction)
            }
        }.padding(22)
        .task {
            let allowed = await AVCaptureDevice.requestAccess(for: .video)
            guard !Task.isCancelled && !closed else { return }
            guard allowed else { error = Camera.Failure.camera.localizedDescription; return }
            ready = true
            camera.start(auto: auto, recognizer: recognizer, onPreview: { preview in
                if !closed && auto { liveProblem = preview }
            }) { result in
                guard !closed else { return }
                switch result {
                case .success(let scan): onCapture(scan); closed = true; dismiss()
                case .failure(let problem): ready = false; error = problem.localizedDescription
                }
            }
        }.onDisappear { closed = true; camera.shutdown() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
            camera.shutdown()
        }
    }
}
