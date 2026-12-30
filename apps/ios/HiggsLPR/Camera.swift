import AVFoundation
import CoreImage
import ImageIO
import SwiftUI

#if os(iOS)
final class Preview: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var video: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
}

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    func makeUIView(context: Context) -> Preview {
        let view = Preview()
        view.video.videoGravity = .resizeAspect
        view.video.session = session
        return view
    }
    func updateUIView(_ view: Preview, context: Context) {}
}
#endif

struct Recognizer: Decodable, Identifiable {
    let recognizer, name, file, alphabet: String
    let weights_sha256: String?
    let blank: Int
    let color_order: [String]
    var id: String { recognizer }
}

struct RecognizerCatalog: Decodable {
    let `default`: String
    let recognizers: [Recognizer]

    static let bundled: RecognizerCatalog? = {
        guard let url = Bundle.main.url(forResource: "recognizers", withExtension: "json", subdirectory: "models"),
              let data = try? Data(contentsOf: url),
              let catalog = try? JSONDecoder().decode(RecognizerCatalog.self, from: data),
              catalog.recognizers.allSatisfy({
                  $0.blank == 0 && $0.color_order == ($0.id == "clearlpr_ref" ? [] : ["黑","蓝","绿","白","黄"])
              })
        else { return nil }
        return catalog
    }()

    // The original number-only model used the ID now assigned to the five-colour model.
    static func migratedID(_ id: String?) -> String? {
        switch id {
        case "clearlpr": return "clearlpr_ref"
        case "spatial_attention": return "clearlpr"
        default: return id
        }
    }

    var initial: Recognizer? {
        let defaults = UserDefaults.standard
        let legacy = defaults.string(forKey: "recognizer")
        let saved = defaults.string(forKey: "recognizer.v2") ?? Self.migratedID(legacy)
        return recognizers.first { $0.id == saved } ?? recognizers.first { $0.id == self.default }
    }
}

struct Scan {
    let image: CGImage
    let plates: [PLReading]
    let duration: Int
}

enum PlateImages {
    // Keep a small independent crop. A subimage alone can retain the entire camera buffer.
    static func crop(_ image: CGImage, around plate: PLReading) -> CGImage? {
#if os(macOS)
        let points = plate.corners.map(\.pointValue)
#else
        let points = plate.corners.map(\.cgPointValue)
#endif
        guard points.count == 4, points.allSatisfy({ $0.x.isFinite && $0.y.isFinite }) else { return nil }
        let bounds = CGRect(x: 0, y: 0, width: image.width, height: image.height)
        let box = points.reduce(CGRect.null) { rect, point in
            rect.union(CGRect(x: point.x * bounds.width, y: point.y * bounds.height, width: 1, height: 1))
        }
        let rect = box.insetBy(dx: -0.07 * box.width, dy: -0.15 * box.height).integral.intersection(bounds)
        guard !rect.isEmpty, let region = image.cropping(to: rect) else { return nil }
        return scaled(region, width: 384, height: 160)
    }

    static func scaled(_ image: CGImage, width: Int, height: Int) -> CGImage? {
        let scale = min(1, Double(width) / Double(image.width), Double(height) / Double(image.height))
        let w = max(1, Int((Double(image.width) * scale).rounded()))
        let h = max(1, Int((Double(image.height) * scale).rounded()))
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return ctx.makeImage()
    }
}

struct LiveProblem: View {
    let image: CGImage
    let message: String
    let number: String

    var body: some View {
        HStack(spacing: 8) {
            Image(decorative: image, scale: 1).resizable().scaledToFit().frame(width: 96, height: 40)
            VStack(alignment: .leading) {
                Text(message).foregroundStyle(.orange)
                if !number.isEmpty { Text(number).monospaced().foregroundStyle(.white) }
            }.font(.caption.bold())
        }.padding(8).background(.black.opacity(0.76), in: RoundedRectangle(cornerRadius: 10))
         .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading).padding(10)
         .allowsHitTesting(false)
    }
}

final class Camera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "dev.higgs.lpr.inference", qos: .userInitiated)
    private var scanner = PLScanner()
    private var loadedRecognizer: String?
    private let context = CIContext(options: [.cacheIntermediates: false])
    private var callback: ((Result<Scan, Error>) -> Void)?
    private var onVerified: ((Scan) -> Void)?
    private var onPreview: ((LiveProblem?) -> Void)?
    private var nextPreview: Int64 = 0
    private var automatic = true
    private var manual = false
    private var nextFrame: Int64 = 0
    private var configured = false
#if os(iOS)
    private var device: AVCaptureDevice?
    private var zoom = CameraZoom()
    private var multiplier: CGFloat = 1
    private var nativeFactors: [String: CGFloat] = [:]
    private var nextLensCheck: Int64 = 0
    private var settleUntil: Int64 = 0
    private var onZoom: ((CameraZoom) -> Void)?

    func observeZoom(_ handler: @escaping (CameraZoom) -> Void) {
        queue.async {
            guard self.session.isRunning else { return }
            self.onZoom = handler
            self.publishZoom()
        }
    }

    private func publishZoom() {
        guard let onZoom else { return }
        let value = zoom
        DispatchQueue.main.async { onZoom(value) }
    }

    private func configureZoom() {
        guard let device else { return }
        multiplier = 1
        if #available(iOS 18, *) {
            multiplier = device.displayVideoZoomFactorMultiplier
        } else if let wide = device.constituentDevices.firstIndex(where: { $0.deviceType == .builtInWideAngleCamera }),
                  wide > 0, wide <= device.virtualDeviceSwitchOverVideoZoomFactors.count {
            // On a virtual camera the raw 1× lens can be the ultra-wide.
            multiplier = 1 / CGFloat(truncating: device.virtualDeviceSwitchOverVideoZoomFactors[wide - 1])
        }
        // AVFoundation lists virtual constituents in the same order as the switch-over factors.
        let lenses = device.isVirtualDevice ? device.constituentDevices : [device]
        let factors = [CGFloat(1)] + device.virtualDeviceSwitchOverVideoZoomFactors.map { CGFloat(truncating: $0) }
        nativeFactors.removeAll()
        var stops: [CGFloat] = []
        for (lens, factor) in zip(lenses, factors) {
            nativeFactors[lens.uniqueID] = factor
            if lens.deviceType == .builtInTelephotoCamera { stops.append(factor * multiplier) }
        }
        zoom = CameraZoom(minimum: device.minAvailableVideoZoomFactor * multiplier,
                          maximum: device.maxAvailableVideoZoomFactor * multiplier,
                          initial: device.videoZoomFactor * multiplier, opticalStops: stops)
        applyZoom(1, search: true)
        zoom.pause()
        nextLensCheck = 0
    }

    private func refreshLens(_ ms: Int64) {
        guard ms >= nextLensCheck, let device else { return }
        nextLensCheck = ms + (zoom.moving ? 100 : 250)
        let active = device.isVirtualDevice ? device.activePrimaryConstituent : device
        let name: String?
        switch active?.deviceType {
        case .builtInWideAngleCamera: name = "主摄"
        case .builtInUltraWideCamera: name = "超广角"
        case .builtInTelephotoCamera: name = "长焦"
        default: name = nil
        }
        let previous = zoom.lensStatus
        zoom.updateLens(name, native: active.flatMap { nativeFactors[$0.uniqueID] }, actual: device.videoZoomFactor)
        if previous != zoom.lensStatus { publishZoom() }
    }

    func setZoom(_ value: CGFloat, search: Bool = false, smooth: Bool = true) {
        queue.async {
            guard self.session.isRunning, !self.manual else { return }
            self.applyZoom(value, search: search, smooth: smooth)
        }
    }

    private func stopRamp() {
        guard zoom.moving, let device else { return }
        applyZoom(device.videoZoomFactor * multiplier, search: zoom.automatic)
    }

    private func applyZoom(_ value: CGFloat, search: Bool, smooth: Bool = false) {
        guard let device, value.isFinite else { return }
        let target = zoom.clamp(value)
        let now = Int64(ProcessInfo.processInfo.systemUptime * 1000)
        if zoom.moving || abs(device.videoZoomFactor * multiplier - target) > 0.001 {
            do {
                try device.lockForConfiguration()
                defer { device.unlockForConfiguration() }
                let raw = min(device.maxAvailableVideoZoomFactor,
                              max(device.minAvailableVideoZoomFactor, target / multiplier))
                if smooth && abs(raw - device.videoZoomFactor) > 0.001 {
                    zoom.beginRamp(to: target, search: search, now: now)
                    device.ramp(toVideoZoomFactor: raw, withRate: zoom.rate)
                    settleUntil = 0
                    nextFrame = now + CameraZoom.probeInterval(ProcessInfo.processInfo.thermalState)
                    nextLensCheck = 0
                    scanner.resetCandidate()
                    publishZoom()
                    return
                }
                // A direct assignment also stops an in-flight ramp on the current view.
                device.videoZoomFactor = raw
            } catch {
                zoom.set(device.videoZoomFactor * multiplier, search: false, now: now)
                publishZoom()
                return
            }
            scanner.resetCandidate()
            settleUntil = now + 300
        }
        zoom.set(device.videoZoomFactor * multiplier, search: search, now: now)
        nextLensCheck = 0
        publishZoom()
    }

    private func updateRamp(_ ms: Int64, heat: ProcessInfo.ThermalState) {
        guard zoom.moving, let device else { return }
        let actual = device.videoZoomFactor * multiplier
        if zoom.automatic && !zoom.afterRead && CameraZoom.pausesSearch(heat) {
            stopRamp()
        } else if !device.isRampingVideoZoom {
            if !zoom.waitingForRamp(now: ms, actual: actual) { stopRamp() }
        } else if ms >= nextLensCheck {
            zoom.progress(actual)
            publishZoom()
        }
    }
#endif

    enum Failure: LocalizedError {
        case camera, image
        var errorDescription: String? {
            switch self {
            case .camera: return "相机不可用，请检查设备和相机权限。"
            case .image: return "图片无法解码，请换一张照片。"
            }
        }
    }

    private func configure() throws {
        if configured { return }
        session.beginConfiguration()
        defer { session.commitConfiguration() }
#if os(macOS)
        let camera = AVCaptureDevice.default(for: .video)
#else
        let types: [AVCaptureDevice.DeviceType] = [.builtInTripleCamera, .builtInDualCamera,
                                                  .builtInDualWideCamera, .builtInWideAngleCamera]
        let camera = types.lazy.compactMap { AVCaptureDevice.default($0, for: .video, position: .back) }.first
#endif
        guard let device = camera,
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else { throw Failure.camera }
        session.addInput(input)
        if session.canSetSessionPreset(.hd1920x1080) { session.sessionPreset = .hd1920x1080 }
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
#if os(iOS)
        // The preview may be smaller than the source needed for distant plates.
        output.automaticallyConfiguresOutputBufferDimensions = false
        output.deliversPreviewSizedOutputBuffers = false
#endif
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else {
            session.removeInput(input)
            throw Failure.camera
        }
        session.addOutput(output)
#if os(macOS)
        if let link = output.connection(with: .video), link.isVideoMirroringSupported {
            link.automaticallyAdjustsVideoMirroring = false
            link.isVideoMirrored = false
        }
#else
        // iPhone portrait only, back lens. Normalize the delivered buffer before inference.
        guard let link = output.connection(with: .video), link.isVideoRotationAngleSupported(90) else {
            session.removeOutput(output)
            session.removeInput(input)
            throw Failure.camera
        }
        link.videoRotationAngle = 90
        self.device = device
#endif
        configured = true
    }

    private func prepare(_ recognizer: Recognizer) throws {
        if loadedRecognizer != recognizer.id {
            try scanner.selectRecognitionModel(recognizer.file, alphabet: recognizer.alphabet)
            loadedRecognizer = recognizer.id
        }
        scanner.configureRules(RuleSettings.values())
    }

    func select(_ recognizer: Recognizer, image: CGImage?, completion: @escaping (Result<Scan?, Error>) -> Void) {
        queue.async {
            self.clear()
            let result = Result {
                try self.prepare(recognizer)
                return try image.map { try self.read($0, auto: false, ms: 0) }
            }
            DispatchQueue.main.async { completion(result) }
        }
    }

    func start(auto: Bool, recognizer: Recognizer, onPreview: ((LiveProblem?) -> Void)? = nil,
               onVerified: ((Scan) -> Void)? = nil,
               result: @escaping (Result<Scan, Error>) -> Void) {
        queue.async {
            self.clear()
            self.callback = result
            self.onVerified = onVerified
            self.onPreview = onPreview
            self.automatic = auto
            do {
                try self.prepare(recognizer)
                try self.configure()
#if os(iOS)
                self.configureZoom()
#endif
                self.session.startRunning()
                if !self.session.isRunning { throw Failure.camera }
            } catch { self.finish(.failure(error)) }
        }
    }

    private func clear() {
#if os(iOS)
        onZoom = nil
        stopRamp()
        settleUntil = 0
#endif
        callback = nil
        onVerified = nil
        onPreview = nil
        nextPreview = 0
        if session.isRunning { session.stopRunning() }
        scanner.reset()
        manual = false
        nextFrame = 0
    }

    func stop() { queue.async { self.clear() } }
#if os(macOS)
    // SwiftUI may retain the view until process teardown. Release ORT sessions on their
    // serial queue before the runtime starts destroying its process-wide state.
    func shutdown() {
        queue.sync {
            clear()
            scanner = PLScanner()
            loadedRecognizer = nil
        }
    }
#endif
    func shoot() {
        queue.async {
#if os(iOS)
            self.stopRamp()
#endif
            self.manual = true
        }
    }
    func mode(_ auto: Bool) {
        queue.async {
#if os(iOS)
            if !auto { self.stopRamp() }
            self.zoom.pause()
#endif
            self.automatic = auto
            self.scanner.configureRules(RuleSettings.values())
        }
    }

    private func finish(_ result: Result<Scan, Error>) {
        let completed = callback
        clear()
        DispatchQueue.main.async { completed?(result) }
    }

    static func decode(_ source: CGImageSource?) throws -> CGImage {
        let options: [CFString: Any] = [kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 1920]
        guard let source, let cg = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
        else { throw Failure.image }
        return cg
    }

    func photo(_ data: Data, recognizer: Recognizer, result: @escaping (Result<Scan, Error>) -> Void) {
        queue.async {
            self.clear()
            self.callback = result
            guard let cg = try? Self.decode(CGImageSourceCreateWithData(data as CFData, nil)) else {
                self.finish(.failure(Failure.image))
                return
            }
            do { try self.prepare(recognizer) }
            catch { self.finish(.failure(error)); return }
            self.analyze(cg, auto: false, ms: 0)
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard callback != nil else { return }
        let ms = Int64(ProcessInfo.processInfo.systemUptime * 1000)
        let heat = ProcessInfo.processInfo.thermalState
#if os(iOS)
        updateRamp(ms, heat: heat)
        guard ms >= settleUntil else { return }
        refreshLens(ms)
        if zoom.moving && (!zoom.automatic || CameraZoom.pausesSearch(heat) ||
                           device?.isRampingVideoZoom != true) { return }
#endif
        guard manual || automatic else { return }
        guard manual || ms >= nextFrame, let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        nextFrame = ms + 300
        switch heat {
        case .fair: nextFrame = ms + 500
        case .serious, .critical: nextFrame = ms + 900
        default: break
        }
        let ci = CIImage(cvPixelBuffer: buffer)
        guard let cg = context.createCGImage(ci, from: ci.extent) else {
            finish(.failure(Failure.image))
            return
        }
#if os(iOS)
        if zoom.moving {
            do {
                if try scanner.hasNewPlate(cg).boolValue { stopRamp() }
                nextFrame = max(ms + CameraZoom.probeInterval(heat), Int64(ProcessInfo.processInfo.systemUptime * 1000) + 60)
            } catch { finish(.failure(error)) }
            return
        }
#endif
        analyze(cg, auto: !manual, ms: ms)
        if callback != nil {
            let done = Int64(ProcessInfo.processInfo.systemUptime * 1000)
            nextFrame = max(nextFrame, done + min(180, (done - ms) / 3))
#if os(iOS)
            if automatic && !manual && zoom.automatic {
                let previous = zoom.searchStatus
                let next = zoom.next(now: ms, tracking: scanner.hasCandidate,
                                     onlyVerified: scanner.onlyVerified, heat: heat)
                if next != zoom.ratio { applyZoom(next, search: true, smooth: true) }
                else if previous != zoom.searchStatus { publishZoom() }
            }
#endif
        }
    }

    private func read(_ cg: CGImage, auto: Bool, ms: Int64) throws -> Scan {
        let begin = ProcessInfo.processInfo.systemUptime
        let plates = try scanner.scan(cg, automatic: auto, milliseconds: ms)
        let elapsed = Int((ProcessInfo.processInfo.systemUptime - begin) * 1000)
        return Scan(image: cg, plates: plates, duration: elapsed)
    }

    private func analyze(_ cg: CGImage, auto: Bool, ms: Int64) {
        do {
            let result = try read(cg, auto: auto, ms: ms)
            if auto {
                // Rejected readings never reach confirmation, history or automatic capture.
                if let plate = result.plates.first, let problem = plate.problem {
                    if let onPreview, ms >= nextPreview, let crop = PlateImages.crop(cg, around: plate) {
                        nextPreview = ms + 900
                        let preview = LiveProblem(image: crop, message: problem, number: plate.number)
                        DispatchQueue.main.async { onPreview(preview) }
                    }
                    return
                }
                if let onPreview, nextPreview > 0, ms >= nextPreview || !result.plates.isEmpty {
                    nextPreview = 0
                    DispatchQueue.main.async { onPreview(nil) }
                }
                guard !result.plates.isEmpty else { return }
                if let onVerified {
                    // Only the first plate passed both the temporal and full-size checks.
                    // The desktop camera keeps its single-capture completion path.
                    DispatchQueue.main.async { onVerified(result) }
#if os(iOS)
                    if automatic && zoom.verified() { applyZoom(1, search: true, smooth: true) }
#endif
                    return
                }
            }
            finish(.success(result))
        } catch { finish(.failure(error)) }
    }
}
