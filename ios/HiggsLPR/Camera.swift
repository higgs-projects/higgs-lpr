import AVFoundation
import CoreImage
import ImageIO
import SwiftUI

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

struct Scan {
    let image: CGImage
    let plates: [PLReading]
    let duration: Int
}

final class Camera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "dev.higgs.lpr.inference", qos: .userInitiated)
    private let scanner = PLScanner()
    private let context = CIContext(options: [.cacheIntermediates: false])
    private var callback: ((Result<Scan, Error>) -> Void)?
    private var automatic = true
    private var manual = false
    private var last: Int64 = 0
    private var configured = false

    enum Failure: LocalizedError {
        case camera, image
        var errorDescription: String? {
            switch self {
            case .camera: return "相机不可用，请检查权限或从相册选择照片。"
            case .image: return "图片无法解码，请换一张照片。"
            }
        }
    }

    private func configure() throws {
        if configured { return }
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else { throw Failure.camera }
        if session.canSetSessionPreset(.hd1920x1080) { session.sessionPreset = .hd1920x1080 }
        session.addInput(input)
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else {
            session.removeInput(input)
            throw Failure.camera
        }
        session.addOutput(output)
        // iPhone portrait only, back lens. Normalize the delivered buffer before inference.
        guard let link = output.connection(with: .video), link.isVideoRotationAngleSupported(90) else {
            session.removeOutput(output)
            session.removeInput(input)
            throw Failure.camera
        }
        link.videoRotationAngle = 90
        configured = true
    }

    func start(auto: Bool, result: @escaping (Result<Scan, Error>) -> Void) {
        queue.async {
            self.clear()
            self.callback = result
            self.automatic = auto
            do {
                try self.configure()
                self.session.startRunning()
                if !self.session.isRunning { throw Failure.camera }
            } catch { self.finish(.failure(error)) }
        }
    }

    private func clear() {
        callback = nil
        if session.isRunning { session.stopRunning() }
        scanner.reset()
        manual = false
        last = 0
    }

    func stop() { queue.async { self.clear() } }
    func shoot() { queue.async { self.manual = true } }
    func mode(_ auto: Bool) {
        queue.async {
            self.automatic = auto
            self.scanner.reset()
        }
    }

    private func finish(_ result: Result<Scan, Error>) {
        let completed = callback
        clear()
        DispatchQueue.main.async { completed?(result) }
    }

    func photo(_ data: Data, result: @escaping (Result<Scan, Error>) -> Void) {
        queue.async {
            self.clear()
            self.callback = result
            let options: [CFString: Any] = [kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 1920]
            guard let source = CGImageSourceCreateWithData(data as CFData, nil),
                  let cg = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
                self.finish(.failure(Failure.image))
                return
            }
            self.analyze(cg, auto: false, ms: 0)
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard callback != nil, manual || automatic else { return }
        let ms = Int64(ProcessInfo.processInfo.systemUptime * 1000)
        guard manual || ms - last >= 300, let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        last = ms
        let ci = CIImage(cvPixelBuffer: buffer)
        guard let cg = context.createCGImage(ci, from: ci.extent) else {
            finish(.failure(Failure.image))
            return
        }
        analyze(cg, auto: !manual, ms: ms)
    }

    private func analyze(_ cg: CGImage, auto: Bool, ms: Int64) {
        do {
            let begin = ProcessInfo.processInfo.systemUptime
            let plates = try scanner.scan(cg, automatic: auto, milliseconds: ms)
            let elapsed = Int((ProcessInfo.processInfo.systemUptime - begin) * 1000)
            if auto && plates.isEmpty { return }
            finish(.success(Scan(image: cg, plates: plates, duration: elapsed)))
        } catch { finish(.failure(error)) }
    }
}
