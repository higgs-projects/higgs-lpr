import CryptoKit
import Foundation
import zlib

struct CapturePlate: Codable {
    let predicted, number, color: String
    let doubleRow, fallback: Bool
    let corners: [[Double]]
    let problem: String?

    var valid: Bool {
        [predicted, number, color, problem ?? ""].allSatisfy { $0.utf8.count <= 256 } &&
        (corners.isEmpty || (corners.count == 4 && corners.allSatisfy {
            $0.count == 2 && $0.allSatisfy { (0...1).contains($0) }
        }))
    }
}

/// One upright JPEG per frame. Corners are fractions of the full frame, TL/TR/BR/BL.
struct FieldSample: Codable, Identifiable {
    let id: String
    let platform, source, model: String
    let weights: String?
    let capturedAt: Int64
    let history, fallback: Bool
    let predicted, number, color: String
    let doubleRow: Bool
    let corners: [[Double]]
    let width, height: Int
    let sha256: String
    var problem: String? = nil
    var additionalPlates: [CapturePlate]? = nil

    func withPlate(_ p: CapturePlate) -> FieldSample {
        FieldSample(id: id, platform: platform, source: source, model: model, weights: weights,
                    capturedAt: capturedAt, history: history, fallback: p.fallback, predicted: p.predicted,
                    number: p.number, color: p.color, doubleRow: p.doubleRow, corners: p.corners,
                    width: width, height: height, sha256: sha256, problem: p.problem)
    }

    var filename: String { "images/\(id).jpg" }

    static func digest(_ bytes: Data) -> String {
        SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    }
}

struct CapturePackage: Codable {
    let schema: String
    let samples: [FieldSample]
    static let version = "higgs.capture/v1"
    static let manifest = "samples.json"
}

struct SampleError: LocalizedError {
    let errorDescription: String?
    init(_ text: String) { errorDescription = text }
}

private extension Data {
    mutating func word(_ value: UInt16) {
        append(UInt8(truncatingIfNeeded: value))
        append(UInt8(truncatingIfNeeded: value >> 8))
    }
    mutating func dword(_ value: UInt32) {
        word(UInt16(truncatingIfNeeded: value))
        word(UInt16(truncatingIfNeeded: value >> 16))
    }
    var checksum: UInt32 {
        withUnsafeBytes { UInt32(crc32(0, $0.bindMemory(to: Bytef.self).baseAddress, uInt(count))) }
    }
}

/// ZIP32 STORE only. Both mobile exporters stream JPEGs without recompression or a second in-memory copy of the archive.
enum CaptureZIP {
    static func write(_ samples: [FieldSample], to url: URL, image: (FieldSample) throws -> Data) throws {
        let limit = SampleError("单包过大，请分批导出")
        guard !samples.isEmpty, samples.count <= 10000 else { throw limit }
        let manifest = try JSONEncoder().encode(CapturePackage(schema: CapturePackage.version, samples: samples))
        guard manifest.count <= 16 << 20 else { throw limit }
        try Data().write(to: url, options: .withoutOverwriting)
        let file = try FileHandle(forWritingTo: url)
        defer { try? file.close() }
        var directory = Data()
        var offset: UInt32 = 0
        func append(_ name: String, _ bytes: Data) throws {
            let path = Data(name.utf8)
            guard bytes.count <= 16 << 20, UInt64(offset) + UInt64(bytes.count) < 4_000_000_000 else { throw limit }
            let size = UInt32(bytes.count)
            var fields = Data()
            fields.word(20); fields.word(0x800); fields.word(0); fields.word(0); fields.word(33)
            fields.dword(bytes.checksum); fields.dword(size); fields.dword(size)
            fields.word(UInt16(path.count)); fields.word(0)
            var header = Data()
            header.dword(0x04034b50); header.append(fields); header.append(path)
            directory.dword(0x02014b50); directory.word(20); directory.append(fields)
            directory.word(0); directory.word(0); directory.word(0); directory.dword(0); directory.dword(offset)
            directory.append(path)
            try file.write(contentsOf: header)
            try file.write(contentsOf: bytes)
            offset += UInt32(header.count) + size
        }
        try append(CapturePackage.manifest, manifest)
        for sample in samples {
            let data = try image(sample)
            guard FieldSample.digest(data) == sample.sha256 else { throw SampleError("采集照片已损坏") }
            try append(sample.filename, data)
        }
        let size = UInt32(directory.count), count = UInt16(samples.count + 1)
        directory.dword(0x06054b50); directory.word(0); directory.word(0)
        directory.word(count); directory.word(count); directory.dword(size); directory.dword(offset); directory.word(0)
        try file.write(contentsOf: directory)
        try file.synchronize()
    }

#if os(macOS)
    /// Read only the expected sequence of local entries. Never extract supplied paths or follow archive links.
    static func read(_ url: URL, receive: (FieldSample, Data) throws -> Void) throws {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        let invalid = SampleError("采集包不完整或格式不符，请选择设备直接导出的 ZIP")
        let length = try file.seekToEnd()
        guard length >= 22, length < UInt32.max else { throw invalid }
        func bytes(_ size: Int) throws -> Data {
            guard let data = try file.read(upToCount: size), data.count == size else { throw invalid }
            return data
        }
        func value(_ data: Data, _ start: Int, _ n: Int = 2) -> Int {
            data[start..<start+n].reversed().reduce(0) { $0 * 256 + Int($1) }
        }
        try file.seek(toOffset: length - 22)
        let end = try bytes(22)
        let directory = value(end, 16, 4)
        guard value(end, 0, 4) == 0x06054b50, directory + value(end, 12, 4) + 22 == length else { throw invalid }
        try file.seek(toOffset: 0)
        func entry(_ name: String) throws -> Data {
            let h = try bytes(30)
            let size = value(h, 18, 4)
            guard value(h, 0, 4) == 0x04034b50, value(h, 6) & ~0x800 == 0, value(h, 8) == 0,
                  size > 0, size <= 16 << 20, size == value(h, 22, 4),
                  value(h, 26) == name.utf8.count, try bytes(name.utf8.count) == Data(name.utf8) else { throw invalid }
            if value(h, 28) > 0 { _ = try bytes(value(h, 28)) }
            let data = try bytes(size)
            guard data.checksum == value(h, 14, 4) else { throw invalid }
            return data
        }
        let pack = try JSONDecoder().decode(CapturePackage.self, from: entry(CapturePackage.manifest))
        guard pack.schema == CapturePackage.version, (1...10000).contains(pack.samples.count),
              pack.samples.count + 1 == value(end, 10) else { throw invalid }
        var ids = Set<UUID>()
        for item in pack.samples {
            guard (item.additionalPlates ?? []).count <= 64, (item.additionalPlates ?? []).allSatisfy(\.valid),
                  let id = UUID(uuidString: item.id), ids.insert(id).inserted,
                  [item.model, item.source, item.predicted, item.number, item.color, item.weights ?? "", item.problem ?? ""]
                    .allSatisfy({ $0.utf8.count <= 256 }),
                  ["android", "ios", "raspberrypi"].contains(item.platform), (10...8192).contains(item.width),
                  (10...8192).contains(item.height), item.width * item.height <= 24000000,
                  item.corners.isEmpty || (item.corners.count == 4 && item.corners.allSatisfy({
                      $0.count == 2 && $0.allSatisfy { (0...1).contains($0) }
                  })) else { throw invalid }
            let data = try entry(item.filename)
            guard FieldSample.digest(data) == item.sha256 else { throw invalid }
            try receive(item, data)
        }
        guard try file.offset() == directory else { throw invalid }
    }
#endif
}
