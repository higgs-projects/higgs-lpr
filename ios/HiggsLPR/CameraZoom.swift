import Foundation

/// Display ratios are relative to the main camera. Only sampled frames advance the search.
struct CameraZoom {
    let limits: ClosedRange<CGFloat>
    private(set) var ratio: CGFloat
    private(set) var automatic: Bool
    private(set) var moving = false
    private var returning = false
    private(set) var afterRead = false
    private(set) var lensStatus = "镜头未知"
    private(set) var searchStatus = "等待扫描"
    let telephoto: [CGFloat]
    let presets: [CGFloat]
    private var misses = 0
    private var deadline: Int64 = 0
    private var wideDeadline: Int64 = 0
    private var rampStart: Int64 = 0
    private var rampOrigin: CGFloat = 1

    init(minimum: CGFloat = 1, maximum: CGFloat = 1, initial: CGFloat = 1,
         opticalStops: [CGFloat] = []) {
        let upper = max(minimum, min(8, maximum))
        limits = minimum...upper
        ratio = min(upper, max(minimum, initial))
        automatic = minimum <= 1 && upper >= 2
        let stops = opticalStops.filter { $0 > 1.1 && $0 >= minimum && $0 <= upper }.sorted()
        telephoto = Array(stops.prefix(2))
        var choices = telephoto
        for value: CGFloat in [1, 2, 3, 5] where value >= minimum && value <= upper && choices.count < 4 {
            if !choices.contains(where: { abs($0 - value) < 0.1 }) { choices.append(value) }
        }
        presets = choices.sorted()
    }

    var canSearch: Bool { limits.contains(1) && limits.contains(2) }
    var rate: Float { afterRead ? 1.25 : (automatic ? 0.65 : 2.5) }

    static func pausesSearch(_ heat: ProcessInfo.ThermalState) -> Bool {
        heat != .nominal && heat != .fair
    }

    static func probeInterval(_ heat: ProcessInfo.ThermalState) -> Int64 {
        heat == .nominal ? 360 : 600
    }

    mutating func verified() -> Bool {
        guard automatic, !moving, ratio > 1 else { return false }
        afterRead = true
        return true
    }

    func clamp(_ value: CGFloat) -> CGFloat {
        min(limits.upperBound, max(limits.lowerBound, value))
    }

    mutating func set(_ value: CGFloat, search: Bool, now: Int64) {
        moving = false
        if ratio != clamp(value) { lensStatus = "变焦中…" }
        ratio = clamp(value)
        automatic = search && canSearch
        if !automatic || ratio <= 1 { returning = false; afterRead = false }
        misses = 0
        deadline = now + (ratio == 1 ? 6000 : 1800)
        wideDeadline = deadline
        searchStatus = "画面稳定中"
    }

    mutating func beginRamp(to target: CGFloat, search: Bool, now: Int64) {
        automatic = search && canSearch
        returning = automatic && target == 1 && ratio > 1
        if !returning { afterRead = false }
        moving = true
        rampStart = now
        rampOrigin = ratio
        lensStatus = "变焦中…"
        pause()
        searchStatus = returning ? "缩回 1×" : "放大搜索中"
    }

    // The first sample after requesting a ramp can still describe the previous camera state.
    func waitingForRamp(now: Int64, actual: CGFloat) -> Bool {
        moving && now - rampStart < 450 && abs(actual - rampOrigin) < 0.001
    }

    mutating func progress(_ actual: CGFloat) {
        if moving { ratio = clamp(actual) }
    }

    // A requested telephoto ratio can still come from a cropped wide camera in low light.
    mutating func updateLens(_ lens: String?, native: CGFloat?, actual: CGFloat) {
        guard let lens, let native, native > 0, actual >= native * 0.99 else {
            lensStatus = "镜头未知"
            return
        }
        lensStatus = lens + (actual > native * 1.01 ? " · 数码裁切" : " · 光学")
    }

    mutating func pause() {
        misses = 0
        deadline = 0
        wideDeadline = 0
        searchStatus = "等待扫描"
    }

    mutating func next(now: Int64, tracking: Bool, onlyVerified: Bool = false,
                       heat: ProcessInfo.ThermalState = .nominal) -> CGFloat {
        guard automatic, !moving else { return ratio }
        if Self.pausesSearch(heat) {
            pause()
            searchStatus = "温度高，暂停变焦"
            return ratio
        }
        if tracking {
            // A live candidate always holds the lens. Intermittent detections shouldn't
            // keep pushing the next search back when confirmation has already failed.
            misses = 0
            deadline = 0
            searchStatus = "正在核对车牌"
            return ratio
        }
        if deadline == 0 {
            deadline = now + (ratio == 1 ? 2400 : 1800)
            if wideDeadline == 0 { wideDeadline = now + 6000 }
            if ratio == 1 { deadline = min(deadline, wideDeadline) }
        }
        misses += 1
        // A parked car must not restart the idle timer on every frame.
        let known = ratio == 1 && onlyVerified
        let remaining = (known ? wideDeadline : deadline) - now
        if remaining > 0 {
            let reason = known ? "已扫车辆" : heat == .fair ? "降频扫描" : "扫描中"
            searchStatus = "\(reason) · \((remaining + 999) / 1000) 秒后变焦"
            return ratio
        }
        if misses < 5 {
            searchStatus = "扫描采样 \(misses)/5"
            return ratio
        }
        if returning { return 1 }
        if !telephoto.isEmpty { return telephoto.first { $0 > ratio + 0.01 } ?? 1 }
        if ratio < 1.99 { return 2 }
        if ratio < 2.99 && limits.contains(3) { return 3 }
        return 1
    }
}
