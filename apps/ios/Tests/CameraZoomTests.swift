import Foundation

@main
enum CameraZoomTests {
    static func search(_ zoom: inout CameraZoom, from start: Int64) -> CGFloat {
        for i in 0..<4 {
            let current = zoom.ratio
            assert(zoom.next(now: start + Int64(i) * 500, tracking: false) == current)
        }
        return zoom.next(now: start + 2400, tracking: false)
    }

    static func main() {
        testSearchTriggers()
        var zoom = CameraZoom(minimum: 0.5, maximum: 20)
        assert(zoom.automatic && zoom.ratio == 1)
        assert(zoom.clamp(0) == 0.5 && zoom.clamp(20) == 8)
        assert(search(&zoom, from: 0) == 2)
        zoom.set(2, search: true, now: 2400)
        assert(search(&zoom, from: 2700) == 3)
        zoom.set(3, search: true, now: 5100)
        assert(search(&zoom, from: 5400) == 1)
        zoom.set(1, search: true, now: 7800)
        assert(search(&zoom, from: 8100) == 1)
        assert(zoom.next(now: 13800, tracking: false) == 2)

        zoom = CameraZoom(maximum: 2.5)
        zoom.set(2, search: true, now: 0)
        assert(search(&zoom, from: 0) == 1)
        assert(zoom.next(now: 3100, tracking: true) == 2)
        assert(zoom.next(now: 3400, tracking: false) == 2)
        assert(zoom.next(now: 3500, tracking: false, heat: .serious) == 2)
        zoom.set(5, search: false, now: 3600)
        assert(!zoom.automatic && search(&zoom, from: 10000) == 2.5)
        assert(!CameraZoom().canSearch)
        zoom = CameraZoom(maximum: 10, opticalStops: [5, 12])
        assert(search(&zoom, from: 0) == 5)
        zoom.set(5, search: true, now: 2400)
        assert(search(&zoom, from: 2700) == 1)
        zoom.updateLens("主摄", native: 2, actual: 10)
        assert(zoom.lensStatus == "主摄 · 数码裁切")
        zoom.updateLens("长焦", native: 10, actual: 10)
        assert(zoom.lensStatus == "长焦 · 光学")
        zoom.updateLens(nil, native: nil, actual: 10)
        assert(zoom.lensStatus == "镜头未知")
        zoom = CameraZoom(maximum: 8, opticalStops: [5, 2.5])
        assert(zoom.presets == [1, 2, 2.5, 5])
        assert(search(&zoom, from: 0) == 2.5)
        zoom.set(2.5, search: true, now: 2400)
        assert(search(&zoom, from: 2700) == 5)
        zoom.beginRamp(to: 5, search: true, now: 5200)
        zoom.progress(3.2)
        assert(zoom.moving && search(&zoom, from: 6000) == 3.2)
        zoom.set(zoom.ratio, search: true, now: 8500)
        assert(!zoom.moving && zoom.next(now: 9000, tracking: true) == 3.2)
        assert(search(&zoom, from: 9300) == 5)
        zoom.beginRamp(to: 1, search: true, now: 11900)
        zoom.set(2.2, search: true, now: 12000)
        assert(search(&zoom, from: 12300) == 1)
        zoom.beginRamp(to: 4, search: false, now: 14900)
        zoom.set(1.7, search: false, now: 15000)
        zoom.progress(4)
        assert(!zoom.moving && !zoom.automatic && zoom.ratio == 1.7)
        assert(!zoom.verified())
        zoom.set(4, search: true, now: 16000)
        assert(zoom.verified())
        zoom.beginRamp(to: 1, search: true, now: 16000)
        assert(zoom.afterRead && zoom.rate == 1.25)
        zoom.progress(2)
        zoom.set(zoom.ratio, search: true, now: 16800)
        assert(zoom.next(now: 17100, tracking: true) == 2)
        assert(search(&zoom, from: 17400) == 1)
        assert(zoom.verified())
        zoom.beginRamp(to: 1, search: true, now: 20000)
        zoom.set(2.7, search: false, now: 20100)
        assert(!zoom.verified() && !zoom.afterRead && search(&zoom, from: 21000) == 2.7)
        zoom.set(1, search: true, now: 24000)
        assert(!zoom.verified() && !zoom.afterRead)
        zoom.beginRamp(to: 3, search: true, now: 30000)
        assert(zoom.rate == 0.65)
        print("Camera zoom tests passed")
    }

    static func testSearchTriggers() {
        var zoom = CameraZoom(maximum: 5)
        for ms in stride(from: 0, to: 6000, by: 300) {
            assert(zoom.next(now: Int64(ms), tracking: false, onlyVerified: true) == 1)
        }
        assert(zoom.next(now: 6000, tracking: false, onlyVerified: true) == 2)
        zoom.pause()
        var firstAttempt: Int?
        for ms in stride(from: 0, through: 12000, by: 300) {
            let tracking = ms % 2100 < 600
            if zoom.next(now: Int64(ms), tracking: tracking) > 1 {
                assert(!tracking)
                firstAttempt = ms
                break
            }
        }
        assert(firstAttempt == 8100)
        zoom.pause()
        for ms in stride(from: 0, to: 2400, by: 500) {
            assert(zoom.next(now: Int64(ms), tracking: false, heat: .fair) == 1)
        }
        assert(zoom.next(now: 2500, tracking: false, heat: .fair) == 2)
        assert(CameraZoom.probeInterval(.fair) > CameraZoom.probeInterval(.nominal))
        for ms in stride(from: 3000, through: 15000, by: 900) {
            assert(zoom.next(now: Int64(ms), tracking: false, heat: .serious) == 1)
        }
        assert(zoom.next(now: 16000, tracking: false, heat: .critical) == 1)
        assert(zoom.next(now: 17000, tracking: true) == 1)
        assert(search(&zoom, from: 18000) == 2)
        zoom.beginRamp(to: 2, search: true, now: 20500)
        assert(zoom.waitingForRamp(now: 20533, actual: 1))
        assert(!zoom.waitingForRamp(now: 20600, actual: 2))
        assert(!zoom.waitingForRamp(now: 21000, actual: 1))
    }
}
