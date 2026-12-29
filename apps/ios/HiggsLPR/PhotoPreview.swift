import SwiftUI
import UIKit

struct PhotoPreview: UIViewRepresentable {
    let scan: Scan
    let selected: Int

    var onPage: ((CGFloat, Bool) -> Void)? = nil

    func makeUIView(context: Context) -> PhotoScrollView {
        let view = PhotoScrollView()
        if onPage != nil { view.enablePaging() }
        return view
    }

    func updateUIView(_ view: PhotoScrollView, context: Context) {
        view.onPage = onPage
        view.show(scan, selected: selected)
    }
}

/// The image and its normalized plate outlines share the same zoomable view.
final class PhotoScrollView: UIScrollView, UIScrollViewDelegate {
    private let photo = UIImageView()
    private var outlines: [CAShapeLayer] = []
    private var plates: [PLReading] = []
    private var selected = 0
    private var fittedSize: CGSize = .zero

    init() {
        super.init(frame: .zero)
        delegate = self
        maximumZoomScale = 8
        bouncesZoom = false
        bounces = false
        decelerationRate = .fast
        contentInsetAdjustmentBehavior = .never
        showsHorizontalScrollIndicator = false
        showsVerticalScrollIndicator = false
        accessibilityIdentifier = "reviewPhoto"
        addSubview(photo)
        let tap = UITapGestureRecognizer(target: self, action: #selector(toggleZoom(_:)))
        tap.numberOfTapsRequired = 2
        addGestureRecognizer(tap)
    }

    var onPage: ((CGFloat, Bool) -> Void)?
    private var pagePan: UIPanGestureRecognizer?

    func enablePaging() {
        let pan = UIPanGestureRecognizer(target: self, action: #selector(turnPage(_:)))
        pan.maximumNumberOfTouches = 1
        pagePan = pan
        addGestureRecognizer(pan)
        panGestureRecognizer.require(toFail: pan)
    }

    override func gestureRecognizerShouldBegin(_ gesture: UIGestureRecognizer) -> Bool {
        if gesture === pagePan, let pan = pagePan {
            let velocity = pan.velocity(in: self)
            return zoomScale == minimumZoomScale && !isZooming && abs(velocity.x) > 1.5 * abs(velocity.y)
        }
        return super.gestureRecognizerShouldBegin(gesture)
    }

    @objc private func turnPage(_ pan: UIPanGestureRecognizer) {
        let delta = pan.translation(in: window)
        let horizontal = abs(delta.x) > 1.5 * abs(delta.y) && zoomScale == minimumZoomScale
        switch pan.state {
        case .changed: onPage?(horizontal ? delta.x : 0, false)
        case .ended: onPage?(horizontal ? delta.x : 0, true)
        case .cancelled, .failed: onPage?(0, true)
        default: break
        }
    }

    required init?(coder: NSCoder) { nil }

    func show(_ scan: Scan, selected next: Int) {
        let changed = photo.image?.cgImage !== scan.image
        let newResults = !plates.elementsEqual(scan.plates, by: { $0 === $1 })
        guard changed || newResults || selected != next else { return }
        if changed {
            photo.image = UIImage(cgImage: scan.image)
            fittedSize = .zero
            setNeedsLayout()
        }
        if newResults {
            outlines.forEach { $0.removeFromSuperlayer() }
            plates = scan.plates
            outlines = plates.map { _ in
                let layer = CAShapeLayer()
                layer.fillColor = nil
                layer.lineJoin = .round
                photo.layer.addSublayer(layer)
                return layer
            }
        }
        selected = next
        drawOutlines()
        if !changed && !newResults && zoomScale > 1 && outlines.indices.contains(next),
           let box = outlines[next].path?.boundingBox {
            center(on: CGPoint(x: box.midX * zoomScale, y: box.midY * zoomScale))
        }
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        guard bounds.size != fittedSize, bounds.width > 0, bounds.height > 0,
              let image = photo.image else { return }
        // Keep the visible area when editing a number changes the available screen height.
        let reset = fittedSize == .zero
        let scale = reset ? 1 : zoomScale
        let x = reset ? 0.5 : (contentOffset.x + fittedSize.width / 2 - photo.frame.minX) / photo.frame.width
        let y = reset ? 0.5 : (contentOffset.y + fittedSize.height / 2 - photo.frame.minY) / photo.frame.height
        fittedSize = bounds.size
        zoomScale = 1
        let fit = min(bounds.width / image.size.width, bounds.height / image.size.height)
        photo.frame = CGRect(x: 0, y: 0, width: image.size.width * fit, height: image.size.height * fit)
        contentSize = photo.bounds.size
        zoomScale = scale
        alignPhoto()
        center(on: CGPoint(x: x * contentSize.width, y: y * contentSize.height))
        drawOutlines()
    }

    func viewForZooming(in scrollView: UIScrollView) -> UIView? { photo }

    func scrollViewDidZoom(_ scrollView: UIScrollView) {
        alignPhoto()
    }

    private func alignPhoto() {
        photo.center = CGPoint(x: max(bounds.width, contentSize.width) / 2,
                               y: max(bounds.height, contentSize.height) / 2)
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for (i, layer) in outlines.enumerated() {
            layer.lineWidth = (i == selected ? 3 : 1) / zoomScale
        }
        CATransaction.commit()
    }

    private func center(on point: CGPoint) {
        let x = max(0, min(contentSize.width - bounds.width, point.x - bounds.width / 2))
        let y = max(0, min(contentSize.height - bounds.height, point.y - bounds.height / 2))
        setContentOffset(CGPoint(x: x, y: y), animated: false)
    }

    private func drawOutlines() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for (i, layer) in outlines.enumerated() {
            let path = CGMutablePath()
            for (j, corner) in plates[i].corners.enumerated() {
                let p = corner.cgPointValue
                let point = CGPoint(x: p.x * photo.bounds.width, y: p.y * photo.bounds.height)
                if j == 0 { path.move(to: point) } else { path.addLine(to: point) }
            }
            path.closeSubpath()
            layer.path = path
            layer.strokeColor = (i == selected ? UIColor(red: 0.41, green: 0.95, blue: 0.76, alpha: 1)
                                               : UIColor.white.withAlphaComponent(0.65)).cgColor
            layer.lineWidth = (i == selected ? 3 : 1) / zoomScale
        }
        CATransaction.commit()
    }

    @objc private func toggleZoom(_ tap: UITapGestureRecognizer) {
        if zoomScale > minimumZoomScale {
            setZoomScale(minimumZoomScale, animated: true)
        } else {
            let focus = tap.location(in: photo)
            // Use image coordinates so the margins of a fitted photo don't shift the target.
            UIView.animate(withDuration: 0.24, delay: 0, options: [.beginFromCurrentState, .curveEaseOut]) {
                self.zoomScale = 3
                self.center(on: CGPoint(x: focus.x * self.zoomScale, y: focus.y * self.zoomScale))
            }
        }
    }
}
