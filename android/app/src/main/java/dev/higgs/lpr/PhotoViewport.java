package dev.higgs.lpr;

/** One image-to-screen transform for the bitmap and every plate corner. */
final class PhotoViewport {
    private int width, height, photoWidth, photoHeight;
    private float fit, zoom = 1, left, top;

    float scale() { return fit * zoom; }
    float x(float pixel) { return left + pixel * scale(); }
    float y(float pixel) { return top + pixel * scale(); }

    void setPhoto(int w, int h) {
        photoWidth = w;
        photoHeight = h;
        fit = 0;
        zoom = 1;
        resize(width, height);
    }

    void resize(int w, int h) {
        float cx = fit > 0 ? (width / 2f - left) / scale() : photoWidth / 2f;
        float cy = fit > 0 ? (height / 2f - top) / scale() : photoHeight / 2f;
        width = w;
        height = h;
        if (photoWidth == 0 || photoHeight == 0) return;
        fit = Math.min(w / (float) photoWidth, h / (float) photoHeight);
        place(width / 2f - cx * scale(), height / 2f - cy * scale());
    }

    void pan(float dx, float dy) {
        place(left + dx, top + dy);
    }

    void pinch(float factor, float fromX, float fromY, float toX, float toY) {
        float next = Math.max(1, Math.min(8, zoom * factor));
        float ratio = next / zoom;
        zoom = next;
        place(toX - (fromX - left) * ratio, toY - (fromY - top) * ratio);
    }

    void toggle(float focusX, float focusY) {
        if (zoom > 1) reset();
        else pinch(3, focusX, focusY, width / 2f, height / 2f);
    }

    void finishPinch(float initialZoom) {
        // Android ends the gesture when the finger span becomes too small to track.
        if (zoom < initialZoom && zoom < 1.1f) reset();
    }

    float zoom() { return zoom; }

    private void reset() {
        zoom = 1;
        place(0, 0);
    }

    void reveal(float pixelX, float pixelY) {
        if (zoom > 1) place(width / 2f - pixelX * scale(), height / 2f - pixelY * scale());
    }

    private void place(float x, float y) {
        left = clamp(x, width - photoWidth * scale());
        top = clamp(y, height - photoHeight * scale());
    }

    private static float clamp(float offset, float gap) {
        return gap >= 0 ? gap / 2f : Math.max(gap, Math.min(0, offset));
    }
}
