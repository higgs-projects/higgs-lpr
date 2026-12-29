package dev.higgs.lpr;

import static org.junit.Assert.assertEquals;
import org.junit.Test;

public class PhotoViewportTest {
    private final PhotoViewport view = new PhotoViewport();
    private static final float EPS = 0.001f;

    @Test public void fitAndPinchKeepTheSamePixelBetweenMovingFingers() {
        view.setPhoto(1600, 1200);
        view.resize(400, 400);
        assertEquals(50, view.y(0), EPS);
        assertEquals(0.25f, view.scale(), EPS);
        view.pinch(2, view.x(600), view.y(600), 175, 180);
        assertEquals(175, view.x(600), EPS);
        assertEquals(180, view.y(600), EPS);
        view.pinch(1.5f, 175, 180, 168, 190);
        assertEquals(168, view.x(600), EPS);
        assertEquals(190, view.y(600), EPS);
    }

    @Test public void clampPanAndZoomAndCenterTheShortEdge() {
        view.resize(400, 600);
        view.setPhoto(1600, 400);
        view.pinch(2, 200, 300, 200, 300);
        view.pan(900, 900);
        assertEquals(0, view.x(0), EPS);
        assertEquals(200, view.y(0), EPS);
        view.pan(-900, -900);
        assertEquals(400, view.x(1600), EPS);
        assertEquals(200, view.y(0), EPS);
        view.pinch(20, 200, 300, 200, 300);
        assertEquals(2, view.scale(), EPS);
        view.pinch(.001f, 200, 300, 200, 300);
        assertEquals(.25f, view.scale(), EPS);
        assertEquals(250, view.y(0), EPS);
    }

    @Test public void shrinkingNearFitRestoresTheWholePhoto() {
        view.resize(400, 400);
        view.setPhoto(400, 400);
        view.pinch(1.07f, 170, 170, 170, 170);
        view.finishPinch(1);
        assertEquals(1.07f, view.zoom(), EPS);
        view.pinch(2, 170, 170, 170, 170);
        float initial = view.zoom();
        view.pinch(.5f, 170, 170, 170, 170);
        view.finishPinch(initial);
        assertEquals(1, view.zoom(), EPS);
        assertEquals(0, view.x(0), EPS);
        assertEquals(0, view.y(0), EPS);
    }

    @Test public void toggleRevealResizeAndNewPhoto() {
        view.resize(400, 400);
        view.setPhoto(800, 800);
        view.toggle(150, 250);
        assertEquals(1.5f, view.scale(), EPS);
        assertEquals(200, view.x(300), EPS);
        assertEquals(200, view.y(500), EPS);
        view.reveal(550, 350);
        view.resize(400, 320);
        assertEquals(200, view.x(550), EPS);
        assertEquals(160, view.y(350), EPS);
        view.toggle(0, 0);
        assertEquals(.4f, view.scale(), EPS);
        assertEquals(40, view.x(0), EPS);
        view.toggle(40, 40);
        view.setPhoto(400, 1280);
        assertEquals(.25f, view.scale(), EPS);
        assertEquals(150, view.x(0), EPS);
        assertEquals(0, view.y(0), EPS);
    }
}
