package dev.higgs.lpr.engine;

import java.util.List;

/** Call once for each processed image, on one thread. No wall-clock time dependency. */
public final class Stability {
    private String previous = "";
    private int hits;
    private long last;
    private float x, y;
    public void clear() { previous = ""; hits = 0; last = 0; }
    public int hits() { return hits; }
    public int update(List<Plate> plates, int width, int height, long millis) {
        int best = -1;
        double distance = 1;
        for (int i=0; i<plates.size(); i++) {
            Plate p = plates.get(i);
            float dx = p.centerX()/width - .5f, dy = p.centerY()/height - .5f;
            double d = Math.hypot(dx, dy);
            if (Math.abs(dx) < .39f && Math.abs(dy) < .18f && d < distance && p.stableCandidate()) {
                best = i;
                distance = d;
            }
        }
        if (best < 0) { clear(); return -1; }
        Plate p = plates.get(best);
        float nx=p.centerX()/width, ny=p.centerY()/height;
        boolean same = previous.equals(p.number) && millis-last <= 1300 && millis>last &&
                Math.hypot(nx-x,ny-y) <= .13;
        hits = same ? hits + 1 : 1;
        x=nx; y=ny; previous=p.number; last=millis;
        return hits >= 3 ? best : -1;
    }
}
