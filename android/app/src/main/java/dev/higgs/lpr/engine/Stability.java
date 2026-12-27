package dev.higgs.lpr.engine;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Call once for each processed image, on one thread. No wall-clock time dependency. */
public final class Stability {
    private final Map<String,Long> confirmed = new HashMap<>();
    private String previous = "";
    private int hits,consecutive;
    private boolean onlyVerified;
    private long last,nextCenter,nextDetail,lastGlare=-900;
    private float x, y;
    public void clear() { confirmed.clear(); onlyVerified=false; resetCandidate(); nextCenter=nextDetail=0; lastGlare=-900; }
    public void resetCandidate() { previous = ""; hits = consecutive = 0; last = 0; }
    public void confirm(String number) { confirm(number,0); }
    void confirm(String number,long keepUntil) {
        confirmed.put(number,keepUntil);
        resetCandidate();
    }
    public int hits() { return hits; }
    int confirmedCount() { return confirmed.size(); }
    public boolean onlyVerified() { return onlyVerified; }
    boolean newReading(Plate p) { return !confirmed.containsKey(p.number) && p.plausible(); }
    private boolean tracking(long ms) {
        return hits>0 && ms>last && ms-last<=1300;
    }
    boolean tryGlare(long ms) {
        // A center-strip candidate must stay on the center path until confirmation.
        if(tracking(ms) ? lastGlare!=last : ms-lastGlare<900)return false;
        lastGlare=ms;
        return true;
    }
    // Probe less often while idle. Never throttle the next observation of a live candidate.
    boolean tryCenter(long ms) {
        if(ms<nextCenter && ms<nextDetail && !tracking(ms))return false;
        nextCenter=ms+600;
        return true;
    }
    boolean tryDetail(long ms) {
        if(ms<nextDetail && !tracking(ms))return false;
        nextDetail=ms+1800;
        return true;
    }
    boolean canTrack(Plate p,int width,int height) {
        return !confirmed.containsKey(p.number) && Math.abs(p.centerX()/width-.5f)<.39f &&
                Math.abs(p.centerY()/height-.5f)<.18f && p.stableCandidate() && (p.rules.policeLive || p.common());
    }
    public int update(List<Plate> plates, int width, int height, long millis) {
        return update(plates,width,height,millis,true);
    }
    int update(List<Plate> plates,int width,int height,long millis,boolean searchedAllScales) {
        if(hits>0 && millis<=last)return -1;
        // A skipped detail pass cannot tell us whether a distant plate has left.
        if(searchedAllScales)confirmed.entrySet().removeIf(entry -> millis>=entry.getValue()
                && plates.stream().noneMatch(p -> p.number.equals(entry.getKey())));
        int best = -1;
        double distance = 1;
        boolean active=tracking(millis);
        onlyVerified=!plates.isEmpty();
        for (int i=0; i<plates.size(); i++) {
            Plate p = plates.get(i);
            if(!confirmed.containsKey(p.number))onlyVerified=false;
            if (!canTrack(p,width,height)) continue;
            float dx = p.centerX()/width - .5f, dy = p.centerY()/height - .5f;
            if(active && previous.equals(p.number) && Math.hypot(p.centerX()/width-x,p.centerY()/height-y)<=.13) {
                best=i;
                break;
            }
            double d = Math.hypot(dx, dy);
            if (d < distance) {
                best = i;
                distance = d;
            }
        }
        if(best<0) {
            // At most one missing frame in four. A new gap discards hits before the old gap.
            if(active && consecutive>0) {
                hits=consecutive;
                consecutive=0;
            } else resetCandidate();
            return -1;
        }
        Plate p = plates.get(best);
        float nx=p.centerX()/width, ny=p.centerY()/height;
        boolean same = active && previous.equals(p.number) && Math.hypot(nx-x,ny-y)<=.13;
        consecutive=same ? consecutive+1 : 1;
        hits = same ? hits + 1 : 1;
        x=nx; y=ny; previous=p.number; last=millis;
        return hits >= p.rules.frames ? best : -1;
    }
}
