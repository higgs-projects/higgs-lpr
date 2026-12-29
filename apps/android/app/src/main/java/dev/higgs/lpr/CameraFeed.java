package dev.higgs.lpr;

import android.graphics.*;
import dev.higgs.lpr.CameraZoom.Heat;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.TotalCaptureResult;
import android.os.Build;
import android.os.PowerManager;
import android.os.SystemClock;
import android.util.Size;
import android.view.MotionEvent;
import android.view.ScaleGestureDetector;
import android.view.ViewConfiguration;
import androidx.camera.camera2.interop.Camera2Interop;
import androidx.camera.camera2.interop.ExperimentalCamera2Interop;
import androidx.camera.core.*;
import androidx.camera.core.resolutionselector.*;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.activity.ComponentActivity;
import com.google.common.util.concurrent.ListenableFuture;
import java.util.concurrent.Executor;
import java.util.concurrent.TimeUnit;

final class CameraFeed {
    interface Listener {
        void ready(boolean flash);
        void zoomChanged(CameraZoom zoom);
        void searchStatusChanged();
        boolean hasCandidate();
        boolean onlyVerified();
        boolean probe(Bitmap image);
        void frame(Bitmap image, boolean manual, long timestamp, boolean hot);
        void failed();
    }
    private final ComponentActivity owner;
    private final PreviewView view;
    private final Executor worker;
    private final Listener listener;
    private final PowerManager power;
    private ProcessCameraProvider provider;
    private androidx.camera.core.Camera camera;
    private ImageAnalysis analyzer;
    private volatile boolean closed,manual,auto=true;
    private long nextFrame;
    // Zoom requests run on the UI thread. The analyzer skips settling frames.
    private CameraZoom zoom;
    private CameraLenses lenses;
    private volatile long settleUntil;
    private int zoomRequest;
    private volatile CameraZoom.Ramp ramp;
    private long nextDisplay;
    private final Runnable tick=this::advanceZoom;
    CameraFeed(ComponentActivity owner, PreviewView view, Executor worker, Listener listener) {
        this.owner=owner;this.view=view;this.worker=worker;this.listener=listener;
        power=owner.getSystemService(PowerManager.class);
    }
    @androidx.annotation.OptIn(markerClass=ExperimentalCamera2Interop.class)
    void start(boolean continuous) {
        auto=continuous;
        ListenableFuture<ProcessCameraProvider> future=ProcessCameraProvider.getInstance(owner);
        future.addListener(()->{
            if(closed) return;
            try {
                provider=future.get();
                ResolutionSelector resolution=new ResolutionSelector.Builder()
                    .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                    .setResolutionStrategy(new ResolutionStrategy(new Size(1920,1080),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)).build();
                Preview.Builder builder=new Preview.Builder().setResolutionSelector(resolution);
                new Camera2Interop.Extender<>(builder).setSessionCaptureCallback(new CameraCaptureSession.CaptureCallback(){
                    private long nextCheck;
                    @Override public void onCaptureCompleted(CameraCaptureSession session,CaptureRequest request,
                                                             TotalCaptureResult result){
                        long now=SystemClock.elapsedRealtime();
                        if(closed||now<nextCheck||now<settleUntil)return;
                        nextCheck=now+250;
                        owner.runOnUiThread(()->{
                            if(closed||zoom==null||lenses==null||now<settleUntil)return;
                            try {
                                if(lenses.update(result,zoom))listener.zoomChanged(zoom);
                            } catch(RuntimeException unavailable){
                                lenses=null;
                                zoom.lensStatus="镜头未知";
                                listener.zoomChanged(zoom);
                            }
                        });
                    }
                });
                Preview preview=builder.build();
                preview.setSurfaceProvider(view.getSurfaceProvider());
                analyzer=new ImageAnalysis.Builder()
                    .setResolutionSelector(resolution)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build();
                UseCaseGroup.Builder group=new UseCaseGroup.Builder().addUseCase(preview).addUseCase(analyzer);
                ViewPort port=view.getViewPort();
                if(port!=null) group.setViewPort(port);
                camera=provider.bindToLifecycle(owner,CameraSelector.DEFAULT_BACK_CAMERA,group.build());
                ZoomState range=camera.getCameraInfo().getZoomState().getValue();
                if(range!=null){
                    zoom=new CameraZoom(range.getMinZoomRatio(),range.getMaxZoomRatio(),range.getZoomRatio());
                    try { lenses=new CameraLenses(camera.getCameraInfo(),zoom); }
                    catch(RuntimeException unavailable){ lenses=null; }
                    listener.zoomChanged(zoom);
                    if(zoom.ratio()!=zoom.clamp(1))setZoom(1,true);
                }
                analyzer.setAnalyzer(worker,this::analyze);
                installGestures();
                listener.ready(camera.getCameraInfo().hasFlashUnit());
            } catch (Exception|LinkageError e) { listener.failed(); }
        },owner.getMainExecutor());
    }

    private void installGestures(){
        ScaleGestureDetector pinch=new ScaleGestureDetector(owner,new ScaleGestureDetector.SimpleOnScaleGestureListener(){
            @Override public boolean onScale(ScaleGestureDetector d){
                if(zoom!=null)setZoom(zoom.ratio()*d.getScaleFactor(),false);
                return true;
            }
        });
        pinch.setQuickScaleEnabled(false);
        int slop=ViewConfiguration.get(owner).getScaledTouchSlop();
        view.setOnTouchListener(new android.view.View.OnTouchListener(){
            private float x,y;
            private boolean tap;
            @Override public boolean onTouch(android.view.View v,MotionEvent event){
                if(closed)return false;
                pinch.onTouchEvent(event);
                int action=event.getActionMasked();
                if(action==MotionEvent.ACTION_DOWN){
                    x=event.getX();y=event.getY();tap=true;
                }
                if(event.getPointerCount()>1||Math.hypot(event.getX()-x,event.getY()-y)>slop)tap=false;
                if(action==MotionEvent.ACTION_UP&&tap){
                    if(zoom!=null){stopRamp();zoom.pause();}
                    MeteringPoint point=view.getMeteringPointFactory().createPoint(event.getX(),event.getY());
                    camera.getCameraControl().startFocusAndMetering(new FocusMeteringAction.Builder(point)
                            .setAutoCancelDuration(3,TimeUnit.SECONDS).build());
                    v.performClick();
                }
                return true;
            }
        });
    }

    void smoothZoom(float ratio,boolean search){
        if(closed||zoom==null||manual||!Float.isFinite(ratio))return;
        float target=zoom.clamp(ratio);
        if(Math.abs(target-zoom.ratio())<.001f){
            setZoom(target,search);
            return;
        }
        view.removeCallbacks(tick);
        long now=SystemClock.elapsedRealtime();
        zoom.beginRamp(target,search);
        ramp=zoom.rampTo(target,now);
        nextDisplay=now+100;
        listener.zoomChanged(zoom);
        view.postDelayed(tick,33);
    }

    private void advanceZoom(){
        CameraZoom.Ramp current=ramp;
        if(closed||current==null)return;
        long now=SystemClock.elapsedRealtime();
        float value=current.at(now);
        if(value==current.to()){
            setZoom(value,current.search());
            return;
        }
        float old=zoom.ratio();
        zoom.progress(value);
        requestZoom(old);
        if(now>=nextDisplay){
            listener.zoomChanged(zoom);
            nextDisplay=now+100;
        }
        view.postDelayed(tick,33);
    }

    private void stopRamp(){
        if(ramp!=null)setZoom(zoom.ratio(),ramp.search());
    }

    void setZoom(float ratio,boolean search){
        if(closed||zoom==null||manual||!Float.isFinite(ratio))return;
        long now=SystemClock.elapsedRealtime();
        float old=zoom.ratio();
        boolean wasMoving=ramp!=null;
        view.removeCallbacks(tick);
        zoom.set(ratio,search,now);
        if(lenses==null)zoom.lensStatus="镜头未知";
        if(wasMoving||old!=zoom.ratio())settleUntil=now+300;
        ramp=null;
        listener.zoomChanged(zoom);
        if(old!=zoom.ratio())requestZoom(old);
    }

    private void requestZoom(float old){
        int request=++zoomRequest;
        ListenableFuture<Void> change=camera.getCameraControl().setZoomRatio(zoom.ratio());
        change.addListener(()->{
            if(closed||request!=zoomRequest)return;
            try {change.get();}
            catch(Exception e){
                view.removeCallbacks(tick);
                settleUntil=SystemClock.elapsedRealtime()+300;
                ramp=null;
                ZoomState state=camera.getCameraInfo().getZoomState().getValue();
                zoom.set(state==null?old:state.getZoomRatio(),false,SystemClock.elapsedRealtime());
                zoom.lensStatus="镜头未知";
                listener.zoomChanged(zoom);
            }
        },owner.getMainExecutor());
    }

    // The verified frame may finish after a gesture, shutter press or camera rebind.
    void verified(long time){
        if(closed||!auto||manual||ramp!=null||time<settleUntil||zoom==null)return;
        if(zoom.verified())smoothZoom(1,true);
    }

    private void search(long time,boolean tracking,boolean onlyVerified,Heat heat){
        if(closed||zoom==null||ramp!=null||!zoom.automatic()||!auto||manual||time<settleUntil)return;
        String previous=zoom.searchStatus;
        float next=zoom.next(time,tracking,onlyVerified,heat);
        if(next!=zoom.ratio())smoothZoom(next,true);
        else if(!previous.equals(zoom.searchStatus))listener.searchStatusChanged();
    }

    private Heat thermalLevel(){
        if(Build.VERSION.SDK_INT<29||power==null)return Heat.NORMAL;
        int level=power.getCurrentThermalStatus();
        if(level>=PowerManager.THERMAL_STATUS_SEVERE)return Heat.HOT;
        return level>=PowerManager.THERMAL_STATUS_LIGHT?Heat.REDUCED:Heat.NORMAL;
    }

    private void analyze(ImageProxy proxy) {
        long now=SystemClock.elapsedRealtime();
        boolean snapshot=manual;
        CameraZoom.Ramp sweep=ramp;
        Heat heat;
        Bitmap frame;
        try {
            if(closed||now<settleUntil||(!snapshot&&(!auto||now<nextFrame)))return;
            if(sweep!=null&&(!sweep.search()||now-sweep.start()<Heat.NORMAL.probeMs))return;
            if(snapshot)manual=false;
            heat=snapshot?Heat.NORMAL:thermalLevel();
            if(sweep!=null){
                if(heat==Heat.HOT){
                    // Complete a verified return without inference. Stop other automatic motion.
                    if(!sweep.afterRead())owner.runOnUiThread(()->{
                        if(ramp==sweep){
                            stopRamp();
                            zoom.next(now,false,false,Heat.HOT);
                            listener.searchStatusChanged();
                        }
                    });
                    nextFrame=now+heat.scanMs;
                    return;
                }
                if(now-sweep.start()<heat.probeMs){
                    nextFrame=sweep.start()+heat.probeMs;
                    return;
                }
            }
            Bitmap source=proxy.toBitmap();
            Rect r=proxy.getCropRect();
            Matrix rotate=new Matrix();
            rotate.setRotate(proxy.getImageInfo().getRotationDegrees());
            frame=Bitmap.createBitmap(source,r.left,r.top,r.width(),r.height(),rotate,true);
            if(source!=frame)source.recycle();
        } catch(Exception|OutOfMemoryError e) {
            owner.runOnUiThread(()->{if(!closed)listener.failed();});
            return;
        } finally { proxy.close(); }
        if(closed){frame.recycle();return;}
        if(!snapshot&&(ramp!=sweep||now<settleUntil)){frame.recycle();return;}
        if(sweep!=null){
            boolean found=listener.probe(frame);
            frame.recycle();
            if(found)owner.runOnUiThread(()->{if(ramp==sweep)stopRamp();});
            nextFrame=Math.max(now+heat.probeMs,SystemClock.elapsedRealtime()+60);
            return;
        }
        listener.frame(frame,snapshot,now,heat==Heat.HOT);
        if(!snapshot&&auto){
            boolean tracking=listener.hasCandidate(),onlyVerified=listener.onlyVerified();
            owner.runOnUiThread(()->search(now,tracking,onlyVerified,heat));
        }
        // Leave time between expensive inferences even when they exceed the sampling interval.
        long done=SystemClock.elapsedRealtime();
        nextFrame=Math.max(now+heat.scanMs,done+Math.min(180,(done-now)/3));
    }
    void snap(){stopRamp();manual=true;}
    void continuous(boolean enabled){if(!enabled)stopRamp();auto=enabled;if(zoom!=null){zoom.pause();listener.searchStatusChanged();}}
    void light(boolean enabled){if(camera!=null)camera.getCameraControl().enableTorch(enabled);}
    void close(){
        closed=true;
        view.removeCallbacks(tick);
        ramp=null;
        view.setOnTouchListener(null);
        if(analyzer!=null)analyzer.clearAnalyzer();
        if(provider!=null)provider.unbindAll();
    }
}
