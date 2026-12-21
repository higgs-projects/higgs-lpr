package dev.higgs.lpr;

import android.graphics.*;
import android.os.SystemClock;
import android.util.Size;
import android.view.MotionEvent;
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
        void frame(Bitmap image, boolean manual, long timestamp);
        void failed();
    }
    private final ComponentActivity owner;
    private final PreviewView view;
    private final Executor worker;
    private final Listener listener;
    private ProcessCameraProvider provider;
    private androidx.camera.core.Camera camera;
    private ImageAnalysis analyzer;
    private volatile boolean closed,manual,auto=true;
    private long last;
    CameraFeed(ComponentActivity owner, PreviewView view, Executor worker, Listener listener) {
        this.owner=owner;this.view=view;this.worker=worker;this.listener=listener;
    }
    void start(boolean continuous) {
        auto=continuous;
        ListenableFuture<ProcessCameraProvider> future=ProcessCameraProvider.getInstance(owner);
        future.addListener(()->{
            if(closed) return;
            try {
                provider=future.get();
                Preview preview=new Preview.Builder().build();
                preview.setSurfaceProvider(view.getSurfaceProvider());
                ResolutionSelector resolution=new ResolutionSelector.Builder()
                    .setResolutionStrategy(new ResolutionStrategy(new Size(1280,960),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)).build();
                analyzer=new ImageAnalysis.Builder()
                    .setResolutionSelector(resolution)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build();
                UseCaseGroup.Builder group=new UseCaseGroup.Builder().addUseCase(preview).addUseCase(analyzer);
                ViewPort port=view.getViewPort();
                if(port!=null) group.setViewPort(port);
                camera=provider.bindToLifecycle(owner,CameraSelector.DEFAULT_BACK_CAMERA,group.build());
                analyzer.setAnalyzer(worker,this::analyze);
                view.setOnTouchListener((v,event)->{
                    if(event.getAction()==MotionEvent.ACTION_UP && !closed) {
                        MeteringPoint point=view.getMeteringPointFactory().createPoint(event.getX(),event.getY());
                        camera.getCameraControl().startFocusAndMetering(new FocusMeteringAction.Builder(point)
                                .setAutoCancelDuration(3,TimeUnit.SECONDS).build());
                        v.performClick();
                    }
                    return true;
                });
                listener.ready(camera.getCameraInfo().hasFlashUnit());
            } catch (Exception|LinkageError e) { listener.failed(); }
        },owner.getMainExecutor());
    }
    private void analyze(ImageProxy proxy) {
        long now=SystemClock.elapsedRealtime();
        boolean snapshot=manual;
        Bitmap frame;
        try {
            if(closed||(!snapshot&&(!auto||now-last<300)))return;
            last=now; manual=false;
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
        if(!closed) listener.frame(frame,snapshot,now);
        else frame.recycle();
    }
    void snap(){manual=true;}
    void continuous(boolean enabled){auto=enabled;}
    void light(boolean enabled){if(camera!=null)camera.getCameraControl().enableTorch(enabled);}
    void close(){
        closed=true;
        view.setOnTouchListener(null);
        if(analyzer!=null)analyzer.clearAnalyzer();
        if(provider!=null)provider.unbindAll();
    }
}
