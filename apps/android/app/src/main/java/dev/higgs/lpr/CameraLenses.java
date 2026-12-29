package dev.higgs.lpr;

import android.graphics.Rect;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CaptureResult;
import android.os.Build;
import android.util.SizeF;
import androidx.camera.camera2.interop.Camera2CameraInfo;
import androidx.camera.camera2.interop.ExperimentalCamera2Interop;
import androidx.camera.core.CameraInfo;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;

/** Reads physical camera metadata without changing CameraX capture requests. Main thread only. */
@androidx.annotation.OptIn(markerClass=ExperimentalCamera2Interop.class)
final class CameraLenses {
    private record Lens(float scale, Rect active, Rect uncorrected) {}
    private final Map<String,Lens> lenses=new HashMap<>();
    private boolean logical;
    private final Rect logicalArray;
    private float base;

    CameraLenses(CameraInfo camera,CameraZoom zoom){
        Camera2CameraInfo info=Camera2CameraInfo.from(camera);
        logicalArray=info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
        int[] capabilities=info.getCameraCharacteristic(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
        if(capabilities==null)return;
        for(int cap:capabilities)
            if(cap==CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA)logical=true;
        if(logical){
            for(CameraInfo physical:camera.getPhysicalCameraInfos()){
                Camera2CameraInfo lens=Camera2CameraInfo.from(physical);
                Lens spec=read(lens);
                if(spec!=null)lenses.put(lens.getCameraId(),spec);
            }
            // Some devices expose camera characteristics without an active ID. Use the
            // logical field of view only for planning, never to claim which lens is active.
            Lens reference=read(info);
            if(reference!=null)plan(zoom,reference.scale);
        }else{
            Lens spec=read(info);
            if(spec!=null)lenses.put("",spec);
        }
    }

    private void plan(CameraZoom zoom,float reference){
        ArrayList<Float> stops=new ArrayList<>();
        for(Lens candidate:lenses.values())stops.add(candidate.scale/reference);
        zoom.opticalStops(stops);
    }

    private static Lens read(Camera2CameraInfo info){
        float[] focal=info.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
        SizeF size=info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
        // Focal length alone is not comparable across different sensor sizes.
        if(focal==null||focal.length!=1||focal[0]<=0||size==null||size.getWidth()<=0)return null;
        return new Lens(focal[0]/size.getWidth(),
                info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE),
                info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE));
    }

    // Ignore a change of aspect ratio that crops just one dimension.
    private static float crop(Rect full,Rect used){
        if(full==null||used==null||used.isEmpty()||full.isEmpty())return 0;
        return Math.min((float)full.width()/used.width(),(float)full.height()/used.height());
    }

    boolean update(CaptureResult result,CameraZoom zoom){
        String status="镜头未知";
        String id=logical ? (Build.VERSION.SDK_INT>=29 ?
                result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID):null) : "";
        Lens lens=lenses.get(id);
        boolean calibrated=false;
        if(lens!=null){
            Float ratio=Build.VERSION.SDK_INT>=30 ? result.get(CaptureResult.CONTROL_ZOOM_RATIO) : null;
            float scaler=crop(logicalArray,result.get(CaptureResult.SCALER_CROP_REGION));
            float actual=ratio==null ? scaler : ratio*Math.max(1,scaler);
            float physicalCrop=0;
            if(Build.VERSION.SDK_INT>=35){
                Integer mode=result.get(CaptureResult.DISTORTION_CORRECTION_MODE);
                boolean raw=mode!=null&&mode==CaptureResult.DISTORTION_CORRECTION_MODE_OFF;
                physicalCrop=crop(raw?lens.uncorrected:lens.active,
                        result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_SENSOR_CROP_REGION));
            }
            // Calibrate once against the physical lens used at 1×, never a requested telephoto frame.
            if(base==0 && (!logical || (zoom.ratio()==1 && Math.abs(actual-1)<.02f && physicalCrop<=1.02f))){
                base=lens.scale;
                plan(zoom,base);
                calibrated=true;
            }
            if(base>0 && actual>0 && Math.abs(actual/zoom.ratio()-1)<.04f)
                status=CameraZoom.describe(lens.scale/base,actual,physicalCrop);
        }
        boolean changed=!status.equals(zoom.lensStatus);
        zoom.lensStatus=status;
        return changed||calibrated;
    }
}
