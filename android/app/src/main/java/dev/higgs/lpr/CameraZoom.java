package dev.higgs.lpr;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Display ratios are relative to the main camera. Only sampled frames advance the search. */
final class CameraZoom {
    final float min,max;
    private float ratio;
    private boolean automatic;
    private boolean moving,returning,afterRead;
    private int misses;
    private long deadline,wideDeadline;
    String searchStatus="等待扫描";

    enum Heat {
        NORMAL(300,360), REDUCED(500,600), HOT(900,0);
        final int scanMs,probeMs;
        Heat(int scanMs,int probeMs){this.scanMs=scanMs;this.probeMs=probeMs;}
    }
    private final List<Float> telephoto=new ArrayList<>();
    final List<Float> presets=new ArrayList<>();
    String lensStatus="镜头未知";

    CameraZoom(float min,float max,float initial) {
        this.min=min;
        this.max=Math.max(min,Math.min(8f,max));
        ratio=clamp(initial);
        automatic=canSearch();
        opticalStops(Collections.emptyList());
    }
    boolean canSearch(){return min<=1 && max>=2;}
    boolean automatic(){return automatic;}
    boolean moving(){return moving;}
    boolean verified(){
        if(!automatic||moving||ratio<=1)return false;
        afterRead=true;
        return true;
    }
    float ratio(){return ratio;}
    float clamp(float value){return Math.max(min,Math.min(max,value));}

    void set(float value,boolean search,long now){
        moving=false;
        if(ratio!=clamp(value))lensStatus="变焦中…";
        ratio=clamp(value);
        automatic=search&&canSearch();
        if(!automatic||ratio<=1){returning=false;afterRead=false;}
        misses=0;
        deadline=now+(ratio==1?6000:1800);
        wideDeadline=deadline;
        searchStatus="画面稳定中";
    }

    void beginRamp(float target,boolean search){
        automatic=search&&canSearch();
        returning=automatic&&target==1&&ratio>1;
        if(!returning)afterRead=false;
        moving=true;
        lensStatus="变焦中…";
        pause();
        searchStatus=returning?"缩回 1×":"放大搜索中";
    }

    // Match AVFoundation's exponential rate in doublings per second.
    Ramp rampTo(float target,long now){
        return new Ramp(ratio,target,now,automatic,afterRead);
    }

    record Ramp(float from,float to,long start,boolean search,boolean afterRead){
        float at(long now){
            double rate=afterRead?1.25:search?.65:2.5;
            double factor=Math.pow(2,rate*Math.max(0,now-start)/1000);
            return from<to ? Math.min(to,(float)(from*factor)) : Math.max(to,(float)(from/factor));
        }
    }

    void progress(float actual){if(moving)ratio=clamp(actual);}

    void opticalStops(List<Float> ratios){
        telephoto.clear();
        List<Float> sorted=new ArrayList<>(ratios);
        Collections.sort(sorted);
        for(float value:sorted){
            if(value>1.1f&&value>=min&&value<=max&&
                    (telephoto.isEmpty()||value-telephoto.get(0)>.1f))telephoto.add(value);
            if(telephoto.size()==2)break;
        }
        presets.clear();
        presets.addAll(telephoto);
        for(float value:new float[]{1,2,3,5}){
            if(presets.size()==4)break;
            if(clamp(value)==value&&presets.stream().noneMatch(r->Math.abs(r-value)<.1f))presets.add(value);
        }
        Collections.sort(presets);
    }

    // Physical sensor crop takes precedence over an estimate from the relative fields of view.
    static String describe(float nativeRatio,float actual,float crop){
        if(!(nativeRatio>0)||!Float.isFinite(nativeRatio))return "镜头未知";
        String lens=nativeRatio>1.1f?"长焦":nativeRatio<.9f?"超广角":"主摄";
        if(crop>1.02f)return lens+" · 数码裁切";
        float relative=actual/nativeRatio;
        if(relative<.94f||!Float.isFinite(relative))return lens+" · 未知";
        // A full sensor readout does not exclude subsequent digital cropping by the ISP.
        if(crop>=1&&relative<=1.06f)return lens+" · 光学";
        return lens+(relative>1.06f?" · 估计数码":" · 估计光学");
    }
    void pause(){
        misses=0;
        deadline=wideDeadline=0;
        searchStatus="等待扫描";
    }

    float next(long now,boolean tracking,boolean onlyVerified,Heat heat){
        if(!automatic||moving)return ratio;
        if(heat==Heat.HOT){
            pause();
            searchStatus="温度高，暂停变焦";
            return ratio;
        }
        if(tracking){
            // Preserve the wide deadline across intermittent, unconfirmed readings.
            misses=0;
            deadline=0;
            searchStatus="正在核对车牌";
            return ratio;
        }
        if(deadline==0){
            deadline=now+(ratio==1?2400:1800);
            if(wideDeadline==0)wideDeadline=now+6000;
            if(ratio==1)deadline=Math.min(deadline,wideDeadline);
        }
        misses++;
        boolean known=ratio==1&&onlyVerified;
        long remaining=(known?wideDeadline:deadline)-now;
        if(remaining>0){
            String reason=known?"已扫车辆":heat==Heat.REDUCED?"降频扫描":"扫描中";
            searchStatus=reason+" · "+((remaining+999)/1000)+" 秒后变焦";
            return ratio;
        }
        if(misses<5){
            searchStatus="扫描采样 "+misses+"/5";
            return ratio;
        }
        if(returning)return 1;
        if(!telephoto.isEmpty()){
            for(float stop:telephoto)if(stop>ratio+.01f)return stop;
            return 1;
        }
        if(ratio<1.99f)return 2;
        if(ratio<2.99f&&max>=3)return 3;
        return 1;
    }
}
