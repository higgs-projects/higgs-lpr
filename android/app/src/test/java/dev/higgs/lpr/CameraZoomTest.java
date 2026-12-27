package dev.higgs.lpr;

import org.junit.Test;
import dev.higgs.lpr.CameraZoom.Heat;
import java.util.Arrays;
import static org.junit.Assert.*;

public class CameraZoomTest {
    @Test public void wideSearchHasBoundedWaitForParkedCarsAndIntermittentHits(){
        CameraZoom zoom=new CameraZoom(1,5,1);
        for(int ms=0;ms<6000;ms+=300)
            assertEquals(1,zoom.next(ms,false,true,Heat.NORMAL),0);
        assertEquals("已扫车辆 · 1 秒后变焦",zoom.searchStatus);
        assertEquals(2,zoom.next(6000,false,true,Heat.NORMAL),0);
        zoom.pause();
        int first=-1;
        for(int ms=0;ms<=12000;ms+=300){
            boolean tracking=ms%2100<600;
            if(zoom.next(ms,tracking,false,Heat.NORMAL)>1){
                assertFalse(tracking);
                first=ms;
                break;
            }
            if(tracking)assertEquals("正在核对车牌",zoom.searchStatus);
        }
        assertEquals(8100,first);
    }

    @Test public void reducedSamplingStillSearchesAndHighHeatPauses(){
        CameraZoom zoom=new CameraZoom(1,5,1);
        assertEquals(360,Heat.NORMAL.probeMs);
        assertEquals(600,Heat.REDUCED.probeMs);
        for(int ms=0;ms<2400;ms+=Heat.REDUCED.scanMs)
            assertEquals(1,zoom.next(ms,false,false,Heat.REDUCED),0);
        assertEquals("降频扫描 · 1 秒后变焦",zoom.searchStatus);
        assertEquals(2,zoom.next(2500,false,false,Heat.REDUCED),0);
        for(int ms=3000;ms<16000;ms+=Heat.HOT.scanMs)
            assertEquals(1,zoom.next(ms,false,false,Heat.HOT),0);
        assertEquals("温度高，暂停变焦",zoom.searchStatus);
        assertEquals(2,search(zoom,18000),0);
        zoom.beginRamp(2,true);
        assertEquals("放大搜索中",zoom.searchStatus);
        zoom.set(2,true,20000);
        assertEquals("画面稳定中",zoom.searchStatus);
        zoom.beginRamp(1,true);
        assertEquals("缩回 1×",zoom.searchStatus);
    }
    private static float search(CameraZoom zoom,long start) {
        for(int i=0;i<4;i++)assertEquals(zoom.ratio(),zoom.next(start+i*500,false,false,Heat.NORMAL),0);
        return zoom.next(start+2400,false,false,Heat.NORMAL);
    }

    @Test public void searchReturnsToWideAndCoolsDown(){
        CameraZoom zoom=new CameraZoom(.5f,20,1);
        assertEquals(2,search(zoom,0),0);
        zoom.set(2,true,2400);
        assertEquals(3,search(zoom,2700),0);
        zoom.set(3,true,5100);
        assertEquals(1,search(zoom,5400),0);
        zoom.set(1,true,7800);
        assertEquals(1,search(zoom,8100),0);
        assertEquals(2,zoom.next(13800,false,false,Heat.NORMAL),0);
    }

    @Test public void trackingHeatManualAndHardwareLimits(){
        CameraZoom zoom=new CameraZoom(1,2.5f,1);
        zoom.set(2,true,0);
        assertEquals(1,search(zoom,0),0);
        assertEquals(2,zoom.next(3100,true,false,Heat.NORMAL),0);
        assertEquals(2,zoom.next(3400,false,false,Heat.NORMAL),0);
        assertEquals(2,zoom.next(3500,false,false,Heat.HOT),0);
        zoom.set(5,false,0);
        assertEquals(2.5f,search(zoom,10000),0);
        assertFalse(zoom.automatic());
        assertFalse(new CameraZoom(1,1,1).canSearch());
        assertEquals(8,new CameraZoom(.5f,40,1).clamp(20),0);
    }

    @Test public void smoothInAndOutCanStopAtAnyRatio(){
        CameraZoom.Ramp in=new CameraZoom.Ramp(1,5,1000,true,false);
        CameraZoom.Ramp out=new CameraZoom.Ramp(5,1,1000,true,false);
        assertEquals(1,in.at(1000),0);
        assertEquals(5,out.at(1000),0);
        assertEquals(2,in.at(2538),.002);
        assertEquals(2.5,out.at(2538),.002);
        for(int ms=1033;ms<5000;ms+=33){
            assertTrue(in.at(ms)>=in.at(ms-33)&&in.at(ms)<=in.at(ms-33)*1.02);
            assertTrue(out.at(ms)<=out.at(ms-33)&&out.at(ms)>=out.at(ms-33)*.98);
        }
        assertEquals(5,in.at(5000),0);
        assertEquals(1,out.at(5000),0);
        CameraZoom zoom=new CameraZoom(1,8,1);
        zoom.opticalStops(Arrays.asList(2.5f,5f));
        zoom.beginRamp(5,true);
        zoom.progress(3.2f);
        assertEquals(3.2f,search(zoom,6000),0);
        zoom.set(zoom.ratio(),true,8500);
        assertFalse(zoom.moving());
        assertEquals(3.2f,zoom.next(9000,true,false,Heat.NORMAL),0);
        assertEquals(5,search(zoom,9300),0);
        zoom.beginRamp(1,true);
        zoom.set(2.2f,true,12000);
        assertEquals(1,search(zoom,12300),0);
        zoom.beginRamp(4,false);
        zoom.set(1.7f,false,12000);
        zoom.progress(4);
        assertEquals(1.7f,zoom.ratio(),0);
        assertFalse(zoom.automatic());
    }

    @Test public void opticalStopsPrecedeDigitalFallback(){
        CameraZoom zoom=new CameraZoom(.5f,10,1);
        zoom.opticalStops(Arrays.asList(5f,12f));
        assertEquals(5,search(zoom,0),0);
        zoom.set(5,true,2400);
        assertEquals(1,search(zoom,2700),0);
        zoom=new CameraZoom(1,8,1);
        zoom.opticalStops(Arrays.asList(5f,2.5f,1f));
        assertEquals(Arrays.asList(1f,2f,2.5f,5f),zoom.presets);
        assertEquals(2.5f,search(zoom,0),0);
        zoom.set(2.5f,true,2400);
        assertEquals(5,search(zoom,2700),0);
    }

    @Test public void verifiedReturnPausesForAnotherCarAndRespectsManualControl(){
        CameraZoom zoom=new CameraZoom(.5f,8,1);
        assertFalse(zoom.verified());
        zoom.set(4,true,100);
        assertTrue(zoom.verified());
        zoom.beginRamp(1,true);
        CameraZoom.Ramp back=zoom.rampTo(1,100);
        assertTrue(back.afterRead());
        assertEquals(2,back.at(900),.001);
        assertEquals(1,back.at(1700),0);
        zoom.progress(back.at(900));
        zoom.set(zoom.ratio(),true,900);
        assertEquals(2,zoom.next(1200,true,false,Heat.NORMAL),0);
        assertEquals(1,search(zoom,1500),0); // Unconfirmed interruption resumes return.
        assertTrue(zoom.verified());
        zoom.beginRamp(1,true);
        zoom.set(2.7f,false,4200);
        assertFalse(zoom.verified());
        assertEquals(2.7f,search(zoom,5000),0);
        zoom.set(1,true,9000);
        assertFalse(zoom.verified());
        zoom.beginRamp(3,true);
        assertFalse(zoom.rampTo(3,11000).afterRead());
    }

    @Test public void activeLensAndCropOverrideRequestedZoom(){
        assertEquals("主摄 · 数码裁切",CameraZoom.describe(1,5,5));
        assertEquals("长焦 · 光学",CameraZoom.describe(5,5,1));
        assertEquals("长焦 · 数码裁切",CameraZoom.describe(5,5,1.3f));
        assertEquals("长焦 · 估计光学",CameraZoom.describe(5,5,0));
        assertEquals("主摄 · 估计数码",CameraZoom.describe(1,5,0));
        assertEquals("主摄 · 估计数码",CameraZoom.describe(1,5,1));
        assertEquals("镜头未知",CameraZoom.describe(0,5,0));
    }
}
