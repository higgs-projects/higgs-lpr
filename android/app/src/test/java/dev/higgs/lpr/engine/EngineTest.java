package dev.higgs.lpr.engine;

import static org.junit.Assert.*;
import java.util.*;
import org.junit.Test;

public class EngineTest {
    final float[] corners={35,45,65,45,65,55,35,55};
    Plate make(String no){return new Plate(no,"蓝牌",corners,.85f,.97f,.91f,false);}
    @Test public void inferenceSettingsAreScopedToOneEngine(){
        assertEquals(.40f,new Rules(Map.of("minDetection",99)).minDetection,0);
        assertEquals(.40f,new Rules(Map.of("minDetection","invalid")).minDetection,0);
        Rules tuned=new Rules(Map.of("minDetection",60,"correctZero",0,"frames",2,
                "policeLive",0,"wideRatio",31,"retryMean",90));
        assertEquals(3.1f,tuned.wideRatio,0);
        String raw="京0D1234";
        float[][] logits=new float[8][83];
        for(int i=0;i<raw.length();++i)logits[i][PlateEngine.SLOT_LABELS.indexOf(raw.charAt(i))]=16;
        var box=new PlateEngine.Box(corners,.9f,false);
        Plate literal=PlateEngine.decode(logits,null,box,PlateEngine.SLOT_LABELS,false,tuned);
        assertEquals(raw,literal.number);
        assertFalse(literal.plausible());
        assertEquals("京OD1234",PlateEngine.decode(logits,null,box,PlateEngine.SLOT_LABELS,false).number);
        Stability tracker=new Stability();
        Plate police=new Plate("云A1234警","白牌",corners,.9f,.99f,.98f,false,Plate.Fallback.NONE,tuned);
        assertTrue(police.plausible());
        assertFalse(tracker.canTrack(police,100,100));
        Plate tracked=new Plate("京AD1234","蓝牌",corners,.9f,.93f,.8f,false,Plate.Fallback.NONE,tuned);
        assertEquals(-1,tracker.update(List.of(tracked),100,100,300));
        assertEquals(0,tracker.update(List.of(tracked),100,100,600));
        assertNotNull(tracked.asReferenceFallback(Plate.Fallback.SINGLE_ROW));
        assertFalse(new Plate("京AD1234","蓝牌",corners,.55f,.98f,.8f,false,Plate.Fallback.NONE,tuned).plausible());
    }
    @Test public void tokenList(){
        assertEquals(78,PlateEngine.ORIGINAL_LABELS.length());
        assertEquals('#',PlateEngine.ORIGINAL_LABELS.charAt(0));
    }
    @Test public void blankSeparatesIdenticalCharacters(){
        String s="粤粤###AA111#11#2#33#4";
        float[][] x=new float[21][78];
        for(int i=0;i<s.length();i++)x[i][PlateEngine.ORIGINAL_LABELS.indexOf(s.charAt(i))]=20;
        Plate p=PlateEngine.decode(x,new float[]{0,1,0,0,0},new PlateEngine.Box(corners,.9f,false),PlateEngine.ORIGINAL_LABELS,true);
        assertEquals("粤A11234",p.number);
        assertEquals("蓝牌",p.color);
        assertTrue(p.stableCandidate());
    }
    @Test public void referenceCtcCorrectsOnlySecondDecodedZero(){
        String path="粤粤00#0#0";
        float[][] logits=new float[21][PlateEngine.ORIGINAL_LABELS.length()];
        for(int i=0;i<path.length();i++)logits[i][PlateEngine.ORIGINAL_LABELS.indexOf(path.charAt(i))]=16;
        var box=new PlateEngine.Box(corners,.9f,false);
        Plate p=PlateEngine.decode(logits,new float[5],box,PlateEngine.ORIGINAL_LABELS,true);
        assertEquals("粤000",p.rawNumber);
        assertEquals("粤O00",p.number);
        assertEquals("粤000",PlateEngine.decode(logits,new float[5],box,PlateEngine.ORIGINAL_LABELS,true,
                new Rules(Map.of("correctZero",0))).number);
    }
    @Test public void trainedCtcVocabularyAndTimesteps(){
        String s="粤粤###AA111#11#2#33#4#应";
        assertEquals(86,PlateEngine.CTC_LABELS.length());
        for(int steps:new int[]{21,42}){
            float[][] x=new float[steps][86];
            for(int i=0;i<s.length() && i<steps;i++)x[i][PlateEngine.CTC_LABELS.indexOf(s.charAt(i))]=20;
            Plate p=PlateEngine.decode(x,new float[]{0,1,0,0,0},new PlateEngine.Box(corners,.9f,false),
                                       PlateEngine.CTC_LABELS,true);
            assertEquals(steps==21 ? "粤A11234" : "粤A11234应",p.number);
        }
    }
    @Test public void plausibility(){
        assertTrue(make("浙B2V9L7").plausible());
        assertTrue(make("沪AF71017").plausible());
        assertTrue(make("川AA16052").plausible());
        assertTrue(make("琼A6716学").plausible());
        assertFalse(make("琼A6716学").stableCandidate());
        assertFalse(make("危B险品").plausible());
        assertFalse(make("粤A1234I").plausible());
        assertEquals("粤B12345",Plate.clean("粤 b·12345"));
    }
    @Test public void formatRetryRequiresBadFormatAndReliableIndependentReading(){
        Plate invalid=make("浙A122334");
        Plate.Fallback reason=invalid.referenceRetry();
        assertEquals(Plate.Fallback.FORMAT,reason);
        assertEquals("识别格式错误",invalid.status());
        assertEquals("识别失败",make("").status());
        assertEquals(reason,make("").referenceRetry());
        assertEquals("识别置信度低",new Plate("浙A12234","",corners,.8f,.4f,.2f,false).status());
        assertEquals("定位置信度低",new Plate("","",corners,.36f,0,0,false).status());
        for(Rules settings:List.of(new Rules(Map.of("formatRetry",0)),new Rules(Map.of("formatDetection",90)))){
            Plate restricted=new Plate(invalid.number,"蓝牌",corners,.85f,.99f,.95f,false,Plate.Fallback.NONE,settings);
            assertNotEquals(reason,restricted.referenceRetry());
        }
        assertNull(invalid.asReferenceFallback(reason));
        assertNull(make("浙A1234警").asReferenceFallback(reason));
        assertNull(new Plate("浙A12234","蓝牌",corners,.85f,.93f,.91f,false).asReferenceFallback(reason));
        assertNull(new Plate("浙A12234","蓝牌",corners,.85f,.99f,.60f,false).asReferenceFallback(reason));
        Plate normal=make("浙A12234");
        assertEquals(Plate.Fallback.NONE,normal.referenceRetry());
        assertEquals(Plate.Fallback.NONE,make("沪AF71117").referenceRetry());
        Plate accepted=normal.asReferenceFallback(reason);
        assertEquals("浙A12234",accepted.number);
        assertTrue(accepted.ctcFallback && accepted.plausible());
        assertEquals("识别正常",accepted.status());
        assertTrue(accepted.fallbackNote().contains("格式补读"));
    }
    @Test public void rejectedBoxesAreVisibleButCannotReplaceValidOnes(){
        var recovery=new PlateEngine.Recovery(false,1);
        Plate missed=make("浙A122334");
        recovery.reject(make(""));
        recovery.reject(missed);
        assertSame(missed,recovery.preview());
        List<Plate> diagnostics=new ArrayList<>();
        recovery.appendDiagnostics(diagnostics);
        assertEquals(List.of(missed),diagnostics);
        var other=new Plate("","",new float[]{5,5,35,5,35,15,5,15},.9f,0,0,false);
        recovery.reject(other);
        var good=make("浙A12234");
        List<Plate> plates=new ArrayList<>(List.of(good));
        recovery.appendDiagnostics(plates);
        assertEquals(List.of(good,other),plates);
        Stability stable=new Stability();
        for(long t:new long[]{300,600,900})assertEquals(-1,stable.update(diagnostics,100,100,t));
        assertEquals(0,stable.hits());
    }
    @Test public void policeNeedsThreeSeparateFramesAndAValidSuffix(){
        Plate police=new Plate("粤01234警","白牌",corners,.89f,.99f,.94f,false);
        assertEquals("粤O1234警",police.number);
        assertTrue(police.stableCandidate());
        assertEquals(Plate.Fallback.NONE,police.referenceRetry());
        Plate uncertain=new Plate("粤01234警","白牌",corners,.89f,.971f,.796f,false);
        assertEquals(Plate.Fallback.POLICE,uncertain.referenceRetry());
        assertFalse(make("粤A123警").stableCandidate());
        assertFalse(make("粤A1234港").stableCandidate());
        assertFalse(new Plate("粤A1234警","白牌",corners,.89f,.97f,.57f,false).stableCandidate());
        Stability s=new Stability();
        List<Plate> frame=List.of(police,police);
        assertEquals(-1,s.update(frame,100,100,300));
        assertEquals(-1,s.update(frame,100,100,300));
        assertEquals(-1,s.update(frame,100,100,600));
        assertEquals(0,s.update(frame,100,100,900));
        s.confirm(police.number);
        assertEquals(-1,s.update(frame,100,100,1200));
        assertEquals(0,s.hits());
    }
    @Test public void unsplitRetryPreservesTheOriginalBoxAndTrackingThreshold(){
        Plate low=new Plate("粤A11223D","绿牌",corners,.47f,.77f,.36f,true);
        assertEquals(Plate.Fallback.SINGLE_ROW,low.referenceRetry());
        Plate result=new Plate("粤A11223","黄牌",corners,.47f,.99f,.97f,false)
                .asReferenceFallback(low.referenceRetry());
        assertTrue(result.ctcFallback && result.plausible());
        assertFalse(result.doubleRow || result.stableCandidate());
        assertArrayEquals(corners,result.corners,0);
        assertEquals(.47f,result.detection,0);
        assertEquals(Plate.Fallback.NONE,new Plate("粤A11223","黄牌",corners,.85f,.99f,.97f,true).referenceRetry());
        assertEquals(Plate.Fallback.NONE,new Plate("粤0123456","黄牌",corners,.47f,.76f,.42f,true).referenceRetry());
        assertNull(low.asReferenceFallback(Plate.Fallback.SINGLE_ROW));
    }
    @Test public void onlyStrongWhitePoliceCanReplaceAWeakSingleRow(){
        Plate low=new Plate("皖A03337","蓝牌",corners,.89f,.60f,.33f,false);
        assertEquals(Plate.Fallback.POLICE,low.referenceRetry());
        assertEquals(Plate.Fallback.NONE,make("京A12345").referenceRetry());
        assertEquals(Plate.Fallback.NONE,make("京A1234学").referenceRetry());
        assertNull(make("京A1234警").asReferenceFallback(low.referenceRetry()));
        for(String text:new String[]{"京A12345","京A1234学","京11234警"})
            assertNull(new Plate(text,"白牌",corners,.89f,.99f,.98f,false).asReferenceFallback(low.referenceRetry()));
        assertNull(new Plate("京A1234警","白牌",corners,.89f,.99f,.70f,false).asReferenceFallback(low.referenceRetry()));
        Plate ok=new Plate("京01234警","白牌",corners,.89f,.99f,.98f,false).asReferenceFallback(low.referenceRetry());
        assertEquals("京01234警",ok.rawNumber);
        assertEquals("京O1234警",ok.number);
        assertTrue(ok.stableCandidate() && ok.ctcFallback && ok.fallbackNote().contains("警牌"));
        int[] pixels=new int[10000];
        Arrays.fill(pixels,0x446699);
        Pixels frame=new Pixels(pixels,100,100);
        assertFalse(frame.redSuffix(corners));
        for(int y=45;y<=55;y++)Arrays.fill(pixels,y*100+61,y*100+66,0xbb6699);
        assertTrue(frame.redSuffix(corners));
    }
    @Test public void regionOIsNotASerialZero(){
        Plate literal=make("粤OA0069");
        assertTrue(literal.plausible() && literal.stableCandidate());
        assertEquals(literal.rawNumber,literal.number);
        Plate candidate=make("粤0A0069");
        assertEquals("粤0A0069",candidate.rawNumber);
        assertEquals("粤OA0069",candidate.number);
        assertTrue(candidate.plausible() && candidate.stableCandidate());
        assertEquals("粤A00009",make("粤A00009").number);
        assertFalse(make("粤AO0069").plausible());
        assertFalse(make("粤IA0069").plausible());
        assertFalse(make("粤1A0069").plausible());
        assertEquals("使012345",make("使012345").number);
        Plate twoRows=new Plate("粤0123456","黄牌",corners,.85f,.97f,.91f,true);
        assertEquals("粤0123456",twoRows.number);
        assertTrue(twoRows.plausible());
        String path="粤0A0#069";
        float[][] logits=new float[21][PlateEngine.CTC_LABELS.length()];
        for(int i=0;i<path.length();i++)logits[i][PlateEngine.CTC_LABELS.indexOf(path.charAt(i))]=16;
        Plate decoded=PlateEngine.decode(logits,new float[]{0,1,0,0,0},
            new PlateEngine.Box(corners,.91f,false),PlateEngine.CTC_LABELS,true);
        assertEquals("粤OA0069",decoded.number);
    }
    @Test public void threeFramesAndReset(){
        Stability s=new Stability();
        List<Plate> a=Collections.singletonList(make("苏A12345")),b=Collections.singletonList(make("苏A12346"));
        assertEquals(-1,s.update(a,100,100,100));
        assertEquals(-1,s.update(a,100,100,500));
        assertEquals(-1,s.update(b,100,100,900));
        assertEquals(-1,s.update(b,100,100,1300));
        assertEquals(0,s.update(b,100,100,1700));
        assertEquals(-1,s.update(b,100,100,3100));
        assertEquals(-1,s.update(Collections.emptyList(),100,100,3500));
        assertEquals(1,s.hits());
        assertEquals(-1,s.update(Collections.emptyList(),100,100,3800));
        assertEquals(0,s.hits());
    }
    @Test public void liveGapDoesNotCountAsAReading(){
        Stability s=new Stability();
        Plate a=make("苏A12345"), b=make("苏A12346");
        List<Plate> one=Collections.singletonList(a);
        assertEquals(-1,s.update(one,100,100,300));
        assertEquals(-1,s.update(one,100,100,300));
        assertEquals(1,s.hits());
        assertEquals(-1,s.update(Collections.emptyList(),100,100,600));
        assertEquals(-1,s.update(one,100,100,900));
        assertEquals(2,s.hits());
        assertEquals(1,s.update(Arrays.asList(b,a),100,100,1200));
        s.clear();
        s.update(one,100,100,300);
        s.update(Collections.emptyList(),100,100,600);
        s.update(one,100,100,900);
        s.update(Collections.emptyList(),100,100,1200);
        assertEquals(1,s.hits());
        assertEquals(-1,s.update(one,100,100,1500));
        assertEquals(0,s.update(one,100,100,1800));
        s.clear();
        s.update(one,100,100,1500);
        s.update(Collections.emptyList(),100,100,1800);
        s.update(one,100,100,2900);
        assertEquals(1,s.hits());
    }
    @Test public void centerProbesBackOffUntilTrackingResumes(){
        Stability s=new Stability();
        int center=0,detail=0;
        for(int ms=0;ms<18000;ms+=300) {
            if(!s.tryCenter(ms))continue;
            center++;
            if(s.tryDetail(ms))detail++;
        }
        assertEquals(30,center);
        assertEquals(10,detail);
        s.clear();
        Plate a=make("苏A12345");
        assertTrue(s.tryCenter(300) && s.tryDetail(300));
        s.update(Collections.singletonList(a),100,100,300);
        assertTrue(s.tryCenter(600) && s.tryDetail(600));
        s.confirm(a.number);
        s.update(Collections.emptyList(),100,100,900,false);
        assertFalse(s.canTrack(a,100,100));
        s.update(Collections.emptyList(),100,100,2400,true);
        assertTrue(s.canTrack(a,100,100));
    }
    @Test public void zoomRestartsConfirmationButKeepsVerifiedPlates(){
        Stability s=new Stability();
        List<Plate> pair=Arrays.asList(make("苏A12345"),make("苏A12346"));
        assertEquals(0,s.confirmedCount());
        s.confirm(pair.get(0).number);
        s.update(pair,100,100,100);
        s.update(pair,100,100,400);
        assertEquals(2,s.hits());
        s.resetCandidate();
        assertEquals(1,s.confirmedCount());
        assertEquals(-1,s.update(pair,100,100,700));
        assertEquals(1,s.hits());
        assertFalse(s.canTrack(pair.get(0),100,100));
    }
    @Test public void returningZoomIgnoresOldCarWithoutBlockingANewNumber(){
        Stability s=new Stability();
        Plate a=make("苏A12345"),b=make("苏A12346");
        s.confirm(a.number,9000);
        assertFalse(s.newReading(a));
        assertFalse(s.newReading(make("")));
        assertTrue(s.newReading(b));
        assertEquals(0,s.hits()); // A probe never casts a vote.
        s.update(Collections.emptyList(),100,100,2000,true);
        assertFalse(s.canTrack(a,100,100));
        List<Plate> pair=Arrays.asList(a,b);
        assertEquals(-1,s.update(pair,100,100,2300));
        assertFalse(s.onlyVerified());
        assertEquals(-1,s.update(pair,100,100,2600));
        assertEquals(1,s.update(pair,100,100,2900));
        s.confirm(b.number,10900);
        assertFalse(s.newReading(b));
        s.update(pair,100,100,9500);
        assertTrue(s.onlyVerified());
        assertFalse(s.canTrack(a,100,100));
        s.update(Collections.emptyList(),100,100,9800,true);
        assertFalse(s.onlyVerified());
        assertTrue(s.newReading(a));
        assertFalse(s.newReading(b));
    }
    @Test public void zoomProbesCountDistinctBoxesOnly(){
        PlateEngine.Box original=new PlateEngine.Box(corners,.9f,false);
        float[] shifted=corners.clone();
        for(int i=0;i<8;i+=2)shifted[i]+=30;
        List<PlateEngine.Box> boxes=new ArrayList<>(Arrays.asList(
                new PlateEngine.Box(shifted,.36f,false),original,original));
        PlateEngine.distinctBoxes(boxes,.4f);
        assertEquals(1,boxes.size());
        boxes.add(new PlateEngine.Box(shifted,.8f,false));
        PlateEngine.distinctBoxes(boxes,.4f);
        assertEquals(2,boxes.size());
    }
    @Test public void consecutivePlatesNeedSeparateConfirmation(){
        Stability s=new Stability();
        List<Plate> pair=Arrays.asList(make("苏A12345"),make("苏A12346"));
        assertEquals(-1,s.update(pair,100,100,100));
        assertEquals(-1,s.update(pair,100,100,400));
        assertEquals(0,s.update(pair,100,100,700));
        s.confirm(pair.get(0).number);
        assertEquals(-1,s.update(pair,100,100,1000));
        assertEquals(-1,s.update(pair,100,100,1300));
        assertEquals(1,s.update(pair,100,100,1600));
        s.confirm(pair.get(1).number);
        for (int time=1900;time<=3100;time+=300) {
            assertEquals(-1,s.update(pair,100,100,time));
            assertEquals(0,s.hits());
        }
        s.update(Collections.emptyList(),100,100,3400);
        assertEquals(-1,s.update(pair,100,100,3700));
        assertEquals(1,s.hits());
        s.clear();
        assertEquals(0,s.hits());
    }
    @Test public void centerBandKeepsSourceRowsAndClampsBothEdges(){
        int[] rows=new int[4*9];
        for(int y=0;y<9;y++) Arrays.fill(rows,4*y,4*y+4,y*16);
        Pixels frame=new Pixels(rows,4,9);
        assertEquals(32,frame.at(0,-.5f,2));
        assertEquals(56,frame.at(1,1.5f,2));
        assertEquals(96,frame.at(3,4.5f,2));
        assertEquals(128,frame.at(3,8));
    }
    @Test public void onlyNewStablePlatesInGuideCanSkipFocusedDetection(){
        Stability state=new Stability();
        Plate a=make("苏A12345");
        assertTrue(state.canTrack(a,100,100));
        assertFalse(state.canTrack(a,100,200));
        assertFalse(state.canTrack(new Plate(a.number,a.color,corners,.5f,.97f,.91f,false),100,100));
        state.confirm(a.number);
        assertFalse(state.canTrack(a,100,100));
        Plate b=make("苏A12346");
        assertEquals(-1,state.update(Arrays.asList(a,b,b),100,100,300));
        assertEquals(1,state.hits());
    }
    @Test public void badGeometry(){
        assertFalse(PlateEngine.convex(new float[8]));
        assertTrue(PlateEngine.convex(corners));
        assertFalse(PlateEngine.convex(new float[]{0,0,10,10,0,10,10,0}));
    }
    @Test public void bilinear(){
        Pixels p=new Pixels(new int[]{0xff0000,0x0000ff,0xff0000,0x0000ff},2,2);
        assertEquals(0x800080,p.at(.5f,.5f));
        assertEquals(0xff0000,p.at(-10,-4));
        assertEquals(0x0000ff,p.at(4,4));
    }
    @Test public void marginFollowsPerspectiveWithoutMovingOverlay(){
        float[] q={20,10,120,20,110,60,30,50};
        var box=new PlateEngine.Box(q,.82f,false);
        assertArrayEquals(new float[]{14,9.4f,120,20,110,60,25.2f,49.4f},box.crop(.06f),.0001f);
        assertEquals(20f,box.points[0],0f);
        assertArrayEquals(q,new PlateEngine.Box(q,.82f,true).crop(.06f),0f);
    }
    @Test public void exposureIsLocalAndGainClipsWithoutChangingTheSource(){
        int[] data=new int[100*100];
        Arrays.fill(data,0xffffff);
        for(int y=44;y<57;y++) Arrays.fill(data,y*100+34,y*100+67,0x640a14);
        Pixels image=new Pixels(data,100,100);
        assertEquals(38,image.plateLuma(corners));
        float[] crop=new float[3*4*2];
        image.rectify(corners,false,false,4,2,crop,3);
        assertEquals(1f,crop[0],.0001f);
        assertEquals(30/127.5f-1,crop[8],.0001f);
        assertEquals(60/127.5f-1,crop[16],.0001f);
        assertEquals(0x640a14,data[5050]);
    }
    @Test public void equalizationIsOnlyForFramesWithHighlights(){
        assertNull(new Pixels(new int[]{0,1,2,3},2,2).equalizedHighlights());
        assertNull(new Pixels(new int[]{-1,-1,-1,-1},2,2).equalizedHighlights());
        int[] data={0x101010,0x101010,0x808080,0xffffff};
        Pixels recovery=new Pixels(data,2,2).equalizedHighlights();
        assertArrayEquals(new int[]{0,0,0x808080,0xffffff},recovery.data);
        assertEquals(0x101010,data[0]);
    }
    @Test public void liveGlareRequiresBothShadowsAndBrightSpots(){
        int[] data=new int[160*160];
        Pixels image=new Pixels(data,160,160);
        assertFalse(image.strongGlare());
        data[0]=0xffffff;
        assertTrue(image.strongGlare());
        Arrays.fill(data,0xffffff);
        assertFalse(image.strongGlare());
    }
    @Test public void glareChoosesOnlyOneSideAndKeepsTheOriginalQuad(){
        int[] scene=new int[100*100];
        for(int y=0;y<100;y++)Arrays.fill(scene,100*y+66,100*(y+1),0xffffff);
        Pixels frame=new Pixels(scene,100,100);
        assertEquals(1,frame.glareSide(corners));
        PlateEngine.Box box=new PlateEngine.Box(corners,.9f,false);
        float[] extended=box.crop(0,.06f);
        assertEquals(35,extended[0],0);
        assertEquals(66.8f,extended[2],.001f);
        assertEquals(65,box.points[2],0);
        for(int y=0;y<100;y++)Arrays.fill(scene,100*y,100*y+35,0xffffff);
        assertEquals(0,frame.glareSide(corners));
        for(int y=0;y<100;y++)Arrays.fill(scene,100*y+66,100*(y+1),0);
        assertEquals(-1,frame.glareSide(corners));
    }
    @Test public void plateContrastPreservesDarkStrokesAndResetsBetweenReads(){
        Pixels.PlateContrast contrast=new Pixels.PlateContrast();
        int n=168*48;
        float[] input=new float[3*n];
        Arrays.fill(input,(220/255f-.588f)/.193f);
        for(int c=0;c<3;c++)input[c*n+84]=(80/255f-.588f)/.193f;
        contrast.normalize(input);
        assertTrue(input[84]<input[83]);
        assertEquals(input[84],input[n+84],0);
        assertEquals(input[84],input[2*n+84],0);
        Arrays.fill(input,0);
        contrast.normalize(input);
        for(float v:input)assertEquals((144/255f-.588f)/.193f,v,0);
    }
    @Test public void glareRetryThrottlesWithoutTakingOverCenterTracking(){
        Stability s=new Stability();
        assertTrue(s.tryGlare(0));
        assertFalse(s.tryGlare(300));
        assertTrue(s.tryGlare(900));
        List<Plate> plates=Collections.singletonList(make("粤A12345"));
        s.update(plates,100,100,900);
        assertTrue(s.tryGlare(1200));
        s.clear();
        s.update(plates,100,100,300);
        assertFalse(s.tryGlare(600));
    }
    @Test public void fallbackDoesNotDiscardTheRawNumber(){
        Plate result=make("粤0A0069").asCtcFallback("黄牌",corners);
        assertEquals("黄牌",result.color);
        assertArrayEquals(corners,result.corners,0);
        assertTrue(result.ctcFallback);
        assertEquals("粤OA0069",result.number);
        assertEquals("粤0A0069",result.rawNumber);
    }

    @Test public void spatialVocabularyAndRepetition(){
        assertEquals(83,PlateEngine.SLOT_LABELS.length());
        for(String value:new String[]{"粤A88888","沪AF71017","苏W22J99","浙A12345"}){
            float[][] logits=new float[8][83];
            for(int i=0;i<8;i++)logits[i][i<value.length()?PlateEngine.SLOT_LABELS.indexOf(value.charAt(i)):0]=16;
            Plate r=PlateEngine.decode(logits,new float[]{0,0,0,0,1},new PlateEngine.Box(corners,.92f,true),PlateEngine.SLOT_LABELS,false);
            assertEquals(value,r.number);
            assertEquals("黄牌",r.color);
            assertTrue(r.doubleRow);
            assertTrue(r.plausible());
        }
    }
    @Test public void keepsBothRowsRgb(){
        int[] pixels=new int[80*40];
        Arrays.fill(pixels,0,80*20,0xffff0000);
        Arrays.fill(pixels,80*20,80*40,0xff0000ff);
        float[] input=new float[160*64*3];
        new Pixels(pixels,80,40).rectify(new float[]{0,0,79,0,79,39,0,39},false,false,160,64,input);
        int plane=160*64;
        for(int x:new int[]{20,140}){
            assertEquals(1,input[160*10+x],.001);
            assertEquals(-1,input[plane+160*10+x],.001);
            assertEquals(-1,input[160*55+x],.001);
            assertEquals(1,input[plane*2+160*55+x],.001);
        }
    }
    @Test public void spatialBlankIsNotAPlate(){
        Plate r=PlateEngine.decode(new float[8][83],new float[5],new PlateEngine.Box(corners,1,false),PlateEngine.SLOT_LABELS,false);
        assertEquals("",r.number);
        assertFalse(r.plausible());
    }

    @Test public void clearLprPreservesRepeatedDigitsWithoutInventingAColor(){
        float[][] logits=new float[8][83];
        String text="皖AD45889";
        for(int i=0;i<text.length();i++)logits[i][PlateEngine.SLOT_LABELS.indexOf(text.charAt(i))]=20;
        Plate plate=PlateEngine.decode(logits,null,new PlateEngine.Box(corners,.9f,false),PlateEngine.SLOT_LABELS,false);
        assertEquals(text,plate.number);
        assertEquals("",plate.color);
        assertTrue(plate.stableCandidate());
    }

    @Test public void sameRectifiedRgbAsIos(){
        int[] pixels = new int[80 * 40];
        for (int i = 0; i < pixels.length; i++) {
            pixels[i] = 0xff000000 | ((i * 1103515245 + 12345) & 0xffffff);
        }
        float[] tensor = new float[3 * 64 * 160];
        new Pixels(pixels, 80, 40).rectify(new float[]{4,7,75,2,71,36,8,31},false,false,160,64,tensor);
        long hash = 0xcbf29ce484222325L;
        for (float value : tensor) {
            hash = (hash ^ Math.round((value + 1f) * 127.5f)) * 0x100000001b3L;
        }
        assertEquals(0xab900e5dcbc471b8L, hash);
    }
}
