package dev.higgs.lpr.engine;

import static org.junit.Assert.*;
import java.util.*;
import org.junit.Test;

public class EngineTest {
    final float[] corners={35,45,65,45,65,55,35,55};
    Plate make(String no){return new Plate(no,"蓝牌",corners,.85f,.97f,.91f,false);}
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
        assertEquals(0,s.hits());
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
