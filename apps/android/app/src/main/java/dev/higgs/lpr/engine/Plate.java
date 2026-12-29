package dev.higgs.lpr.engine;

import java.util.Locale;

/** Presentation data from the native engine. Corners are TL/TR/BR/BL in upright image pixels. */
public final class Plate {
    public final String number, rawNumber, color;
    public final float[] corners;
    public final float detection, mean, weakest;
    public final boolean doubleRow, ctcFallback;
    private final boolean stable;
    private final int problem, fallback;

    // Historical records only need their stored number and outline.
    public Plate(String number,String color,float[] corners,float detection,float mean,float weakest,boolean doubleRow) {
        this(number,number,color,corners,detection,mean,weakest,doubleRow,false,1,0);
    }

    Plate(String number,String rawNumber,String color,float[] corners,float detection,float mean,float weakest,
          boolean doubleRow,boolean stable,int problem,int fallback) {
        this.number=number; this.rawNumber=rawNumber; this.color=color; this.corners=corners;
        this.detection=detection; this.mean=mean; this.weakest=weakest; this.doubleRow=doubleRow;
        this.stable=stable; this.problem=problem; this.fallback=fallback; ctcFallback=fallback!=0;
    }
    public boolean plausible(){return problem==0;}
    public boolean stableCandidate(){return stable;}
    public String status(){
        return switch(problem){
            case 0 -> "识别正常";
            case 1 -> "定位置信度低";
            case 2 -> "识别失败";
            case 3 -> "识别格式错误";
            default -> "识别置信度低";
        };
    }
    public String fallbackNote(){
        return switch(fallback){
            case 1 -> "CNN + CTC 强光补读";
            case 2 -> "原版 CNN + CTC 单行补读";
            case 3 -> "原版 CNN + CTC 警牌补读";
            case 4 -> "原版 CNN + CTC 格式补读";
            default -> "";
        };
    }
    public static String clean(String s){return s.toUpperCase(Locale.ROOT).replaceAll("[\\s·•.\\-　]", "");}
    public float centerX(){return (corners[0]+corners[2]+corners[4]+corners[6])*.25f;}
    public float centerY(){return (corners[1]+corners[3]+corners[5]+corners[7])*.25f;}
}
