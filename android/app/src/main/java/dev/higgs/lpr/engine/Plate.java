package dev.higgs.lpr.engine;

import java.util.Locale;
import java.util.regex.Pattern;

/** All positions are in upright image pixels, ordered TL, TR, BR, BL. */
public final class Plate {
    enum Fallback { NONE, GLARE, SINGLE_ROW, POLICE, FORMAT }
    private final Fallback fallback;
    private final boolean originalCtc;
    final Rules rules;
    public final String number, rawNumber, color;
    public final float[] corners;
    public final float detection, mean, weakest;
    public final boolean doubleRow, ctcFallback;

    public Plate(String number, String color, float[] corners, float detection, float mean, float weakest, boolean doubleRow) {
        this(number,color,corners,detection,mean,weakest,doubleRow,Fallback.NONE,Rules.DEFAULT);
    }
    Plate(String number, String color, float[] corners, float detection, float mean, float weakest,
                  boolean doubleRow, Fallback fallback, Rules rules) {
        this(number,color,corners,detection,mean,weakest,doubleRow,fallback,rules,false);
    }
    Plate(String number, String color, float[] corners, float detection, float mean, float weakest,
          boolean doubleRow, Fallback fallback, Rules rules, boolean originalCtc) {
        this.originalCtc = originalCtc;
        this.rules = rules;
        this.rawNumber = number;
        this.number = rules.correctZero ? normalizeRegion(number, originalCtc) : number;
        this.color = color;
        this.corners = corners.clone();
        this.detection = detection;
        this.mean = mean;
        this.weakest = weakest;
        this.doubleRow = doubleRow;
        this.fallback = fallback;
        this.ctcFallback = fallback!=Fallback.NONE;
    }
    Plate asCtcFallback(String rgbColor,float[] originalCorners) {
        return new Plate(rawNumber,rgbColor,originalCorners,detection,mean,weakest,doubleRow,Fallback.GLARE,rules,originalCtc);
    }
    public String fallbackNote() {
        return switch(fallback) {
            case SINGLE_ROW -> "原版 CNN + CTC 单行补读";
            case FORMAT -> "原版 CNN + CTC 格式补读";
            case POLICE -> "原版 CNN + CTC 警牌补读";
            case GLARE -> "CNN + CTC 强光补读";
            case NONE -> "";
        };
    }

    private static final String PROVINCE = "[京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新]";
    private static final String PREFIX = PROVINCE + "[A-HJ-Z]";
    private static final Pattern ORDINARY = Pattern.compile(PREFIX + "[A-HJ-NP-Z0-9]{5}");
    private static final Pattern ELECTRIC = Pattern.compile(PREFIX + "(?:[A-HJ-K][A-HJ-NP-Z0-9][0-9]{4}|[0-9]{5}[A-HJ-K])");
    private static final Pattern OTHER = Pattern.compile("(?:"+PREFIX+"[A-HJ-NP-Z0-9]{4}[学警港澳挂领使]|WJ[A-Z0-9]{6,7}|[使领][0-9]{6}|民航[A-Z0-9]{5})");
    private static final Pattern DOUBLE_DIGITS = Pattern.compile(PROVINCE + "[0-9]{7}");

    // The reference CTC alphabet has no O. Other readers require a valid regional plate.
    private static String normalizeRegion(String raw, boolean originalCtc) {
        if (raw.length()<2 || raw.charAt(1)!='0') return raw;
        String candidate = raw.charAt(0)+"O"+raw.substring(2);
        if (originalCtc) return candidate;
        return ORDINARY.matcher(candidate).matches() || ELECTRIC.matcher(candidate).matches()
                || OTHER.matcher(candidate).matches() ? candidate : raw;
    }
    boolean validFormat() {
        return common() || OTHER.matcher(number).matches() || (doubleRow && DOUBLE_DIGITS.matcher(number).matches());
    }
    public boolean plausible() {
        return detection>=rules.minDetection && mean>=rules.minMean && validFormat();
    }
    public String status() {
        if(detection<rules.minDetection) return "定位置信度低";
        if(number.isEmpty()) return "识别失败";
        if(!validFormat()) return "识别格式错误";
        return mean>=rules.minMean ? "识别正常" : "识别置信度低";
    }
    public static String clean(String s) {
        return s.toUpperCase(Locale.ROOT).replaceAll("[\\s·•.\\-　]", "");
    }
    private boolean police() {
        return number.length()==7 && number.endsWith("警") && OTHER.matcher(number).matches();
    }
    boolean common() {
        return ORDINARY.matcher(number).matches() || ELECTRIC.matcher(number).matches();
    }
    public boolean stableCandidate() {
        return detection >= rules.stableDetection && mean >= rules.stableMean && weakest >= rules.stableWeak && (common() || police());
    }
    Fallback referenceRetry() {
        if(detection<rules.minDetection)return Fallback.NONE;
        if(rules.formatRetry && !validFormat() && detection>=rules.formatDetection &&
                (!doubleRow || detection>=rules.doubleLimit))return Fallback.FORMAT;
        if(plausible()) {
            if(police()) {
                if(doubleRow || (mean>=rules.overrideMean && weakest>=rules.overrideWeak))return Fallback.NONE;
            } else if(!common())return Fallback.NONE;
            else if(mean>=rules.stableMean && weakest>=rules.stableWeak) {
                float[] q=corners;
                if(!doubleRow || detection>=rules.stableDetection ||
                        Math.hypot(q[2]-q[0],q[3]-q[1])<rules.wideRatio*Math.hypot(q[6]-q[0],q[7]-q[1]))
                    return Fallback.NONE;
            }
        }
        if(doubleRow)return detection<rules.doubleLimit ? Fallback.SINGLE_ROW : Fallback.NONE;
        return detection>=rules.stableDetection ? Fallback.POLICE : Fallback.NONE;
    }
    Plate asReferenceFallback(Fallback reason) {
        if(!(detection>=rules.minDetection && mean>=rules.retryMean && weakest>=rules.retryWeak))return null;
        if(reason==Fallback.FORMAT) {
            if(!plausible() || (police() && (!rules.policeRetry || !"白牌".equals(color))))return null;
            return new Plate(rawNumber,color,corners,detection,mean,weakest,doubleRow,reason,rules,originalCtc);
        }
        if(doubleRow)return null;
        boolean accepted=reason==Fallback.POLICE ? "白牌".equals(color) && police()
                : reason==Fallback.SINGLE_ROW && common();
        if(!accepted)return null;
        return new Plate(rawNumber,color,corners,detection,mean,weakest,false,reason,rules,originalCtc);
    }
    boolean sameLocation(Plate other) {
        return sameLocation(corners,other.corners);
    }
    static boolean sameLocation(float[] corners,float[] other) {
        for(int axis=0;axis<2;axis++){
            float lo=corners[axis],hi=lo;
            for(int i=axis+2;i<8;i+=2){lo=Math.min(lo,corners[i]);hi=Math.max(hi,corners[i]);}
            float delta=center(corners,axis)-center(other,axis);
            if(Math.abs(delta)>.4f*(hi-lo))return false;
        }
        return true;
    }
    private static float center(float[] q,int axis) { return (q[axis]+q[axis+2]+q[axis+4]+q[axis+6])*.25f; }
    public float centerX() { return center(corners,0); }
    public float centerY() { return center(corners,1); }
}
