package dev.higgs.lpr.engine;

import java.util.Locale;
import java.util.regex.Pattern;

/** All positions are in upright image pixels, ordered TL, TR, BR, BL. */
public final class Plate {
    public final String number, color;
    public final float[] corners;
    public final float detection, mean, weakest;
    public final boolean doubleRow;

    public Plate(String number, String color, float[] corners, float detection, float mean, float weakest, boolean doubleRow) {
        this.number = number;
        this.color = color;
        this.corners = corners.clone();
        this.detection = detection;
        this.mean = mean;
        this.weakest = weakest;
        this.doubleRow = doubleRow;
    }

    private static final String PREFIX = "[京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新][A-HJ-NP-Z]";
    private static final Pattern ORDINARY = Pattern.compile(PREFIX + "[A-HJ-NP-Z0-9]{5}");
    private static final Pattern ELECTRIC = Pattern.compile(PREFIX + "(?:[A-HJ-K][A-HJ-NP-Z0-9][0-9]{4}|[0-9]{5}[A-HJ-K])");
    private static final Pattern OTHER = Pattern.compile("(?:"+PREFIX+"[A-HJ-NP-Z0-9]{4}[学警港澳挂领使]|WJ[A-Z0-9]{6,7}|[使领][0-9]{6}|民航[A-Z0-9]{5})");
    public boolean plausible() {
        return detection >= .40f && mean >= .65f && (ORDINARY.matcher(number).matches()
                || ELECTRIC.matcher(number).matches() || OTHER.matcher(number).matches()
                || (doubleRow && number.matches("[京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新][0-9]{7}")));
    }
    public static String clean(String s) {
        return s.toUpperCase(Locale.ROOT).replaceAll("[\\s·•.\\-　]", "");
    }
    // Only common layouts may pause the live scanner. Other readings remain available on demand.
    public boolean stableCandidate() {
        boolean layout = ORDINARY.matcher(number).matches() || ELECTRIC.matcher(number).matches();
        return layout && detection >= 0.53f && mean >= 0.88f && weakest >= 0.58f;
    }
    public float centerX() { return (corners[0]+corners[2]+corners[4]+corners[6])*.25f; }
    public float centerY() { return (corners[1]+corners[3]+corners[5]+corners[7])*.25f; }
}
