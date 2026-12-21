package dev.higgs.lpr;

import android.content.Context;
import android.graphics.*;
import android.view.View;
import dev.higgs.lpr.engine.Plate;
import java.util.*;

final class Finder extends View {
    private final Paint pen=new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float d=getResources().getDisplayMetrics().density;
    private List<Plate> items=Collections.emptyList();
    private int photoW,photoH,selected;
    private boolean guide;
    Finder(Context context){super(context);}
    void live(boolean enabled) {guide=enabled;items=Collections.emptyList();invalidate();}
    void result(int w,int h,List<Plate> plates,int index) {
        guide=false;photoW=w;photoH=h;items=plates;selected=index;invalidate();
    }
    @Override protected void onDraw(Canvas c) {
        int w=getWidth(),h=getHeight();
        if(guide) {
            float a=w*.405f,b=Math.min(a*.40f,h*.23f);
            float cx=w*.5f,cy=h*.5f;
            RectF rect=new RectF(cx-a,cy-b,cx+a,cy+b);
            Path mask=new Path();
            mask.addRect(0,0,w,h,Path.Direction.CW);
            mask.addRoundRect(rect,12*d,12*d,Path.Direction.CCW);
            pen.setColor(0x34000B12);pen.setStyle(Paint.Style.FILL);
            c.drawPath(mask,pen);
            pen.setStrokeCap(Paint.Cap.ROUND);pen.setStyle(Paint.Style.STROKE);
            pen.setStrokeWidth(1*d);pen.setColor(0x70FFFFFF);
            c.drawRoundRect(rect,12*d,12*d,pen);
            pen.setColor(MainActivity.MINT);pen.setStrokeWidth(3*d);
            for(int i=0;i<4;i++) {
                c.save(); c.translate(cx,cy);c.scale((i&1)==0?1:-1,(i&2)==0?1:-1);
                Path corner=new Path();corner.moveTo(-a,-b+24*d);corner.lineTo(-a,-b+12*d);
                corner.quadTo(-a,-b,-a+12*d,-b);corner.lineTo(-a+28*d,-b);
                c.drawPath(corner,pen);c.restore();
            }
        }
        if(items.isEmpty()) return;
        float s=Math.min(w/(float)photoW,h/(float)photoH), dx=(w-photoW*s)/2,dy=(h-photoH*s)/2;
        for(int i=0;i<items.size();i++) {
            float[] q=items.get(i).corners;
            Path outline=new Path();
            float x=dx+s*q[0],y=dy+s*q[1];
            outline.moveTo(x,y);
            for(int k=2;k<8;k+=2)outline.lineTo(dx+s*q[k],dy+s*q[k+1]);
            outline.close();
            int color=i==selected ? MainActivity.MINT : 0xFFE2E9F2;
            pen.setStyle(Paint.Style.STROKE);pen.setStrokeJoin(Paint.Join.ROUND);
            pen.setColor(0xA0001010);pen.setStrokeWidth(4*d);c.drawPath(outline,pen);
            pen.setColor(color);pen.setStrokeWidth(2*d);c.drawPath(outline,pen);
            if(items.size()>1) {
                pen.setStyle(Paint.Style.FILL);
                x=Math.min(w-12*d,Math.max(12*d,x+3*d));
                y=Math.min(h-12*d,Math.max(12*d,y-15*d));
                c.drawCircle(x,y,10*d,pen);pen.setColor(MainActivity.INK);
                pen.setTextSize(12*d);pen.setTextAlign(Paint.Align.CENTER);pen.setFakeBoldText(true);
                c.drawText(String.valueOf(i+1),x,y-(pen.ascent()+pen.descent())*.5f,pen);
            }
        }
    }
}
