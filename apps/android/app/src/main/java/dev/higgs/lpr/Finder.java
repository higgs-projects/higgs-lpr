package dev.higgs.lpr;

import android.content.Context;
import android.graphics.*;
import android.view.GestureDetector;
import android.view.MotionEvent;
import android.view.ScaleGestureDetector;
import android.view.View;
import dev.higgs.lpr.engine.Plate;
import java.util.*;

final class Finder extends View {
    private final Paint pen=new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float d=getResources().getDisplayMetrics().density;
    private List<Plate> items=Collections.emptyList();
    private final PhotoViewport viewport=new PhotoViewport();
    private final RectF bounds=new RectF();
    private final Paint bitmapPaint=new Paint(Paint.FILTER_BITMAP_FLAG);
    private final GestureDetector gestures;
    private final ScaleGestureDetector pinch;
    interface PageSwipe {
        void drag(float distance);
        void release(int direction);
    }
    private PageSwipe pageSwipe;
    private boolean canPage;
    private float downX,downY;
    void onPageSwipe(PageSwipe action){pageSwipe=action;}
    private Bitmap photo;
    private int selected;
    private boolean guide;
    Finder(Context context) {
        super(context);
        pinch=new ScaleGestureDetector(context,new ScaleGestureDetector.SimpleOnScaleGestureListener() {
            private float x,y,initialZoom;
            @Override public boolean onScaleBegin(ScaleGestureDetector detector) {
                initialZoom=viewport.zoom();
                x=detector.getFocusX();y=detector.getFocusY();
                return true;
            }
            @Override public boolean onScale(ScaleGestureDetector detector) {
                float nextX=detector.getFocusX(),nextY=detector.getFocusY();
                viewport.pinch(detector.getScaleFactor(),x,y,nextX,nextY);
                x=nextX;y=nextY;
                invalidate();
                return true;
            }
            @Override public void onScaleEnd(ScaleGestureDetector detector) {
                viewport.finishPinch(initialZoom);
                invalidate();
            }
        });
        pinch.setQuickScaleEnabled(false);
        gestures=new GestureDetector(context,new GestureDetector.SimpleOnGestureListener() {
            @Override public boolean onDown(MotionEvent event) {return true;}
            @Override public boolean onScroll(MotionEvent start,MotionEvent event,float dx,float dy) {
                if(event.getPointerCount()==1 && !pinch.isInProgress()) {
                    viewport.pan(-dx,-dy);
                    invalidate();
                }
                return true;
            }
            @Override public boolean onDoubleTap(MotionEvent event) {
                viewport.toggle(event.getX(),event.getY());
                invalidate();
                return true;
            }
        });
        gestures.setIsLongpressEnabled(false);
    }
    @Override public boolean onTouchEvent(MotionEvent event) {
        if(photo==null && pageSwipe==null)return false; // Let CameraX handle tap-to-focus in live mode.
        int action=event.getActionMasked();
        if(action==MotionEvent.ACTION_DOWN){
            downX=event.getRawX();downY=event.getRawY();
            canPage=pageSwipe!=null && viewport.zoom()==1;
        } else if(canPage && (event.getPointerCount()>1 || action==MotionEvent.ACTION_CANCEL)){
            canPage=false;
            pageSwipe.release(0);
        }
        pinch.onTouchEvent(event);
        if(photo!=null)gestures.onTouchEvent(event);
        if(canPage && viewport.zoom()==1){
            float dx=event.getRawX()-downX,dy=event.getRawY()-downY;
            boolean horizontal=Math.abs(dx)>1.5f*Math.abs(dy);
            if(action==MotionEvent.ACTION_MOVE)pageSwipe.drag(horizontal?dx:0);
            if(action==MotionEvent.ACTION_UP)pageSwipe.release(horizontal && Math.abs(dx)>=48*d?(dx<0?1:-1):0);
        }
        return true;
    }
    @Override public boolean performClick() {
        if(photo==null)return super.performClick();
        super.performClick();
        viewport.toggle(getWidth()/2f,getHeight()/2f);
        invalidate();
        return true;
    }
    @Override protected void onSizeChanged(int w,int h,int oldW,int oldH) {
        viewport.resize(w,h);
    }
    void live(boolean enabled) {
        guide=enabled;photo=null;items=Collections.emptyList();
        setClickable(false);setContentDescription(null);
        invalidate();
    }
    void result(Bitmap bitmap,List<Plate> plates,int index) {
        if(photo!=bitmap) {
            photo=bitmap;
            viewport.setPhoto(photo.getWidth(),photo.getHeight());
            setClickable(true);setContentDescription("识别照片，放大或还原");
        } else if(items==plates && selected!=index && !plates.isEmpty()) {
            float[] q=plates.get(index).corners;
            viewport.reveal((q[0]+q[2]+q[4]+q[6])/4,(q[1]+q[3]+q[5]+q[7])/4);
        }
        guide=false;items=plates;selected=index;invalidate();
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
        if(photo==null)return;
        bounds.set(viewport.x(0),viewport.y(0),viewport.x(photo.getWidth()),viewport.y(photo.getHeight()));
        c.drawBitmap(photo,null,bounds,bitmapPaint);
        for(int i=0;i<items.size();i++) {
            float[] q=items.get(i).corners;
            Path outline=new Path();
            float x=viewport.x(q[0]),y=viewport.y(q[1]);
            outline.moveTo(x,y);
            for(int k=2;k<8;k+=2)outline.lineTo(viewport.x(q[k]),viewport.y(q[k+1]));
            outline.close();
            outline.computeBounds(bounds,true);
            if(!bounds.intersects(0,0,w,h))continue;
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
