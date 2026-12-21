package dev.higgs.lpr.engine;

/** Android-independent sampling. An input frame is packed 0xAARRGGBB, already upright. */
final class Pixels {
    final int[] data;
    final int width, height;
    Pixels(int[] data, int width, int height) {
        if (width < 2 || height < 2 || (long)width*height > data.length) throw new IllegalArgumentException("Frame size");
        this.data=data; this.width=width; this.height=height;
    }
    // Bilinear sampling with replicated borders and 8-bit interpolation weights.
    int at(float fx, float fy) {
        fx = Math.min(width-1,Math.max(0,fx));
        fy = Math.min(height-1,Math.max(0,fy));
        int x=(int)fx,y=(int)fy, u=(int)((fx-x)*256), v=(int)((fy-y)*256);
        int a=y*width+x, b=x+1<width ? a+1 : a, step=y+1<height ? width : 0;
        int top=mix(data[a],data[b],u), bottom=mix(data[a+step],data[b+step],u);
        return mix(top,bottom,v);
    }
    private static int mix(int a,int b,int t) {
        int rb=(((a&0xff00ff)*(256-t)+(b&0xff00ff)*t+0x800080)>>>8)&0xff00ff;
        int g=(((a&0xff00)*(256-t)+(b&0xff00)*t+0x8000)>>>8)&0xff00;
        return rb|g;
    }
    /** Unit square to arbitrary convex plate quadrilateral, perspective-correct. */
    private static final class Projector {
        final float a,b,c,d,e,f,g,h;
        Projector(float[] p) {
            float dx1=p[2]-p[4], dx2=p[6]-p[4], dy1=p[3]-p[5], dy2=p[7]-p[5];
            float dx3=p[0]-p[2]+p[4]-p[6],dy3=p[1]-p[3]+p[5]-p[7];
            float determinant=dx1*dy2-dx2*dy1;
            g=(dx3*dy2-dx2*dy3)/determinant;
            h=(dx1*dy3-dx3*dy1)/determinant;
            c=p[0]; f=p[1];
            a=p[2]*(1+g)-c; b=p[6]*(1+h)-c;
            d=p[3]*(1+g)-f; e=p[7]*(1+h)-f;
        }
    }
    private static int distance(float[] q,int i,int j) {
        return (int)Math.hypot(q[i]-q[j],q[i+1]-q[j+1]);
    }
    void rectify(float[] quad,boolean twoRows,boolean ctc,int outW,int outH,float[] input) {
        float[] q=quad.clone();
        for(int i=0;i<8;i++) q[i]=(int)q[i];
        if(!PlateEngine.convex(q)) q=quad;
        Projector p=new Projector(q);
        int w=Math.max(2,Math.min(width,Math.max(distance(q,0,2),distance(q,6,4))));
        int h=Math.max(6,Math.min(height,Math.max(distance(q,0,6),distance(q,2,4))));
        int[] flat=new int[w*h];
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            float u=x/(float)(w-1), v=y/(float)(h-1);
            float inv=1/(p.g*u+p.h*v+1);
            flat[y*w+x]=at((p.a*u+p.b*v+p.c)*inv,(p.d*u+p.e*v+p.f)*inv);
        }
        Pixels crop=new Pixels(flat,w,h);
        if(twoRows) {
            int ht=5*h/12, off=h/3, hb=h-off;
            int[] strip=new int[2*w*hb];
            for(int y=0;y<hb;y++) {
                float srcY=Math.min(ht-1,(y+.5f)*ht/hb-.5f);
                for(int x=0;x<w;x++) strip[2*y*w+x]=crop.at(x,srcY);
                System.arraycopy(flat,(y+off)*w,strip,(2*y+1)*w,w);
            }
            crop=new Pixels(strip,2*w,hb);
        }
        int plane=outW*outH;
        for(int j=0;j<outH;j++) for(int i=0;i<outW;i++) {
            int rgb=crop.at((i+.5f)*crop.width/outW-.5f,(j+.5f)*crop.height/outH-.5f);
            int k=j*outW+i;
            for(int ch=0;ch<3;ch++) {
                int value=(rgb>>(ctc ? 8*ch : 16-8*ch))&255;
                input[k+plane*ch]=ctc ? (value/255f-.588f)/.193f : value/127.5f-1f;
            }
        }
    }
}
