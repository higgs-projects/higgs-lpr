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
        return at(fx,fy,0);
    }
    // The detector can skip equal strips above and below the guide without copying the frame.
    int at(float fx, float fy, int inset) {
        fx = Math.min(width-1,Math.max(0,fx));
        int rows=height-2*inset;
        fy = Math.min(rows-1,Math.max(0,fy));
        int x=(int)fx,y=(int)fy, u=(int)((fx-x)*256), v=(int)((fy-y)*256);
        int a=(y+inset)*width+x, b=x+1<width ? a+1 : a, step=y+1<rows ? width : 0;
        int top=mix(data[a],data[b],u), bottom=mix(data[a+step],data[b+step],u);
        return mix(top,bottom,v);
    }
    private static int mix(int a,int b,int t) {
        int rb=(((a&0xff00ff)*(256-t)+(b&0xff00ff)*t+0x800080)>>>8)&0xff00ff;
        int g=(((a&0xff00)*(256-t)+(b&0xff00)*t+0x8000)>>>8)&0xff00;
        return rb|g;
    }
    private static int luma(int rgb) {
        return (77*((rgb>>16)&255)+150*((rgb>>8)&255)+29*(rgb&255)+128)>>8;
    }
    // Measure the plate itself: a bright headlamp can sit right next to a dark plate.
    int plateLuma(float[] q) {
        int sum=0;
        for(int j=0;j<4;j++) {
            float v=(j+.5f)/4;
            float x=q[0]+v*(q[6]-q[0]), y=q[1]+v*(q[7]-q[1]);
            float dx=q[2]+v*(q[4]-q[2])-x, dy=q[3]+v*(q[5]-q[3])-y;
            for(int i=0;i<8;i++) {
                float u=(i+.5f)/8;
                sum+=luma(at(x+dx*u,y+dy*u));
            }
        }
        return sum/32;
    }
    // Compare the last glyph to three middle glyphs under the same colour cast.
    // A colour difference can request a second read, never supply a character.
    boolean redSuffix(float[] q) { return redSuffix(q,Rules.DEFAULT); }
    boolean redSuffix(float[] q, Rules rules) {
        int delta=0;
        for(int j=0;j<4;j++) {
            float v=.2f+j*.2f;
            float x=q[0]+v*(q[6]-q[0]), y=q[1]+v*(q[7]-q[1]);
            float dx=q[2]+v*(q[4]-q[2])-x, dy=q[3]+v*(q[5]-q[3])-y;
            for(int i=0;i<3;i++) {
                float tail=.88f+.03f*i, middle=.44f+.14f*i;
                int a=at(x+tail*dx,y+tail*dy), b=at(x+middle*dx,y+middle*dy);
                delta+=((a>>16)&255)-(a&255)-((b>>16)&255)+(b&255);
            }
        }
        return delta>=12*rules.redDelta;
    }
    // A sparse check keeps ordinary empty preview frames on the 384px path.
    boolean strongGlare() { return strongGlare(Rules.DEFAULT); }
    boolean strongGlare(Rules rules) {
        int count=0, dark=0, bright=0;
        for(int y=0;y<height;y+=16) for(int x=0;x<width;x+=16) {
            int value=luma(data[y*width+x]);
            if(value<rules.darkLuma) dark++;
            if(value>=rules.brightLuma) bright++;
            count++;
        }
        return dark*4>=count && bright*100>=count;
    }
    // Sample just outside both short edges. Only expand toward a distinct light source.
    int glareSide(float[] q) { return glareSide(q,Rules.DEFAULT); }
    int glareSide(float[] q, Rules rules) {
        int left=0,right=0;
        for(int j=0;j<8;j++) {
            float v=(j+.5f)/8;
            float x=q[0]+v*(q[6]-q[0]), y=q[1]+v*(q[7]-q[1]);
            float dx=q[2]+v*(q[4]-q[2])-x, dy=q[3]+v*(q[5]-q[3])-y;
            for(int i=2;i<=4;i++) {
                float u=i/40f;
                left+=luma(at(x-u*dx,y-u*dy));
                right+=luma(at(x+(1+u)*dx,y+(1+u)*dy));
            }
        }
        if(Math.max(left,right)<rules.edgeLuma*24 || Math.abs(left-right)<rules.edgeDelta*24)return 0;
        return left>right ? -1 : 1;
    }

    // Fixed CTC input. Reuse the two integral images between retries on the inference thread.
    static final class PlateContrast {
        private static final int W=168,H=48,N=W*H,STRIDE=W+1;
        private final int[] sums=new int[STRIDE*(H+1)], squares=new int[STRIDE*(H+1)];
        private static int channel(float v) { return (int)((v*.193f+.588f)*255+.5f); }
        void normalize(float[] input) {
            if(input.length!=3*N)throw new IllegalArgumentException("CTC crop size");
            for(int y=0;y<H;y++) {
                int sum=0,sq=0;
                for(int x=0;x<W;x++) {
                    int k=y*W+x;
                    int l=(29*channel(input[k])+150*channel(input[k+N])+77*channel(input[k+2*N])+128)>>8;
                    input[k]=l;
                    sum+=l;
                    sq+=l*l;
                    int a=y*STRIDE+x+1;
                    sums[a+STRIDE]=sum+sums[a];
                    squares[a+STRIDE]=sq+squares[a];
                }
            }
            for(int y=0;y<H;y++)for(int x=0;x<W;x++) {
                int l=Math.max(0,x-15),r=Math.min(W,x+16);
                int t=Math.max(0,y-15),b=Math.min(H,y+16);
                double area=(b-t)*(r-l);
                int tl=t*STRIDE+l,tr=t*STRIDE+r,bl=b*STRIDE+l,br=b*STRIDE+r;
                double mean=(sums[br]-sums[bl]-sums[tr]+sums[tl])/area;
                double second=(squares[br]-squares[bl]-squares[tr]+squares[tl])/area;
                int k=y*W+x;
                int v=(int)(144+53*(input[k]-mean)/Math.sqrt(second-mean*mean+144));
                input[k]=input[k+N]=input[k+2*N]=(Math.min(255,Math.max(0,v))/255f-.588f)/.193f;
            }
        }
    }
    // Contrast recovery for detection only. Never feed this monochrome image to the color head.
    Pixels equalizedHighlights() { return equalizedHighlights(Rules.DEFAULT); }
    Pixels equalizedHighlights(Rules rules) {
        int n=width*height;
        int[] hist=new int[256];
        for(int i=0;i<n;i++) hist[luma(data[i])]++;
        int bright=0;
        for(int i=rules.brightLuma;i<256;i++) bright+=hist[i];
        if(bright*1000L<n) return null;
        int first=0;
        while(hist[first]==0) first++;
        int range=n-hist[first];
        if(range==0) return null;
        int count=0;
        hist[first]=0;
        for(int i=first+1;i<256;i++) {
            count+=hist[i];
            hist[i]=(int)((255L*count+range/2)/range)*0x010101;
        }
        int[] gray=new int[n];
        for(int i=0;i<n;i++) gray[i]=hist[luma(data[i])];
        return new Pixels(gray,width,height);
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
        rectify(quad,twoRows,ctc,outW,outH,input,1);
    }
    void rectify(float[] quad,boolean twoRows,boolean ctc,int outW,int outH,float[] input,int gain) {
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
                value=Math.min(255,value*gain);
                input[k+plane*ch]=ctc ? (value/255f-.588f)/.193f : value/127.5f-1f;
            }
        }
    }
}
