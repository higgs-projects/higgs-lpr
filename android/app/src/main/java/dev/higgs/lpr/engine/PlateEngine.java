package dev.higgs.lpr.engine;

import ai.onnxruntime.*;
import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.*;

/** One instance per serial inference worker. No Activity, file path or network dependency. */
public final class PlateEngine implements AutoCloseable {
    public interface Assets { byte[] read(String file) throws IOException; }
    static final String ORIGINAL_LABELS="#京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新学警港澳挂使领民航危0123456789ABCDEFGHJKLMNPQRSTUVWXYZ险品";
    static final String SLOT_LABELS="#京津冀晋蒙辽吉黑沪苏浙皖闽赣鲁豫鄂湘粤桂琼渝川贵云藏陕甘青宁新警学挂港澳使领民航应急临试超农WJIOABCDEFGHKLMNPQRSTUVXYZ0123456789";
    static final String CTC_LABELS="#京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新学警港澳挂使领民航危0123456789ABCDEFGHJKLMNPQRSTUVWXYZ险品应急临试超农IO";
    static final String[] COLORS={"黑牌","蓝牌","绿牌","白牌","黄牌"};
    private final OrtEnvironment env=OrtEnvironment.getEnvironment();
    private final OrtSession pose;
    private final Reader ocr;
    private Reader original;
    private final float[] liveData=new float[3*384*384], photoData=new float[3*640*640];

    public PlateEngine(Assets assets) throws OrtException, IOException {
        List<OrtSession> opened = new ArrayList<>();
        try (OrtSession.SessionOptions opts=new OrtSession.SessionOptions()) {
            opts.setIntraOpNumThreads(2);
            opts.setInterOpNumThreads(1);
            opts.addConfigEntry("session.intra_op.allow_spinning","0");
            opts.addConfigEntry("session.inter_op.allow_spinning","0");
            pose=env.createSession(assets.read("pose26.onnx"),opts); opened.add(pose);
            OrtSession session=env.createSession(assets.read("recog.onnx"),opts);
            opened.add(session);
            ocr=new Reader(session,false);
        } catch (IOException|OrtException|RuntimeException err) {
            for (OrtSession s:opened) s.close();
            throw err;
        }
    }
    @Override public void close() throws OrtException {
        try { pose.close(); } finally {
            try { ocr.session.close(); } finally { if(original!=null)original.session.close(); }
        }
    }

    public List<Plate> scan(int[] argb,int w,int h,boolean quick) throws OrtException {
        return scan(argb,w,h,quick,ocr);
    }
    /** Diagnostic only. Run the unmodified 0.1 reader on the same frame and detector. */
    public List<Plate> originalPhoto(int[] argb,int w,int h,Assets assets) throws OrtException,IOException {
        if(original==null) {
            try(OrtSession.SessionOptions opts=new OrtSession.SessionOptions()) {
                opts.setIntraOpNumThreads(2);
                opts.setInterOpNumThreads(1);
                opts.addConfigEntry("session.intra_op.allow_spinning","0");
                opts.addConfigEntry("session.inter_op.allow_spinning","0");
                OrtSession session=env.createSession(assets.read("recog_cnn_ctc_ref.onnx"),opts);
                try { original=new Reader(session,true); }
                catch (OrtException|RuntimeException e) { session.close(); throw e; }
            }
        }
        return scan(argb,w,h,false,original);
    }
    private List<Plate> scan(int[] argb,int w,int h,boolean quick,Reader ocr) throws OrtException {
        Pixels frame=new Pixels(argb,w,h);
        return recognize(frame,detect(frame,quick),ocr);
    }

    // Identical detector proposals can also be replayed against different readers.
    List<Box> detect(Pixels frame,boolean quick) throws OrtException {
        int w=frame.width,h=frame.height;
        int side=quick ? 384 : 640;

        float scale=side/(float)Math.max(w,h);
        int dw=Math.max(1,Math.round(w*scale)), dh=Math.max(1,Math.round(h*scale));
        int iw=Math.max(96,((dw+31)/32)*32), ih=Math.max(96,((dh+31)/32)*32);
        int plane=iw*ih;
        int left=(iw-dw)/2, top=(ih-dh)/2;
        float[] data=quick ? liveData : photoData;
        Arrays.fill(data,114f/255);
        for(int y=0; y<dh; y++) {
            int k=(y+top)*iw+left;
            float sy=(y+.5f)*h/dh-.5f;
            for(int x=0; x<dw; x++,k++) {
                int rgb=frame.at((x+.5f)*w/dw-.5f,sy);
                data[k]=((rgb>>16)&255)/255f;
                data[k+plane]=((rgb>>8)&255)/255f;
                data[k+plane*2]=(rgb&255)/255f;
            }
        }
        // The fused one-to-one Pose26 head already returns top-k [x1,y1,x2,y2,score,cls,kpts...].
        List<Box> proposals=new ArrayList<>();
        try (OnnxTensor tensor=OnnxTensor.createTensor(env,FloatBuffer.wrap(data,0,plane*3),new long[]{1,3,ih,iw});
             OrtSession.Result result=pose.run(Collections.singletonMap("image",tensor))) {
            OnnxTensor values=(OnnxTensor) result.get(0);
            long[] dimensions=values.getInfo().getShape();
            if (dimensions.length!=3 || dimensions[2]!=14) throw new IllegalStateException("Unexpected YOLO26 output");
            FloatBuffer out=values.getFloatBuffer();
            for(int i=0; i+14<=out.limit(); i+=14) {
                float score=out.get(i+4);
                if (!(score>=.35f)) continue;
                float bw=(out.get(i+2)-out.get(i))/scale, bh=(out.get(i+3)-out.get(i+1))/scale;
                if (bw<16||bh<6) continue;
                float[] quad=new float[8];
                for(int j=0; j<8; j++)
                    quad[j]=(out.get(i+6+j)-(j%2==0?left:top))/scale;
                if(!convex(quad)) continue;
                proposals.add(new Box(quad,score,out.get(i+5)>.5f));
                if(proposals.size()>=(quick?4:12)) break;
            }
        }
        return proposals;
    }

    /** Only the upstream diagnostic reader splits double rows into a strip. */
    private static final class Reader {
        final OrtSession session;
        final long[] shape;
        final int width, height;
        final boolean ctc, reference;
        final float[] crop;
        final String labels;

        Reader(OrtSession session, boolean reference) throws OrtException {
            this.session=session;
            this.reference=reference;
            shape=((TensorInfo)session.getInputInfo().get("image").getInfo()).getShape();
            ctc=Arrays.equals(shape,new long[]{1,3,48,168});
            if (!ctc && (reference || (!Arrays.equals(shape,new long[]{1,3,64,160}) &&
                                      !Arrays.equals(shape,new long[]{1,3,224,224}))))
                throw new IllegalArgumentException("Unsupported recognition input");
            height=(int)shape[2];
            width=(int)shape[3];
            crop=new float[3*height*width];
            labels=reference ? ORIGINAL_LABELS : ctc ? CTC_LABELS : SLOT_LABELS;
        }
    }

    private List<Plate> recognize(Pixels frame,List<Box> proposals,Reader reader) throws OrtException {
        List<Plate> plates=new ArrayList<>();
        for(Box box:proposals) {
            frame.rectify(box.points,reader.reference && box.twoRows,reader.ctc,
                          reader.width,reader.height,reader.crop);
            try(OnnxTensor t=OnnxTensor.createTensor(env,FloatBuffer.wrap(reader.crop),reader.shape);
                OrtSession.Result result=reader.session.run(Collections.singletonMap("image",t))) {
                float[][] logits=((float[][][])result.get("characters").get().getValue())[0];
                float[] colors=((float[][])result.get("colors").get().getValue())[0];
                Plate p=decode(logits,colors,box,reader.labels,reader.ctc);
                if(p.plausible()) plates.add(p);
            }
        }
        plates.sort((a,b)->Float.compare(b.detection*b.mean,a.detection*a.mean));
        return plates;
    }
    static boolean convex(float[] p) {
        for(int j=0;j<8;j+=2){
            int k=(j+2)%8, n=(j+4)%8;
            float cross=(p[k]-p[j])*(p[n+1]-p[k+1])-(p[k+1]-p[j+1])*(p[n]-p[k]);
            if (!(cross>4)) return false;
        }
        return true;
    }
    static final class Box {
        final float score;
        final float[] points;
        final boolean twoRows;
        Box(float[] points,float score,boolean twoRows) {
            this.points=points;this.score=score;this.twoRows=twoRows;
        }
    }
    private static int maxIndex(float[] a){
        int best=0;
        for(int j=1;j<a.length;j++) if(a[j]>a[best]) best=j;
        return best;
    }
    /** CTC collapses adjacent emissions before blank removal. Slots retain every repeated digit. */
    static Plate decode(float[][] logits,float[] colors,Box box,String labels,boolean ctc) {
        if ((ctc ? logits.length!=21 && logits.length!=42 : logits.length!=8) || colors.length!=COLORS.length)
            throw new IllegalArgumentException("Invalid plate output shape");
        StringBuilder text=new StringBuilder(8);
        float weakest=1f,sum=0f;
        int previous=0;
        for(float[] row:logits) {
            if(row.length!=labels.length())
                throw new IllegalArgumentException("Incompatible plate vocabulary");
            int k=maxIndex(row);
            boolean emit=k!=0 && (!ctc || k!=previous);
            previous=k;
            if(!emit) continue;
            text.append(labels.charAt(k));
            double denom=0;
            for(float v:row) denom+=Math.exp(v-row[k]);
            float score=(float)(1.0/denom);
            weakest=Math.min(weakest,score);
            sum+=score;
        }
        return new Plate(text.toString(),COLORS[maxIndex(colors)],box.points,box.score,
                sum/Math.max(1,text.length()),weakest,box.twoRows);
    }
}
