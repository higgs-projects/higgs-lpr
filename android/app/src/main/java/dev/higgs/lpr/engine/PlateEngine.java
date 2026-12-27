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
    private final Assets assets;
    private RecognitionModel ocr;
    private Rules rules = Rules.DEFAULT;
    public void configure(Rules values) { rules = Objects.requireNonNull(values); }
    private String recognitionFile;
    private RecognitionModel original, fallback;
    private boolean originalUnavailable;
    private Pixels.PlateContrast contrast;
    private static final float[] GAMMA=new float[256];
    static {
        for(int i=0;i<256;i++)GAMMA[i]=Math.round(Math.sqrt(i*255.0))/255f;
    }
    private float[] detectorInput=new float[0];

    public PlateEngine(Assets assets) throws OrtException, IOException {
        this(assets,"recog.onnx",null);
    }
    public PlateEngine(Assets assets,String file,String alphabet) throws OrtException, IOException {
        this.assets=assets;
        pose=open("pose26.onnx");
        try { selectRecognitionModel(file,alphabet); }
        catch (IOException|OrtException|RuntimeException|Error e) { pose.close(); throw e; }
    }
    private OrtSession open(String file) throws OrtException, IOException {
        try (OrtSession.SessionOptions opts=new OrtSession.SessionOptions()) {
            opts.setIntraOpNumThreads(2);
            opts.setInterOpNumThreads(1);
            opts.addConfigEntry("session.intra_op.allow_spinning","0");
            opts.addConfigEntry("session.inter_op.allow_spinning","0");
            return env.createSession(assets.read(file),opts);
        }
    }
    private RecognitionModel loadRecognitionModel(String file,String alphabet) throws OrtException, IOException {
        OrtSession session=open(file);
        try {
            RecognitionModel recognizer=new RecognitionModel(session);
            if(alphabet!=null&&!alphabet.equals(recognizer.labels))
                throw new IllegalArgumentException("Incompatible recognition alphabet");
            return recognizer;
        } catch(OrtException|RuntimeException|Error e) { session.close(); throw e; }
    }
    /** Validate the replacement before retiring the previous recognizer. Keep the detector warm. */
    public void selectRecognitionModel(String file,String alphabet) throws OrtException, IOException {
        if(file.equals(recognitionFile))return;
        RecognitionModel previous=ocr;
        if(original!=null && file.equals("recog_cnn_ctc_ref.onnx") &&
                (alphabet==null || alphabet.equals(ORIGINAL_LABELS))) {
            ocr=original;
            original=null;
        } else ocr=loadRecognitionModel(file,alphabet);
        recognitionFile=file;
        if(previous!=null)previous.session.close();
    }
    @Override public void close() throws OrtException {
        try (OrtSession detector=pose; OrtSession main=ocr.session;
             OrtSession reference=original==null ? null : original.session;
             OrtSession assist=fallback==null ? null : fallback.session) { /* close all sessions */ }
    }

    public List<Plate> scan(int[] argb,int w,int h,boolean quick) throws OrtException {
        return scan(argb,w,h,quick,ocr);
    }
    public record LiveScan(Plate plate,boolean mismatch,Plate preview) {}

    /** Moving frames only stop the zoom. They never vote for a number. */
    public boolean hasNewPlate(int[] argb,int w,int h,Stability stable) throws OrtException {
        Pixels frame=new Pixels(argb,w,h);
        List<Box> boxes=detect(frame,384,4);
        distinctBoxes(boxes,rules.minDetection);
        if(boxes.size()>stable.confirmedCount())return true;
        // Ambiguous count: compare at most two crops without retries.
        for(int i=0;i<Math.min(2,boxes.size());i++)
            if(stable.newReading(read(frame,boxes.get(i),ocr,0,1)))return true;
        return false;
    }

    static void distinctBoxes(List<Box> boxes,float threshold){
        int kept=0;
        for(Box box:boxes){
            if(box.score<threshold)continue;
            int i=0;
            while(i<kept&&!Plate.sameLocation(boxes.get(i).points,box.points))i++;
            if(i==kept)boxes.set(kept++,box);
        }
        while(boxes.size()>kept)boxes.remove(boxes.size()-1);
    }

    public LiveScan scanLive(int[] argb,int w,int h,Stability stable,long time) throws OrtException {
        return scanLive(argb,w,h,stable,time,false);
    }

    public LiveScan scanLive(int[] argb,int w,int h,Stability stable,long time,boolean hot) throws OrtException {
        Pixels frame=new Pixels(argb,w,h);
        Recovery budget=new Recovery(!hot && frame.strongGlare(rules),hot ? 0 : 1);
        List<Plate> fast=recognize(frame,detect(frame,384,4),ocr,false,budget,true);
        boolean gamma=rules.glareScan && fast.isEmpty() && budget.night && stable.tryGlare(time);
        if(gamma)fast=gammaScan(frame,ocr,budget,4);
        int verifySide=0;
        if(rules.hdScan && !hot && !gamma && fast.stream().noneMatch(p->stable.canTrack(p,w,h)) && stable.tryCenter(time)) {
            fast.addAll(recognize(frame,detect(frame,512,4,h/4),ocr,false,budget));
            verifySide=768;
            if(fast.stream().noneMatch(p->stable.canTrack(p,w,h)) && stable.tryDetail(time)) {
                fast.addAll(recognize(frame,detect(frame,768,4,h/4),ocr,false,budget));
                verifySide=960;
            }
        }
        // Multiple detector passes on one source frame count as one observation.
        int match=stable.update(fast,w,h,time,hot || !rules.hdScan || verifySide==960);
        if(match<0){
            Plate preview=fast.isEmpty()?budget.preview():fast.get(0);
            if(preview!=null&&preview.stableCandidate()&&(rules.policeLive||preview.common()))preview=null;
            return new LiveScan(null,false,preview);
        }
        Plate target=fast.get(match);
        List<Plate> full;
        Recovery verify=new Recovery(budget.night,hot ? 0 : 1);
        if(hot)full=recognize(frame,detect(frame,640,12),ocr,false,verify);
        else if(verifySide!=0)full=recognize(frame,detect(frame,verifySide,12,h/4),ocr,false,verify);
        else if(budget.night) {
            // Verify against the original first. Never repeat the same Gamma inference.
            full=recognize(frame,detect(frame,640,12),ocr,false,verify);
            if(rules.glareScan && full.isEmpty() && !gamma)full=gammaScan(frame,ocr,verify,12);
        } else full=scan(frame,false,ocr,verify);
        for(Plate p:full) {
            if(p.stableCandidate() && p.number.equals(target.number) &&
                    Math.hypot((p.centerX()-target.centerX())/w,(p.centerY()-target.centerY())/h)<.1) {
                // A verified plate can disappear temporarily as it shrinks on the way to 1×.
                stable.confirm(p.number,time+8000);
                return new LiveScan(p,false,null);
            }
        }
        stable.resetCandidate();
        return new LiveScan(null,true,full.isEmpty()?verify.preview():full.get(0));
    }
    /** Optional comparison shortcut. Reuse the same photo pipeline as the model picker. */
    public List<Plate> originalPhoto(int[] argb,int w,int h) throws OrtException,IOException {
        if(ocr.splitRows)return scan(argb,w,h,false,ocr);
        if(original==null)original=loadRecognitionModel("recog_cnn_ctc_ref.onnx",ORIGINAL_LABELS);
        return scan(argb,w,h,false,original);
    }
    private List<Plate> scan(int[] argb,int w,int h,boolean quick,RecognitionModel ocr) throws OrtException {
        Pixels frame=new Pixels(argb,w,h);
        Recovery budget=new Recovery(frame.strongGlare(rules),quick ? 1 : 3);
        List<Plate> valid=scan(frame,quick,ocr,budget);
        if(!quick)budget.appendDiagnostics(valid);
        return valid;
    }
    private List<Plate> scan(Pixels frame,boolean quick,RecognitionModel ocr,Recovery budget) throws OrtException {
        int limit=quick ? 4 : 12;
        List<Plate> results=recognize(frame,detect(frame,quick ? 384 : 640,limit),ocr,false,budget,quick);
        if(!results.isEmpty())return results;
        if(rules.glareScan && budget.night)results=gammaScan(frame,ocr,budget,limit);
        if(quick || !results.isEmpty())return results;
        results=recognize(frame,detect(frame,960,limit),ocr,true,budget);
        if(!results.isEmpty())return results;
        if(!rules.glareScan)return results;
        Pixels equalized=frame.equalizedHighlights(rules);
        if(equalized==null)return results;
        budget.equalized=true;
        return recognize(frame,detect(equalized,960,limit),ocr,true,budget);
    }
    private List<Plate> gammaScan(Pixels frame,RecognitionModel model,Recovery budget,int limit) throws OrtException {
        return recognize(frame,detect(frame,640,limit,0,true),model,false,budget);
    }
    private List<Box> detect(Pixels frame,int side,int limit) throws OrtException {
        return detect(frame,side,limit,0,false);
    }
    private List<Box> detect(Pixels frame,int side,int limit,int inset) throws OrtException {
        return detect(frame,side,limit,inset,false);
    }
    private List<Box> detect(Pixels frame,int side,int limit,int inset,boolean gamma) throws OrtException {
        int w=frame.width,h=frame.height-2*inset;

        float scale=side/(float)Math.max(w,h);
        int dw=Math.max(1,Math.round(w*scale)), dh=Math.max(1,Math.round(h*scale));
        int iw=Math.max(96,((dw+31)/32)*32), ih=Math.max(96,((dh+31)/32)*32);
        int plane=iw*ih;
        int left=(iw-dw)/2, top=(ih-dh)/2;
        if(detectorInput.length<3*plane) detectorInput=new float[3*plane];
        float[] data=detectorInput;
        Arrays.fill(data,0,3*plane,114f/255);
        for(int y=0; y<dh; y++) {
            int k=(y+top)*iw+left;
            float sy=(y+.5f)*h/dh-.5f;
            for(int x=0; x<dw; x++,k++) {
                int rgb=frame.at((x+.5f)*w/dw-.5f,sy,inset);
                int r=(rgb>>16)&255,g=(rgb>>8)&255,b=rgb&255;
                data[k]=gamma ? GAMMA[r] : r/255f;
                data[k+plane]=gamma ? GAMMA[g] : g/255f;
                data[k+plane*2]=gamma ? GAMMA[b] : b/255f;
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
                    quad[j]=(out.get(i+6+j)-(j%2==0?left:top))/scale+(j%2==0?0:inset);
                if(!convex(quad)) continue;
                proposals.add(new Box(quad,score,out.get(i+5)>.5f));
                if(proposals.size()>=limit) break;
            }
        }
        return proposals;
    }

    /** Derive the recognizer contract from the graph before replacing the active session. */
    private static final class RecognitionModel {
        final OrtSession session;
        final long[] shape;
        final int width, height;
        final boolean ctc, cnnCTC, splitRows, numberOnly;
        final float[] crop;
        final String labels, input, characters;

        RecognitionModel(OrtSession session) throws OrtException {
            this.session=session;
            Map<String,NodeInfo> inputs=session.getInputInfo(), outputs=session.getOutputInfo();
            numberOnly=outputs.size()==1 && outputs.containsKey("logits");
            input=numberOnly ? "images" : "image";
            characters=numberOnly ? "logits" : "characters";
            if(inputs.size()!=1 || !inputs.containsKey(input) || !outputs.containsKey(characters) ||
                    (!numberOnly && (outputs.size()!=2 || !outputs.containsKey("colors") ||
                     !Arrays.equals(((TensorInfo)outputs.get("colors").getInfo()).getShape(),new long[]{1,5}))))
                throw new IllegalArgumentException("Invalid recognition interface");
            shape=((TensorInfo)inputs.get(input).getInfo()).getShape();
            ctc=Arrays.equals(shape,new long[]{1,3,48,168});
            if(!Arrays.equals(shape,new long[]{1,3,64,160}) &&
                    (numberOnly || (!ctc && !Arrays.equals(shape,new long[]{1,3,224,224}))))
                throw new IllegalArgumentException("Unsupported recognition input");
            long[] logits=((TensorInfo)outputs.get(characters).getInfo()).getShape();
            cnnCTC=ctc && logits.length==3 && logits[1]==21;
            splitRows=ctc && Arrays.equals(logits,new long[]{1,21,ORIGINAL_LABELS.length()});
            labels=splitRows ? ORIGINAL_LABELS : ctc ? CTC_LABELS : SLOT_LABELS;
            if(logits.length!=3 || logits[0]!=1 || logits[2]!=labels.length() ||
                    (ctc ? (logits[1]!=21 && logits[1]!=42) : logits[1]!=8))
                throw new IllegalArgumentException("Incompatible recognition output");
            height=(int)shape[2];
            width=(int)shape[3];
            crop=new float[3*height*width];
        }
    }

    private Plate read(Pixels frame,Box box,RecognitionModel recognizer,float margin,int gain) throws OrtException {
        return read(frame,box,recognizer,margin,gain,false);
    }
    private Plate read(Pixels frame,Box box,RecognitionModel recognizer,float margin,int gain,boolean normalize) throws OrtException {
        frame.rectify(box.crop(margin),recognizer.splitRows && box.twoRows,recognizer.ctc,
                      recognizer.width,recognizer.height,recognizer.crop,gain);
        if(normalize) {
            if(contrast==null)contrast=new Pixels.PlateContrast();
            contrast.normalize(recognizer.crop);
        }
        try(OnnxTensor t=OnnxTensor.createTensor(env,FloatBuffer.wrap(recognizer.crop),recognizer.shape);
            OrtSession.Result result=recognizer.session.run(Collections.singletonMap(recognizer.input,t))) {
            float[][] logits=((float[][][])result.get(recognizer.characters).get().getValue())[0];
            float[] colors=recognizer.numberOnly ? null : ((float[][])result.get("colors").get().getValue())[0];
            return decode(logits,colors,box,recognizer.labels,recognizer.ctc,rules);
        }
    }
    // Bound the number of OCR retries across all scales of this frame.
    static final class Recovery {
        final List<Plate> rejected=new ArrayList<>(), formatAttempts=new ArrayList<>();
        void reject(Plate p) {
            for(int i=0;i<rejected.size();i++){
                Plate old=rejected.get(i);
                if(!old.sameLocation(p))continue;
                if((old.number.isEmpty() && !p.number.isEmpty()) ||
                        (old.number.isEmpty()==p.number.isEmpty() &&
                         p.detection*(p.number.isEmpty()?1:p.mean)>old.detection*(old.number.isEmpty()?1:old.mean)))
                    rejected.set(i,p);
                return;
            }
            rejected.add(p);
        }
        void appendDiagnostics(List<Plate> valid){
            for(Plate p:rejected)if(valid.size()<12 && valid.stream().noneMatch(p::sameLocation))valid.add(p);
        }
        Plate preview(){
            return rejected.isEmpty()?null:rejected.get(0);
        }
        final boolean night;
        int remaining,referenceLeft;
        boolean equalized;
        Recovery(boolean night,int remaining) { this.night=night; this.remaining=referenceLeft=remaining; }
    }
    // Reference retries share one full-colour crop per attempt and one 78-symbol session.
    private Plate tryReference(Pixels frame,Box box,RecognitionModel model,Plate candidate,
                               Recovery budget,boolean quick) throws OrtException {
        if(budget.referenceLeft==0)return null;
        Plate.Fallback reason=candidate.referenceRetry();
        if(reason==Plate.Fallback.NONE && !box.twoRows && candidate.number.length()==7 &&
                (candidate.color.isEmpty() || candidate.color.equals("白牌")) &&
                candidate.stableCandidate() && candidate.common() && frame.redSuffix(box.points,rules))
            reason=Plate.Fallback.POLICE;
        if(reason==Plate.Fallback.NONE || (reason==Plate.Fallback.POLICE && !rules.policeRetry) ||
                (reason==Plate.Fallback.SINGLE_ROW && !rules.singleRow))return null;
        if(reason==Plate.Fallback.FORMAT){
            if(model.splitRows || budget.formatAttempts.stream().anyMatch(candidate::sameLocation))return null;
            budget.formatAttempts.add(candidate);
        }
        if(model.splitRows && reason==Plate.Fallback.POLICE && !quick)return null;
        if(!model.splitRows && original==null) {
            if(originalUnavailable)return null;
            try { original=loadRecognitionModel("recog_cnn_ctc_ref.onnx",ORIGINAL_LABELS); }
            catch(IOException missing) { originalUnavailable=true; return null; }
        }
        budget.referenceLeft--;
        float margin=rules.expand && quick && reason==Plate.Fallback.POLICE ? rules.quickMargin : 0f;
        Box whole=reason==Plate.Fallback.FORMAT ? box : new Box(box.points,box.score,false);
        Plate other=read(frame,whole,model.splitRows ? model : original,margin,1);
        if(candidate.mean>=rules.stableMean && candidate.weakest>=rules.stableWeak && candidate.plausible() &&
                (other.mean<rules.overrideMean || other.weakest<rules.overrideWeak))return null;
        return other.asReferenceFallback(reason);
    }
    private Plate recover(Pixels frame,Box box,RecognitionModel model,Plate candidate,Recovery budget) throws OrtException {
        if(!rules.glareCTC || budget.remaining==0 || box.twoRows || box.score<rules.stableDetection)return candidate;
        boolean stable=candidate.stableCandidate();
        if(stable && !budget.night)return candidate;
        if(candidate.plausible() && !candidate.common())return candidate;
        int side=frame.glareSide(box.points,rules);
        if(stable && (!rules.expand || side==0))return candidate;
        boolean washedOut=budget.equalized && frame.plateLuma(box.points)>=rules.washedLuma;
        if(side==0 && !budget.night && !washedOut)return candidate;
        budget.remaining--;
        if(!model.cnnCTC && fallback==null) {
            try { fallback=loadRecognitionModel("recog_cnn_ctc.onnx",CTC_LABELS); }
            catch(IOException missing) { return candidate; }
        }
        RecognitionModel ctc=model.cnnCTC ? model : fallback;
        Box crop=rules.expand ? box.expand(side,rules.margin) : box;
        Plate color=model.cnnCTC && side==0 ? candidate : read(frame,crop,ctc,0,1);
        Plate result=side!=0 || !color.stableCandidate() ? read(frame,crop,ctc,0,1,true) : color;
        if(!result.stableCandidate() || !result.common())return candidate;
        if(stable) {
            if(candidate.number.equals(result.number))return candidate;
            // A clipped edge can yield a confident wrong number. Require agreement at two margins.
            Plate check=read(frame,box.expand(side,rules.checkMargin),ctc,0,1,true);
            if(!check.stableCandidate() || !check.number.equals(result.number))return candidate;
        }
        return result.asCtcFallback(color.color,box.points);
    }
    private List<Plate> recognize(Pixels frame,List<Box> proposals,RecognitionModel recognizer,boolean retry,Recovery budget) throws OrtException {
        return recognize(frame,proposals,recognizer,retry,budget,false);
    }
    private List<Plate> recognize(Pixels frame,List<Box> proposals,RecognitionModel recognizer,boolean retry,
                                  Recovery budget,boolean quick) throws OrtException {
        List<Plate> plates=new ArrayList<>();
        for(Box box:proposals) {
            if(box.score<rules.minDetection){
                budget.reject(new Plate("","",box.points,box.score,0,0,box.twoRows,Plate.Fallback.NONE,rules));
                continue;
            }
            boolean dim=box.score>=rules.stableDetection && !box.twoRows && frame.plateLuma(box.points)<rules.dimLuma;
            float margin=!rules.expand ? 0 : dim ? rules.margin : retry && !box.twoRows ? rules.retryMargin : 0f;
            Plate p=read(frame,box,recognizer,margin,rules.dimBoost && dim ? 3 : 1);
            if(margin>0 && !p.plausible()){
                budget.reject(p);
                p=read(frame,box,recognizer,0,1);
            }
            Plate alternative=tryReference(frame,box,recognizer,p,budget,quick);
            p=alternative!=null ? alternative : recover(frame,box,recognizer,p,budget);
            if(p.plausible())plates.add(p); else budget.reject(p);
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
        Box expand(int side,float margin) {
            return new Box(crop(side<0 ? margin : 0f,side>0 ? margin : 0f),score,twoRows);
        }
        // Extend along the top and bottom edges. Keep the original quad for the overlay.
        float[] crop(float margin) {
            return crop(margin,0);
        }
        float[] crop(float margin,float right) {
            if((margin==0 && right==0) || twoRows) return points;
            float[] q=points.clone();
            for(int i=0;i<2;i++) {
                q[i]+=margin*(points[i]-points[i+2]);
                q[i+6]+=margin*(points[i+6]-points[i+4]);
                q[i+2]+=right*(points[i+2]-points[i]);
                q[i+4]+=right*(points[i+4]-points[i+6]);
            }
            return convex(q) ? q : points;
        }
    }
    private static int maxIndex(float[] a){
        int best=0;
        for(int j=1;j<a.length;j++) if(a[j]>a[best]) best=j;
        return best;
    }
    /** CTC collapses adjacent emissions before blank removal. Slots retain every repeated digit. */
    static Plate decode(float[][] logits,float[] colors,Box box,String labels,boolean ctc) {
        return decode(logits,colors,box,labels,ctc,Rules.DEFAULT);
    }
    static Plate decode(float[][] logits,float[] colors,Box box,String labels,boolean ctc,Rules rules) {
        if ((ctc ? logits.length!=21 && logits.length!=42 : logits.length!=8) ||
                (colors==null ? ctc : colors.length!=COLORS.length))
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
        return new Plate(text.toString(),colors==null ? "" : COLORS[maxIndex(colors)],box.points,box.score,
                sum/Math.max(1,text.length()),weakest,box.twoRows,Plate.Fallback.NONE,rules,ctc && ORIGINAL_LABELS.equals(labels));
    }
}
