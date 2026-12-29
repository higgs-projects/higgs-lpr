package dev.higgs.lpr.engine;

import java.io.File;
import java.util.Arrays;
import java.util.List;

/** One native engine per serial inference worker. */
public final class PlateEngine implements AutoCloseable {
    static { System.loadLibrary("higgs_lpr"); }
    private final File directory;
    private long handle;
    private String selected;
    private Rules configured;
    public record LiveScan(Plate[] candidates,boolean mismatch,Plate preview) {
        public Plate plate(){return candidates.length==0?null:candidates[0];}
    }

    public PlateEngine(File directory,String file,String alphabet){
        this.directory=directory;
        handle=create(new File(directory,"pose26.onnx").getPath(),path(file),alphabet);
        selected=file;
    }
    private String path(String file){
        if(!file.matches("[A-Za-z0-9_]+\\.onnx"))throw new IllegalArgumentException("Invalid model filename");
        return new File(directory,file).getPath();
    }
    private long engine(){if(handle==0)throw new IllegalStateException("Engine closed");return handle;}
    public void selectRecognitionModel(String file,String alphabet){
        if(file.equals(selected))return;
        select(engine(),path(file),alphabet);
        selected=file;
    }
    public void configure(Rules rules){
        if(rules!=configured){settings(engine(),rules.nativeValues());configured=rules;}
    }
    public List<Plate> scan(int[] pixels,int w,int h,boolean quick){
        return Arrays.asList(photo(engine(),pixels,w,h,quick,false));
    }
    public List<Plate> originalPhoto(int[] pixels,int w,int h){
        return Arrays.asList(photo(engine(),pixels,w,h,false,true));
    }
    public LiveScan scanLive(int[] pixels,int w,int h,long time,boolean hot){return live(engine(),pixels,w,h,time,hot);}
    public boolean hasNewPlate(int[] pixels,int w,int h){return probe(engine(),pixels,w,h);}
    public int hits(){return hits(engine());}
    public boolean onlyVerified(){return verified(engine());}
    public void reset(boolean candidateOnly){reset(engine(),candidateOnly);}
    @Override public void close(){if(handle!=0){destroy(handle);handle=0;}}
    private static native long create(String detector,String model,String alphabet);
    private static native void select(long p,String path,String alphabet);
    private static native void settings(long p,int[] values);
    private static native Plate[] photo(long p,int[] pixels,int w,int h,boolean quick,boolean original);
    private static native LiveScan live(long p,int[] pixels,int w,int h,long time,boolean hot);
    private static native boolean probe(long p,int[] pixels,int w,int h);
    private static native int hits(long p);
    private static native boolean verified(long p);
    private static native void reset(long p,boolean candidateOnly);
    private static native void destroy(long p);
}
