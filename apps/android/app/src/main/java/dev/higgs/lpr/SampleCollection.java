package dev.higgs.lpr;

import android.content.ContentResolver;
import android.graphics.Bitmap;
import android.provider.DocumentsContract;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import android.net.Uri;
import android.os.Handler;
import android.os.Looper;
import android.widget.Toast;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import dev.higgs.lpr.engine.Plate;
import org.json.*;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;

/** Access the private collection independently from the rotating history database. */
final class SampleCollection {
    private static final Executor IO=Executors.newSingleThreadExecutor();
    private final Handler main=new Handler(Looper.getMainLooper());
    private final MainActivity host;
    private final File root;
    private final Set<String> seen=new HashSet<>();
    private final ActivityResultLauncher<Uri> folderPicker;
    private SampleExports exports;
    private Set<String> saved=Collections.emptySet();
    boolean busy;
    String progress="";
    private List<JSONObject> pending;
    final List<JSONObject> items=new ArrayList<>();
    Runnable changed=()->{};
    boolean continuous;

    SampleCollection(MainActivity activity){
        host=activity;
        continuous=host.getPreferences(android.content.Context.MODE_PRIVATE).getBoolean("autoCollect",true);
        root=new File(host.getNoBackupFilesDir(),"FieldSamples");
        folderPicker=host.registerForActivityResult(new ActivityResultContracts.OpenDocumentTree(),this::export);
        enqueue(()->{
            if(!root.isDirectory()&&!root.mkdirs())throw new IOException("无法创建采集目录");
            List<JSONObject> loaded=new ArrayList<>();
            File[] files=root.listFiles((dir,name)->name.endsWith(".json"));
            if(files==null)throw new IOException("无法打开采集目录");
            for(File file:files){
                JSONObject row=new JSONObject(new String(Files.readAllBytes(file.toPath()),StandardCharsets.UTF_8));
                if(!file.getName().equals(UUID.fromString(row.getString("id"))+".json"))throw new IOException("采集记录不完整");
                loaded.add(row);
            }
            loaded.sort((a,b)->Long.compare(b.optLong("capturedAt"),a.optLong("capturedAt")));
            SampleExports journal=new SampleExports(root);
            main.post(()->{exports=journal;saved=journal.ids();items.addAll(loaded);refresh();});
        });
    }

    private interface Operation { void run() throws Exception; }
    private void enqueue(Operation op){
        IO.execute(()->{
            try { op.run(); }
            catch(Exception | OutOfMemoryError error){
                main.post(()->{setContinuous(false);notice("采集操作失败，请检查文件和剩余空间");});
            }
        });
    }
    void setContinuous(boolean enabled){
        continuous=enabled;
        host.getPreferences(android.content.Context.MODE_PRIVATE).edit().putBoolean("autoCollect",enabled).apply();
        if(!enabled)resetSession();
        refresh();
    }
    private void refresh(){
        if(host.isDestroyed())return;
        changed.run();
        host.collectionStatus();
    }
    private void notice(String message){Toast.makeText(host.getApplicationContext(),message,Toast.LENGTH_SHORT).show();}

    void resetSession(){seen.clear();}

    String photo(Bitmap image,List<Plate> plates,String source,Recognizer model){
        Plate plate=plates.isEmpty()?null:plates.get(0);
        if(!continuous)return null;
        return save(image,plate,source,model.name(),model.weights(),plate==null?"":plate.number,null,false,true,plates);
    }
    void live(Bitmap image,List<Plate> plates,Recognizer model){
        Plate plate=plates.get(0);
        if(!continuous||!plate.plausible()||!seen.add(plate.number))return;
        // ScanHistory owns and recycles the original live frame.
        try {
            Bitmap copy=image.copy(Bitmap.Config.ARGB_8888,false);
            if(copy==null)throw new IllegalStateException();
            save(copy,plate,ScanHistory.LIVE,model.name(),model.weights(),plate.number,null,true,true,plates);
        }catch(OutOfMemoryError|IllegalStateException error){setContinuous(false);notice("空间不足，自动采集已停止");}
    }
    String collect(Bitmap image,Plate plate,String source,String model,String weights,String number,
                   ScanHistory.Entry history){
        return collect(image,plate,source,model,weights,number,history,Collections.emptyList());
    }
    String collect(Bitmap image,Plate plate,String source,String model,String weights,String number,
                   ScanHistory.Entry history,List<Plate> plates){
        return save(image,plate,source,model,weights,number,history,false,false,plates);
    }
    private String save(Bitmap image,Plate plate,String source,String model,String weights,String number,
                        ScanHistory.Entry history,boolean live,boolean quiet,List<Plate> plates){
        long time=history==null?System.currentTimeMillis():history.time;
        String id=UUID.randomUUID().toString();
        enqueue(()->{
            int w=image.getWidth(),h=image.getHeight();
            ByteArrayOutputStream out=new ByteArrayOutputStream();
            try{
                if(!image.compress(Bitmap.CompressFormat.JPEG,95,out))throw new IOException();
            }finally{if(live)image.recycle();}
            byte[] data=out.toByteArray();
            JSONArray points=corners(plate,w,h);
            String prediction=plate==null?"":plate.rawNumber;
            String color=plate==null?"":plate.color;
            boolean doubleRow=plate!=null&&plate.doubleRow, fallback=plate!=null&&plate.ctcFallback;
            if(history!=null){
                prediction=history.raw;
                color=history.color;
                doubleRow=history.doubleRow;
                fallback=history.fallback;
            }
            JSONObject row=new JSONObject().put("id",id).put("platform","android")
                .put("source",source).put("model",model).put("weights",weights).put("capturedAt",time)
                .put("history",history!=null).put("fallback",fallback).put("predicted",prediction)
                .put("number",number).put("color",color.isEmpty()?"":color.substring(0,1))
                .put("doubleRow",doubleRow).put("corners",points).put("width",w).put("height",h)
                .put("sha256",CaptureArchive.digest(data));
            if(history!=null)row.put("problem",history.problem);
            else if(plate==null)row.put("problem","未定位到车牌");
            else if(!plate.plausible())row.put("problem",plate.status());
            JSONArray extras=new JSONArray();
            for(Plate other:plates){
                if(other==plate)continue;
                JSONObject candidate=new JSONObject().put("predicted",other.rawNumber).put("number",other.number)
                    .put("color",other.color.isEmpty()?"":other.color.substring(0,1))
                    .put("doubleRow",other.doubleRow).put("fallback",other.ctcFallback).put("corners",corners(other,w,h));
                if(!other.plausible())candidate.put("problem",other.status());
                extras.put(candidate);
            }
            if(extras.length()>0)row.put("additionalPlates",extras);
            File jpeg=new File(root,id+".jpg"), temp=new File(root,id+".part");
            try{
                Files.write(jpeg.toPath(),data);
                Files.write(temp.toPath(),row.toString().getBytes(StandardCharsets.UTF_8));
                Files.move(temp.toPath(),new File(root,id+".json").toPath());
            }catch(IOException error){
                Files.deleteIfExists(jpeg.toPath());
                Files.deleteIfExists(temp.toPath());
                throw error;
            }
            main.post(()->{items.add(0,row);refresh();if(!quiet)notice("已加入采集，等待 Mac 复核");});
        });
        return id;
    }
    private static JSONArray corners(Plate plate,int w,int h) throws JSONException{
        JSONArray points=new JSONArray();
        if(plate!=null)for(int i=0;i<8;i+=2){
            points.put(new JSONArray().put(clamp(plate.corners[i]/w)).put(clamp(plate.corners[i+1]/h)));
        }
        return points;
    }
    private static double clamp(float v){return Math.max(0,Math.min(1,v));}

    static boolean containsNumber(JSONObject row,String number){
        if(number.equals(row.optString("number")))return true;
        JSONArray others=row.optJSONArray("additionalPlates");
        if(others!=null)for(int i=0;i<others.length();i++){
            JSONObject p=others.optJSONObject(i);
            if(p!=null && number.equals(p.optString("number")))return true;
        }
        return false;
    }

    boolean exported(JSONObject row){return saved.contains(row.optString("id"));}
    int exportedCount(){
        int count=0;
        for(JSONObject row:items)if(exported(row))count++;
        return count;
    }

    void cleanExported(){
        List<JSONObject> rows=new ArrayList<>();
        for(JSONObject row:items)if(exported(row))rows.add(row);
        remove(rows);
    }

    void remove(List<JSONObject> rows){
        if(busy||rows.isEmpty())return;
        busy=true;
        progress="正在清理…";
        refresh();
        enqueue(()->{
            Set<String> removed=new HashSet<>();
            try {
                for(JSONObject row:rows){
                    String id=row.getString("id");
                    Files.deleteIfExists(new File(root,id+".jpg").toPath());
                    Files.deleteIfExists(new File(root,id+".json").toPath());
                    removed.add(id);
                }
                exports.forget(removed);
            }finally{
                Set<String> after=exports.ids();
                main.post(()->{
                    items.removeIf(row->removed.contains(row.optString("id")));
                    saved=after;
                    finish();
                });
            }
        });
    }

    private void finish(){
        busy=false;
        progress="";
        pending=null;
        refresh();
    }

    void chooseFolder(){
        if(busy||exports==null)return;
        List<JSONObject> snapshot=new ArrayList<>();
        for(JSONObject row:items)if(!exported(row))snapshot.add(row);
        if(snapshot.isEmpty())return;
        pending=snapshot;
        busy=true;
        progress="请选择保存文件夹";
        refresh();
        try{folderPicker.launch(null);}
        catch(android.content.ActivityNotFoundException e){finish();notice("未找到文件夹选择器");}
    }

    private void export(Uri folder){
        List<JSONObject> snapshot=pending;
        if(folder==null){finish();return;}
        if(snapshot==null){finish();notice("未开始导出，请重新选择文件夹");return;}
        progress="正在导出 1 / "+SampleExports.parts(snapshot.size())+" 包";
        refresh();
        IO.execute(()->{
            try{
                List<CaptureArchive.Item> pack=new ArrayList<>();
                for(JSONObject row:snapshot)
                    pack.add(new CaptureArchive.Item(row.getString("id"),row.toString(),row.getString("sha256")));
                exports.export(pack,(name,part)->savePart(folder,name,part),(part,total,ids)->main.post(()->{
                    saved=ids;
                    progress=part==total?"正在完成导出…":"正在导出 "+(part+1)+" / "+total+" 包";
                    refresh();
                }));
                main.post(()->{
                    finish();
                    notice("已导出 "+snapshot.size()+" 张，共 "+SampleExports.parts(snapshot.size())+" 包");
                });
            }catch(Exception|OutOfMemoryError error){
                main.post(()->{
                    int remaining=0;
                    for(JSONObject row:snapshot)if(!exported(row))remaining++;
                    finish();
                    notice("本次还有 "+remaining+" 张未导出，请检查目录权限和空间后重试");
                });
            }
        });
    }

    // Use the system folder grant for this operation only. Verify the provider's copy after closing it.
    private void savePart(Uri tree,String name,List<CaptureArchive.Item> batch) throws IOException {
        ContentResolver resolver=host.getContentResolver();
        Uri parent=DocumentsContract.buildDocumentUriUsingTree(tree,DocumentsContract.getTreeDocumentId(tree));
        Uri file=DocumentsContract.createDocument(resolver,parent,"application/zip",name);
        if(file==null)throw new IOException("无法创建 ZIP");
        try{
            MessageDigest hash=SampleExports.checksum();
            try(OutputStream output=resolver.openOutputStream(file,"w")){
                if(output==null)throw new IOException("无法写入 ZIP");
                CaptureArchive.write(new DigestOutputStream(output,hash),root,batch);
            }
            try(InputStream input=resolver.openInputStream(file)){
                SampleExports.verify(input,hash.digest());
            }
        }catch(IOException|RuntimeException error){
            try{DocumentsContract.deleteDocument(resolver,file);}catch(IOException|RuntimeException ignored){}
            throw error;
        }
    }
}
