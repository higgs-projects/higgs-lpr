package dev.higgs.lpr;

import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteOpenHelper;
import android.graphics.*;
import android.os.Handler;
import android.os.Looper;
import android.widget.Toast;
import dev.higgs.lpr.engine.Plate;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.nio.ByteBuffer;
import java.util.*;
import java.util.function.Consumer;
import java.util.concurrent.Executor;
import java.util.concurrent.Executors;

/** One row per recognized plate. Keep the original number as the live deduplication key. */
final class ScanHistory {
    static final String LIVE="实时扫描", PHOTO="拍照识别", ALBUM="相册识别";
    static final int LIMIT=200, VISIBLE_LIMIT=50;
    static final class Entry {
        final String id, source, original, model, info, scene, weights, raw, color, problem;
        final boolean doubleRow, fallback;
        final long time;
        final byte[] jpeg, corners;
        String number;

        Entry(String id,long time,String source,String original,String number,String model,String info,byte[] jpeg,
              String scene,byte[] corners,String weights,String raw,String color,boolean doubleRow,boolean fallback,String problem){
            this.problem=problem;
            this.weights=weights;this.raw=raw;this.color=color;this.doubleRow=doubleRow;this.fallback=fallback;
            this.id=id;this.time=time;this.source=source;this.original=original;this.number=number;
            this.model=model;this.info=info;this.jpeg=jpeg;this.scene=scene;this.corners=corners;
        }
        Bitmap thumbnail(){return jpeg==null?null:BitmapFactory.decodeByteArray(jpeg,0,jpeg.length);}
        List<Plate> outline(Bitmap image){
            if(corners==null||corners.length!=32)return Collections.emptyList();
            float[] points=new float[8];
            ByteBuffer.wrap(corners).asFloatBuffer().get(points);
            for(int i=0;i<8;i++)points[i]*=(i%2==0?image.getWidth():image.getHeight());
            return Collections.singletonList(new Plate(number,"",points,0,0,0,false));
        }
    }

    private static final class Database extends SQLiteOpenHelper {
        Database(Context app){
            super(app,new File(app.getNoBackupFilesDir(),"scans.db").getPath(),null,4);
        }
        @Override public void onCreate(SQLiteDatabase db){
            db.execSQL("CREATE TABLE scans(id TEXT UNIQUE, time INTEGER, source TEXT, original TEXT, "+
                "number TEXT, model TEXT, info TEXT, jpeg BLOB, scene TEXT, corners BLOB, "+
                "weights TEXT, raw TEXT, color TEXT, doubleRow INTEGER, fallback INTEGER, problem TEXT)");
            db.execSQL("CREATE TABLE scenes(id TEXT PRIMARY KEY, jpeg BLOB NOT NULL)");
        }
        @Override public void onUpgrade(SQLiteDatabase db,int from,int to){
            if(from<2){
                db.execSQL("ALTER TABLE scans ADD COLUMN scene TEXT");
                db.execSQL("ALTER TABLE scans ADD COLUMN corners BLOB");
                db.execSQL("CREATE TABLE scenes(id TEXT PRIMARY KEY, jpeg BLOB NOT NULL)");
            }
            if(from<3){
                for(String field:new String[]{"weights TEXT","raw TEXT","color TEXT","doubleRow INTEGER","fallback INTEGER"})
                    db.execSQL("ALTER TABLE scans ADD COLUMN "+field);
                db.execSQL("UPDATE scans SET color=CASE WHEN info LIKE '%牌 · %' THEN substr(info,1,1) ELSE '' END,"+
                    "doubleRow=info LIKE '%双层%',fallback=info LIKE '%CTC 补读%',"+
                    "raw=CASE WHEN info LIKE '%第二位 0%' THEN substr(original,1,1)||'0'||substr(original,3) ELSE original END");
            }
            if(from<4)db.execSQL("ALTER TABLE scans ADD COLUMN problem TEXT");
        }
    }

    private static final Executor IO=Executors.newSingleThreadExecutor();
    private final Handler main=new Handler(Looper.getMainLooper());
    private final Database database;
    private final Context app;
    final List<Entry> records=new ArrayList<>(), recent=new ArrayList<>();

    ScanHistory(Context context){
        app=context.getApplicationContext();
        database=new Database(app);
        enqueue(()->{
            List<Entry> loaded=new ArrayList<>();
            try(Cursor c=database.getReadableDatabase().rawQuery("SELECT * FROM scans ORDER BY rowid DESC LIMIT "+LIMIT,null)){
                while(c.moveToNext())loaded.add(new Entry(c.getString(0),c.getLong(1),c.getString(2),
                    c.getString(3),c.getString(4),c.getString(5),c.getString(6),c.getBlob(7),c.getString(8),c.getBlob(9),
                    c.getString(10),c.getString(11),c.getString(12),c.getInt(13)!=0,c.getInt(14)!=0,c.getString(15)));
            }
            main.post(()->{
                records.addAll(loaded);
                trim();
                ready=true;
            });
        });
    }
    boolean ready;
    private void enqueue(Runnable work){
        IO.execute(()->{
            try { work.run(); }
            catch (RuntimeException failure){
                main.post(()->{
                    ready=true;
                    Toast.makeText(app,"本机识别历史读写失败，请检查存储空间",Toast.LENGTH_LONG).show();
                });
            }
        });
    }
    private void trim(){
        while(records.size()>LIMIT)recent.remove(records.remove(records.size()-1));
    }
    static Bitmap thumbnail(Bitmap frame,Plate plate){
        float[] q=plate.corners;
        RectF area=new RectF(q[0],q[1],q[0]+1,q[1]+1);
        for(int i=2;i<8;i+=2)area.union(q[i],q[i+1]);
        area.inset(-.07f*area.width(),-.15f*area.height());
        if(!area.intersect(0,0,frame.getWidth(),frame.getHeight()))return null;
        Rect src=new Rect();area.roundOut(src);
        float scale=Math.min(1,Math.min(384f/src.width(),160f/src.height()));
        int w=Math.max(1,(int)(scale*src.width())),h=Math.max(1,(int)(scale*src.height()));
        Bitmap small=Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888);
        new Canvas(small).drawBitmap(frame,src,new Rect(0,0,w,h),new Paint(Paint.FILTER_BITMAP_FLAG));
        return small;
    }
    private static byte[] crop(Bitmap frame,Plate plate){
        Bitmap small=thumbnail(frame,plate);
        if(small==null)return null;
        ByteArrayOutputStream bytes=new ByteArrayOutputStream();
        boolean ok=small.compress(Bitmap.CompressFormat.JPEG,88,bytes);
        small.recycle();
        return ok?bytes.toByteArray():null;
    }
    private static Entry record(Bitmap frame,Plate plate,String source,String model,String scene,String weights){
        String info=(plate.color.isEmpty()?"":plate.color+" · ")+(plate.doubleRow?"双层":"单层");
        if(plate.ctcFallback)info+=" · "+plate.fallbackNote();
        if(!plate.rawNumber.equals(plate.number))info+=" · 第二位 0 按 O 显示";
        ByteBuffer corners=ByteBuffer.allocate(32);
        for(int i=0;i<8;i++)corners.putFloat(plate.corners[i]/(i%2==0?frame.getWidth():frame.getHeight()));
        return new Entry(UUID.randomUUID().toString(),System.currentTimeMillis(),source,
            plate.number,plate.number,model,info,crop(frame,plate),scene,corners.array(),
            weights,plate.rawNumber,plate.color,plate.doubleRow,plate.ctcFallback,plate.plausible()?null:plate.status());
    }
    private static byte[] snapshot(Bitmap frame){
        int w=frame.getWidth(),h=frame.getHeight();
        float scale=Math.min(1,1280f/Math.max(w,h));
        Bitmap image=Bitmap.createScaledBitmap(frame,Math.max(1,Math.round(w*scale)),Math.max(1,Math.round(h*scale)),true);
        ByteArrayOutputStream bytes=new ByteArrayOutputStream();
        boolean ok=image.compress(Bitmap.CompressFormat.JPEG,82,bytes);
        if(image!=frame)image.recycle();
        if(!ok)throw new IllegalStateException("Could not encode image");
        return bytes.toByteArray();
    }
    // A live frame is owned by this method. A still image stays with the review screen.
    List<Entry> add(Bitmap frame,List<Plate> plates,String source,String model,String weights){
        boolean live=LIVE.equals(source);
        if(plates.isEmpty())return Collections.emptyList();
        if(live)for(Entry old:recent)if(old.original.equals(plates.get(0).number)){
            frame.recycle();
            return Collections.emptyList();
        }
        String scene=UUID.randomUUID().toString();
        List<Entry> added=new ArrayList<>();
        for(Plate plate:plates)added.add(record(frame,plate,source,model,scene,weights));
        records.addAll(0,added);
        if(live){
            recent.add(0,added.get(0));
            if(recent.size()>VISIBLE_LIMIT)recent.remove(recent.size()-1);
        }
        trim();
        enqueue(()->{
            byte[] jpeg;
            try{jpeg=snapshot(frame);}finally{if(live)frame.recycle();}
            transaction(db->{
                db.execSQL("INSERT INTO scenes VALUES(?,?)",new Object[]{scene,jpeg});
                for(int i=added.size()-1;i>=0;i--){
                    Entry item=added.get(i);
                    db.execSQL("INSERT INTO scans VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",new Object[]{item.id,item.time,
                        item.source,item.original,item.original,item.model,item.info,item.jpeg,item.scene,item.corners,
                        item.weights,item.raw,item.color,item.doubleRow?1:0,item.fallback?1:0,item.problem});
                }
                db.execSQL("DELETE FROM scans WHERE rowid NOT IN (SELECT rowid FROM scans ORDER BY rowid DESC LIMIT "+LIMIT+")");
            });
        });
        return added;
    }
    private void transaction(Consumer<SQLiteDatabase> change){
        SQLiteDatabase db=database.getWritableDatabase();
        db.beginTransaction();
        try{
            change.accept(db);
            db.execSQL("DELETE FROM scenes WHERE id NOT IN (SELECT scene FROM scans WHERE scene IS NOT NULL)");
            db.setTransactionSuccessful();
        }finally{db.endTransaction();}
    }
    void load(Entry entry,Consumer<Bitmap> show){
        if(entry.scene==null){show.accept(null);return;}
        enqueue(()->{
            try(Cursor c=database.getReadableDatabase().rawQuery(
                "SELECT jpeg FROM scenes WHERE id=?",new String[]{entry.scene})){
                byte[] bytes=c.moveToFirst()?c.getBlob(0):null;
                Bitmap image=bytes==null?null:BitmapFactory.decodeByteArray(bytes,0,bytes.length);
                main.post(()->show.accept(image));
            }catch(RuntimeException error){
                main.post(()->show.accept(null));
                throw error;
            }
        });
    }
    void edit(Entry item,String number){
        if(item==null||item.number.equals(number)||!records.contains(item))return;
        item.number=number;
        enqueue(()->{
            ContentValues fields=new ContentValues();
            fields.put("number",number);
            database.getWritableDatabase().update("scans",fields,"id=?",new String[]{item.id});
        });
    }
    void remove(Entry item){
        recent.remove(item);records.remove(item);
        enqueue(()->transaction(db->db.delete("scans","id=?",new String[]{item.id})));
    }
    void clear(){
        recent.clear();records.clear();
        enqueue(()->transaction(db->db.delete("scans",null,null)));
    }
    void close(){enqueue(database::close);}
}
