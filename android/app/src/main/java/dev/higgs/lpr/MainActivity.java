package dev.higgs.lpr;

import android.Manifest;
import android.app.AlertDialog;
import android.content.*;
import android.content.res.AssetFileDescriptor;
import android.content.pm.PackageManager;
import android.graphics.*;
import android.graphics.drawable.*;
import android.net.Uri;
import android.os.*;
import android.provider.Settings;
import android.text.*;
import android.util.TypedValue;
import android.view.*;
import android.widget.*;
import androidx.activity.ComponentActivity;
import androidx.activity.OnBackPressedCallback;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.camera.view.PreviewView;
import dev.higgs.lpr.engine.Plate;
import dev.higgs.lpr.engine.PlateEngine;
import dev.higgs.lpr.engine.Stability;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;

public final class MainActivity extends ComponentActivity {
    static final int INK=0xff0d171d,MINT=0xff68f2c2,WHITE=0xfff1f7fa,MUTED=0xffa8bbc4,PANEL=0xff1c2b34;
    static final int M=-1,W=-2;
    private final ExecutorService worker=Executors.newSingleThreadExecutor();
    private PlateEngine engine; // All access is confined to worker.
    private int[] pixels;
    private PreviewView preview;
    private ImageView image;
    private Finder overlay;
    private LinearLayout footer;
    private TextView prompt,hint,flash,title,shutter;
    private Switch autoSwitch;
    private CameraFeed feed;
    private boolean automatic=true,torch,active,review,picking,fromSettings;
    private volatile int generation;
    private volatile boolean pendingShot;
    private Bitmap held;
    private List<Plate> plates=Collections.emptyList();
    private int selected;
    private final Map<Integer,String> edits=new HashMap<>();
    private ActivityResultLauncher<String> ask,open;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        ask=registerForActivityResult(new ActivityResultContracts.RequestPermission(),allowed->{
            if(review||picking)return;
            if(allowed) showCamera(); else unavailable(false);
        });
        open=registerForActivityResult(new ActivityResultContracts.GetContent(),uri->{
            picking=false;
            if(uri!=null) readPhoto(uri);
            else if(!review) showCamera();
        });
        build();
        getOnBackPressedDispatcher().addCallback(this,new OnBackPressedCallback(true){
            @Override public void handleOnBackPressed(){
                if(review)showCamera(); else finish();
            }
        });
        showCamera();
    }

    private int dp(float n){return Math.round(getResources().getDisplayMetrics().density*n);}
    private GradientDrawable fill(int color,int radius) {
        GradientDrawable drawable=new GradientDrawable();drawable.setColor(color);drawable.setCornerRadius(dp(radius));return drawable;
    }
    private LinearLayout row(){
        LinearLayout l=new LinearLayout(this);l.setGravity(Gravity.CENTER_VERTICAL);return l;
    }
    private void add(LinearLayout parent,View child,int w,int h,float weight){
        parent.addView(child,new LinearLayout.LayoutParams(w>=0?dp(w):w,h>=0?dp(h):h,weight));
    }
    private TextView label(String text,float size,int color,boolean bold){
        TextView t=new TextView(this);t.setText(text);t.setTextSize(size);t.setTextColor(color);
        t.setGravity(Gravity.CENTER);t.setIncludeFontPadding(false);
        if(bold)t.setTypeface(Typeface.DEFAULT,Typeface.BOLD);
        t.setPadding(dp(3),0,dp(3),0);
        return t;
    }
    private TextView button(String text,boolean primary,View.OnClickListener action){
        TextView t=label(text,16,primary?INK:WHITE,true);
        t.setBackground(new RippleDrawable(android.content.res.ColorStateList.valueOf(0x3a85949b),
            fill(primary?MINT:PANEL,16),null));
        t.setOnClickListener(action);t.setFocusable(true);
        return t;
    }
    private void build(){
        LinearLayout root=new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL);root.setBackgroundColor(INK);
        root.setOnApplyWindowInsetsListener((v,i)->{
            int t=i.getSystemWindowInsetTop(),b=i.getSystemWindowInsetBottom();
            if(Build.VERSION.SDK_INT>=30){
                android.graphics.Insets in=i.getInsets(WindowInsets.Type.systemBars()|WindowInsets.Type.displayCutout());
                t=in.top;b=in.bottom;
            }
            v.setPadding(dp(16),t,dp(16),b+dp(12));return i;
        });
        if(Build.VERSION.SDK_INT>=30)getWindow().setDecorFitsSystemWindows(false);
        else getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LAYOUT_STABLE|View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN|View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);
        LinearLayout bar=row();
        ImageView icon=new ImageView(this);icon.setImageResource(R.drawable.ic_plate);
        add(bar,icon,34,34,0);add(bar,new Space(this),7,1,0);
        title=label(getString(R.string.app_name),20,WHITE,true);title.setGravity(Gravity.CENTER_VERTICAL);
        add(bar,title,0,M,1);
        TextView local=label("●  离线",12,MINT,false);local.setBackground(fill(0xff163831,14));
        add(bar,local,65,27,0);
        TextView help=label("帮助",14,MUTED,false);help.setOnClickListener(v->help());add(bar,help,52,M,0);
        add(root,bar,M,62,0);
        FrameLayout stage=new FrameLayout(this);
        stage.setBackground(fill(0xff14242d,22));stage.setClipToOutline(true);
        preview=new PreviewView(this);preview.setImplementationMode(PreviewView.ImplementationMode.COMPATIBLE);
        preview.setScaleType(PreviewView.ScaleType.FILL_CENTER);stage.addView(preview,new FrameLayout.LayoutParams(M,M));
        image=new ImageView(this);image.setScaleType(ImageView.ScaleType.FIT_CENTER);stage.addView(image,new FrameLayout.LayoutParams(M,M));
        overlay=new Finder(this);stage.addView(overlay,new FrameLayout.LayoutParams(M,M));
        hint=label("",14,WHITE,false);
        hint.setBackground(fill(0xb20b181e,15));hint.setPadding(dp(13),dp(7),dp(13),dp(7));
        FrameLayout.LayoutParams bubble=new FrameLayout.LayoutParams(W,W,Gravity.TOP|Gravity.CENTER_HORIZONTAL);
        bubble.setMargins(dp(8),dp(17),dp(8),0);stage.addView(hint,bubble);
        prompt=button("开启相机",true,v->requestCamera());
        stage.addView(prompt,new FrameLayout.LayoutParams(dp(142),dp(48),Gravity.CENTER));
        add(root,stage,M,0,1);
        footer=new LinearLayout(this);footer.setOrientation(LinearLayout.VERTICAL);add(root,footer,M,W,0);
        setContentView(root);
    }
    private void help(){
        new AlertDialog.Builder(this).setTitle("使用说明")
            .setMessage("将车牌放在取景框中，点画面可对焦。连续三帧号码一致后，应用会用较大尺寸再识别一次。也可以点拍照键，或从相册选图。\n\n照片里有多个车牌时，点上一个或下一个逐个核对。点号码可修正，复制前请对照原图。\n\n照片和识别结果仅在本机内存中处理，不保留历史。复制后号码会进入系统剪贴板。\n\nHiggs LPR 0.3 · 试用版\nYOLO26 定位车牌，识别模型从校正后的整牌读取号码。底色由独立分类头估计。特殊号牌、弱光和反光场景请人工核对。检测模型来自 we0091234/yolo26-plate。使用 ONNX Runtime 与 CameraX。")
            .setPositiveButton("知道了",null).show();
    }
    private void requestCamera(){
        if(hasCameraPermission()){showCamera();return;}
        if(getPreferences(MODE_PRIVATE).getBoolean("asked",false)&&!shouldShowRequestPermissionRationale(Manifest.permission.CAMERA)){
            fromSettings=true;
            startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,Uri.parse("package:"+getPackageName())));
        } else {
            getPreferences(MODE_PRIVATE).edit().putBoolean("asked",true).apply();
            ask.launch(Manifest.permission.CAMERA);
        }
    }
    private boolean hasCameraPermission(){return checkSelfPermission(Manifest.permission.CAMERA)==PackageManager.PERMISSION_GRANTED;}
    private void stop(){
        generation++;pendingShot=false;torch=false;
        if(feed!=null){feed.close();feed=null;}
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    private void clearPhoto(){
        image.setImageDrawable(null);held=null;plates=Collections.emptyList();edits.clear();selected=0;
    }
    private void showCamera(){
        stop();clearPhoto();review=false;
        title.setText(R.string.app_name);image.setVisibility(View.GONE);preview.setVisibility(View.VISIBLE);
        prompt.setVisibility(View.GONE);overlay.live(true); hint.setVisibility(View.VISIBLE);hint.setText("正在启动相机…");
        liveActions();
        if(!hasCameraPermission()){unavailable(false);return;}
        int id=generation;
        preview.post(()->{if(id==generation&&active&&!picking) bindCamera(id);});
    }
    private void liveActions(){
        footer.removeAllViews();
        LinearLayout modes=row();
        TextView caption=label("对准车牌，保持稳定",14,MUTED,false);caption.setGravity(Gravity.CENTER_VERTICAL);
        add(modes,caption,0,M,1);
        autoSwitch=new Switch(this);autoSwitch.setText("自动识别  ");autoSwitch.setTextSize(14);
        autoSwitch.setTextColor(WHITE);autoSwitch.setChecked(automatic);
        autoSwitch.setOnCheckedChangeListener((v,on)->{
            automatic=on;
            if(feed!=null){feed.continuous(on);hint.setText(on?"将车牌放入框内":"点拍照键识别当前画面");}
        });
        add(modes,autoSwitch,W,M,0);add(footer,modes,M,58,0);
        LinearLayout actions=row();
        add(actions,button("相册",false,v->pick()),0,53,1);add(actions,new Space(this),12,1,0);
        shutter=button("拍照识别",true,v->{
            if(feed==null){requestCamera();return;}
            if(pendingShot)return;
            pendingShot=true;hint.setText("正在识别…");feed.snap();
            int id=generation;
            shutter.postDelayed(()->{if(id==generation&&pendingShot){pendingShot=false;hint.setText("相机响应较慢，可使用相册");}},10000);
        });
        add(actions,shutter,0,62,1.55f);add(actions,new Space(this),12,1,0);
        flash=button("补光",false,v->{
            if(feed==null)return;
            torch=!torch;feed.light(torch);flash.setTextColor(torch?MINT:WHITE);flash.setText(torch?"关闭灯":"补光");
        });
        add(actions,flash,0,53,1);disable(flash,true);disable(shutter,true);
        add(footer,actions,M,70,0);
    }
    private void disable(View v,boolean off){v.setEnabled(!off);v.setAlpha(off?.45f:1f);}
    private void unavailable(boolean failure){
        stop();preview.setVisibility(View.GONE);
        hint.setText(failure?"相机不可用，可从相册选图":"可开启相机，也可直接从相册选图");
        prompt.setText(failure?"重试相机":"开启相机");prompt.setVisibility(View.VISIBLE);
        disable(flash,true);disable(shutter,true);disable(autoSwitch,true);
    }
    private void bindCamera(int id){
        Stability stable=new Stability();
        feed=new CameraFeed(this,preview,worker,new CameraFeed.Listener(){
            public void ready(boolean light){
                if(id!=generation)return;
                disable(shutter,false);disable(flash,!light);
                hint.setText(automatic?"将车牌放入框内":"点拍照键识别当前画面");
                getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            }
            public void failed(){if(id==generation) unavailable(true);}
            public void frame(Bitmap frame,boolean manual,long time){
                if(id!=generation){frame.recycle();return;}
                try {
                    loadPixels(frame);
                    int w=frame.getWidth(),h=frame.getHeight(),index=0;
                    List<Plate> results;
                    if(manual) results=scanner().scan(pixels,w,h,false);
                    else {
                        List<Plate> quick=scanner().scan(pixels,w,h,true);
                        int match=stable.update(quick,w,h,time);
                        if(match<0){
                            int hits=stable.hits();
                            frame.recycle();
                            runOnUiThread(()->{if(id==generation&&automatic&&!pendingShot)
                                hint.setText(hits>0?"正在核对  "+hits+" / 3":quick.isEmpty()?"将车牌放入框内":"可点拍照键核对车牌");});
                            return;
                        }
                        stable.clear();
                        results=scanner().scan(pixels,w,h,false);
                        index=verifiedIndex(results,quick.get(match),w,h);
                        if(index<0){
                            frame.recycle();
                            runOnUiThread(()->{if(id==generation&&automatic&&!pendingShot)hint.setText("两次读数不一致，请靠近或拍照");});
                            return;
                        }
                    }
                    int chosen=index;
                    runOnUiThread(()->{
                        if(id!=generation||(!manual&&(!automatic||pendingShot))){frame.recycle();return;}
                        showResults(frame,results,chosen,manual?"拍照识别":"多帧复核");
                    });
                }catch(Exception|LinkageError|OutOfMemoryError e){
                    frame.recycle();
                    runOnUiThread(()->{if(id==generation){unavailable(true);hint.setText("识别引擎异常，请重试或重新打开应用");}});
                }
            }
        });
        feed.start(automatic);
    }
    private int verifiedIndex(List<Plate> all,Plate quick,int w,int h){
        for(int i=0;i<all.size();i++){
            Plate p=all.get(i);
            if(p.stableCandidate()&&p.number.equals(quick.number)&&
                Math.hypot((p.centerX()-quick.centerX())/w,(p.centerY()-quick.centerY())/h)<.1)return i;
        }
        return -1;
    }
    private byte[] readModel(String file) throws IOException {
        try(AssetFileDescriptor asset=getAssets().openFd("models/"+file);
            DataInputStream in=new DataInputStream(asset.createInputStream())){
            byte[] data=new byte[(int)asset.getLength()];in.readFully(data);return data;
        }
    }
    private PlateEngine scanner() throws Exception{
        if(engine==null)engine=new PlateEngine(this::readModel);
        return engine;
    }
    private static String numbers(List<Plate> items){
        List<String> values=new ArrayList<>();
        for(Plate p:items)values.add(p.number);
        return values.isEmpty()?"未读出":TextUtils.join("、",values);
    }
    private void compare(View button) {
        final int id=generation;
        final Bitmap photo=held;
        if(photo==null||!review||picking||!button.isEnabled())return;
        button.setEnabled(false);button.setAlpha(.45f);
        hint.setText("正在用原版重读…");hint.setVisibility(View.VISIBLE);
        worker.execute(()->{
            String report;
            try{
                if(id!=generation)return;
                loadPixels(photo);
                report=numbers(scanner().originalPhoto(pixels,photo.getWidth(),photo.getHeight(),this::readModel));
            }catch(Exception|LinkageError|OutOfMemoryError e){
                report="原版识别失败，请重试";
            }
            String original=report;
            runOnUiThread(()->{
                button.setEnabled(true);button.setAlpha(1f);
                if(id!=generation||held!=photo||!review||isFinishing()||isDestroyed())return;
                hint.setVisibility(View.GONE);
                new AlertDialog.Builder(this).setTitle("同一张照片的识别结果")
                    .setMessage("当前识别器\n"+numbers(plates)+"\n\n原版\n"+original+
                        "\n\n两组均显示模型读数，不含手动修正。多块车牌的顺序可能不同，请对照原图核对。")
                    .setPositiveButton("知道了",null).show();
            });
        });
    }
    private void compareRow(String note,int color){
        LinearLayout row=row();
        TextView msg=label(note,13,color,false);
        msg.setGravity(Gravity.CENTER_VERTICAL);
        add(row,msg,0,M,1);
        if(BuildConfig.LPR_REFERENCE) {
            TextView button=label("对比原版",14,MINT,true);
            button.setFocusable(true);button.setOnClickListener(this::compare);
            add(row,button,86,M,0);
        }
        add(footer,row,M,48,0);
    }
    private void loadPixels(Bitmap b){
        int w=b.getWidth(),h=b.getHeight();
        if(pixels==null||pixels.length<w*h)pixels=new int[w*h];
        b.getPixels(pixels,0,w,0,0,w,h);
    }
    private void pick(){
        if(picking)return;
        picking=true;stop();
        try{open.launch("image/*");}
        catch(ActivityNotFoundException e){picking=false;if(!review)showCamera();toast("未找到图片选择器");}
    }
    private void readPhoto(Uri uri){
        stop();clearPhoto();review=true;
        preview.setVisibility(View.GONE);prompt.setVisibility(View.GONE);image.setVisibility(View.VISIBLE);
        overlay.live(false);footer.removeAllViews();title.setText("相册识别");
        hint.setVisibility(View.VISIBLE);hint.setText("正在读取图片…");backActions();
        int id=generation;
        worker.execute(()->{
            try{
                ImageDecoder.Source src=ImageDecoder.createSource(getContentResolver(),uri);
                Bitmap b=ImageDecoder.decodeBitmap(src,(decoder,info,s)->{
                    decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                    int w=info.getSize().getWidth(),h=info.getSize().getHeight();
                    float factor=Math.min(1,1920f/Math.max(w,h));
                    decoder.setTargetSize(Math.max(1,Math.round(w*factor)),Math.max(1,Math.round(h*factor)));
                });
                if(id!=generation){b.recycle();return;}
                runOnUiThread(()->{if(id==generation){image.setImageBitmap(b);hint.setText("正在识别车牌…");}});
                loadPixels(b);
                List<Plate> found=scanner().scan(pixels,b.getWidth(),b.getHeight(),false);
                runOnUiThread(()->{if(id==generation)showResults(b,found,0,"相册识别");});
            }catch(Exception|LinkageError|OutOfMemoryError e){
                runOnUiThread(()->{if(id==generation)hint.setText("图片读取或识别失败，请换一张照片");});
            }
        });
    }
    private void showResults(Bitmap photo,List<Plate> results,int index,String source){
        stop();review=true;held=photo;plates=results;selected=index;edits.clear();
        preview.setVisibility(View.GONE);prompt.setVisibility(View.GONE);
        image.setImageBitmap(photo);image.setVisibility(View.VISIBLE);
        title.setText(source);hint.setVisibility(View.GONE);render();
    }
    private void render(){
        footer.removeAllViews();overlay.result(held.getWidth(),held.getHeight(),plates,selected);
        if(plates.isEmpty()){
            add(footer,label("未读到清晰车牌",20,WHITE,true),M,52,0);
            compareRow("请靠近车牌，避开反光和遮挡",MUTED);
        }else{
            Plate p=plates.get(selected);String value=edits.containsKey(selected)?edits.get(selected):p.number;
            LinearLayout meta=row();
            TextView type=label(p.color+"  ·  "+(p.doubleRow?"双层":"单层"),14,MINT,true);
            type.setGravity(Gravity.CENTER_VERTICAL);add(meta,type,0,M,1);
            if(plates.size()>1){
                TextView prev=label("上一块",14,WHITE,false),next=label("下一块",14,WHITE,false);
                prev.setOnClickListener(v->{selected=(selected+plates.size()-1)%plates.size();render();});
                next.setOnClickListener(v->{selected=(selected+1)%plates.size();render();});
                add(meta,prev,58,M,0);add(meta,label((selected+1)+" / "+plates.size(),14,MUTED,false),46,M,0);add(meta,next,58,M,0);
            }else add(meta,label("识别结果",14,MUTED,false),W,M,0);
            add(footer,meta,M,48,0);
            LinearLayout line=row();line.setBackground(fill(PANEL,17));line.setPadding(dp(12),0,dp(8),0);
            TextView number=label(value,31,WHITE,true);
            number.setGravity(Gravity.CENTER_VERTICAL);number.setSingleLine(true);number.setLetterSpacing(.04f);
            number.setAutoSizeTextTypeUniformWithConfiguration(15,32,1,TypedValue.COMPLEX_UNIT_SP);
            number.setOnClickListener(v->edit(value));add(line,number,0,62,1);
            TextView edit=label("修正",15,MUTED,false);edit.setOnClickListener(v->edit(value));add(line,edit,50,50,0);
            add(line,button("复制",true,v->copy(value)),65,44,0);
            add(footer,line,M,72,0);
            String note=edits.containsKey(selected)?"已手动修正":p.stableCandidate()?"请对照原图核对号码":"请仔细核对，可点号码修正";
            compareRow(note,p.stableCandidate()?MUTED:0xffffc972);
        }
        backActions();
    }
    private void backActions(){
        LinearLayout actions=row();
        add(actions,button("相册选图",false,v->pick()),0,53,1);add(actions,new Space(this),12,1,0);
        add(actions,button("继续扫描",true,v->showCamera()),0,53,1.3f);add(footer,actions,M,66,0);
    }
    private void edit(String value){
        EditText field=new EditText(this);field.setSingleLine(true);field.setTextSize(24);
        field.setFilters(new InputFilter[]{new InputFilter.LengthFilter(18)});
        field.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS|InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        field.setText(value);field.setSelection(value.length());
        FrameLayout box=new FrameLayout(this);box.setPadding(dp(20),dp(10),dp(20),0);box.addView(field);
        AlertDialog d=new AlertDialog.Builder(this).setTitle("修正车牌号").setView(box)
            .setNegativeButton("取消",null).setNeutralButton("恢复原值",(a,b)->{edits.remove(selected);render();})
            .setPositiveButton("确定",null).create();
        d.show();d.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
            String edited=Plate.clean(field.getText().toString());
            if(!edited.matches("[A-Z0-9一-龥]{5,10}")){field.setError("请输入 5 至 10 位汉字、字母或数字");return;}
            edits.put(selected,edited);d.dismiss();render();
        });
    }
    private void copy(String text){
        ClipData clip=ClipData.newPlainText("车牌号",text);
        PersistableBundle extras=new PersistableBundle();extras.putBoolean("android.content.extra.IS_SENSITIVE",true);
        clip.getDescription().setExtras(extras);
        getSystemService(android.content.ClipboardManager.class).setPrimaryClip(clip);
        if(Build.VERSION.SDK_INT<33)toast("车牌号已复制");
    }
    private void toast(String message){Toast.makeText(this,message,Toast.LENGTH_SHORT).show();}
    @Override protected void onResume(){
        super.onResume();active=true;
        if(!review&&!picking&&(feed==null||fromSettings)){fromSettings=false;showCamera();}
    }
    @Override protected void onPause(){active=false;if(!review)stop();super.onPause();}
    @Override protected void onDestroy(){
        stop();clearPhoto();
        worker.execute(()->{pixels=null;if(engine!=null)try{engine.close();}catch(Exception ignored){}});
        worker.shutdown();super.onDestroy();
    }
}
