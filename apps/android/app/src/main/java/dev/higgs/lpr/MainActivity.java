package dev.higgs.lpr;

import android.Manifest;
import android.app.AlertDialog;
import android.content.*;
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
import dev.higgs.lpr.engine.Rules;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;

public final class MainActivity extends ComponentActivity {
    static final int INK=0xff0d171d,MINT=0xff68f2c2,WHITE=0xfff1f7fa,MUTED=0xffa8bbc4,PANEL=0xff1c2b34;
    static final int M=-1,W=-2;
    private final ExecutorService worker=Executors.newSingleThreadExecutor();
    SampleCollection samples;
    private TextView collecting;
    private ImageView problemCrop;
    private long nextPreview; // Worker only.
    private String sampleID;
    private TextView collectButton;
    private ScanHistory history;
    private HistoryPanel historyPanel;
    private final List<ScanHistory.Entry> photoEntries=new ArrayList<>();
    private boolean viewingHistory, viewingRules;
    private Rules rules; // Replaced only on the inference worker after initialization.
    private PlateEngine engine; // All access is confined to worker.
    private final List<Recognizer> recognizers=new ArrayList<>();
    private volatile Recognizer current;
    private TextView modelButton;
    private int[] pixels;
    private PreviewView preview;
    private Finder overlay;
    private LinearLayout footer;
    private TextView prompt,hint,flash,title,shutter;
    private Switch autoSwitch;
    private CameraFeed feed;
    private CameraZoom zoom;
    private LinearLayout zoomBar;
    private TextView zoomToggle,zoomStatus;
    private float lastZoom=1;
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
        try {
            current=Recognizer.load(getAssets(),recognizers,Recognizer.savedId(getPreferences(MODE_PRIVATE)));
        } catch(IOException|org.json.JSONException e){
            toast("识别模型清单无法读取，请重新安装应用");
            finish();
            return;
        }
        rules=new RuleSettings(this).load();
        samples=new SampleCollection(this);
        history=new ScanHistory(this);
        build();
        getOnBackPressedDispatcher().addCallback(this,new OnBackPressedCallback(true){
            @Override public void handleOnBackPressed(){
                if(review)showCamera(); else finish();
            }
        });
        showCamera();
    }

    int dp(float n){return Math.round(getResources().getDisplayMetrics().density*n);}
    GradientDrawable fill(int color,int radius) {
        GradientDrawable drawable=new GradientDrawable();drawable.setColor(color);drawable.setCornerRadius(dp(radius));return drawable;
    }
    LinearLayout row(){
        LinearLayout l=new LinearLayout(this);l.setGravity(Gravity.CENTER_VERTICAL);return l;
    }
    void add(LinearLayout parent,View child,int w,int h,float weight){
        parent.addView(child,new LinearLayout.LayoutParams(w>=0?dp(w):w,h>=0?dp(h):h,weight));
    }
    TextView label(String text,float size,int color,boolean bold){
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
        LinearLayout brand=row();
        brand.setFocusable(true);
        brand.setContentDescription("Higgs LPR 使用说明");
        brand.setOnClickListener(v->help());
        add(brand,icon,34,34,0);add(brand,new Space(this),4,1,0);
        title=label(getString(R.string.app_name),20,WHITE,true);title.setGravity(Gravity.CENTER_VERTICAL);
        title.setSingleLine(true);
        title.setAutoSizeTextTypeUniformWithConfiguration(12,20,1,TypedValue.COMPLEX_UNIT_SP);
        add(brand,title,0,M,1);add(bar,brand,0,M,1);
        modelButton=label("",13,MINT,true);
        modelButton.setSingleLine(true);
        modelButton.setAutoSizeTextTypeUniformWithConfiguration(10,13,1,TypedValue.COMPLEX_UNIT_SP);
        modelButton.setBackground(fill(0xff163831,18));
        modelButton.setFocusable(true);
        modelButton.setOnClickListener(v->chooseModel());
        add(bar,modelButton,136,44,0);
        ImageButton clock=new ImageButton(this);
        clock.setBackgroundColor(Color.TRANSPARENT);
        clock.setImageResource(R.drawable.ic_history);
        clock.setContentDescription("识别历史");
        clock.setOnClickListener(v->historyPanel.show());
        add(bar,clock,48,48,0);
        add(root,bar,M,62,0);
        FrameLayout stage=new FrameLayout(this);
        stage.setBackground(fill(0xff14242d,22));stage.setClipToOutline(true);
        preview=new PreviewView(this);preview.setImplementationMode(PreviewView.ImplementationMode.COMPATIBLE);
        preview.setScaleType(PreviewView.ScaleType.FILL_CENTER);stage.addView(preview,new FrameLayout.LayoutParams(M,M));
        overlay=new Finder(this);stage.addView(overlay,new FrameLayout.LayoutParams(M,M));
        historyPanel=new HistoryPanel(this,history,stage);
        hint=label("",14,WHITE,false);
        hint.setBackground(fill(0xb20b181e,15));hint.setPadding(dp(13),dp(7),dp(13),dp(7));
        FrameLayout.LayoutParams bubble=new FrameLayout.LayoutParams(W,W,Gravity.TOP|Gravity.CENTER_HORIZONTAL);
        bubble.setMargins(dp(8),dp(17),dp(8),0);stage.addView(hint,bubble);
        problemCrop=new ImageView(this);
        problemCrop.setVisibility(View.GONE);
        problemCrop.setBackground(fill(0xbc0b181e,9));
        problemCrop.setPadding(dp(4),dp(4),dp(4),dp(4));
        FrameLayout.LayoutParams cropBox=new FrameLayout.LayoutParams(dp(110),dp(54),Gravity.TOP|Gravity.START);
        cropBox.setMargins(dp(12),dp(62),0,0);
        stage.addView(problemCrop,cropBox);
        collecting=button("",false,v->samples.setContinuous(false));
        collecting.setTextColor(MINT);
        collecting.setVisibility(View.GONE);
        LinearLayout corner=new LinearLayout(this);
        corner.setOrientation(LinearLayout.VERTICAL);
        FrameLayout.LayoutParams cornerBox=new FrameLayout.LayoutParams(W,W,Gravity.START|Gravity.BOTTOM);
        cornerBox.setMargins(dp(10),0,dp(128),dp(10));
        stage.addView(corner,cornerBox);
        zoomStatus=label("",12,WHITE,false);
        zoomStatus.setBackground(fill(0xaa000000,16));
        zoomStatus.setPadding(dp(9),dp(5),dp(9),dp(5));
        zoomStatus.setVisibility(View.GONE);
        add(corner,zoomStatus,W,W,0);
        collecting.setPadding(dp(12),0,dp(12),0);
        LinearLayout.LayoutParams collectBox=new LinearLayout.LayoutParams(W,dp(44));
        collectBox.topMargin=dp(6);
        corner.addView(collecting,collectBox);
        prompt=button("开启相机",true,v->requestCamera());
        stage.addView(prompt,new FrameLayout.LayoutParams(dp(142),dp(48),Gravity.CENTER));
        add(root,stage,M,0,1);
        footer=new LinearLayout(this);footer.setOrientation(LinearLayout.VERTICAL);add(root,footer,M,W,0);
        setContentView(root);
    }
    void collectionStatus(){
        if(collecting==null)return;
        collecting.setVisibility(samples.continuous&&!review?View.VISIBLE:View.GONE);
        collecting.setText("停止采集 · "+samples.items.size());
        if(review&&collectButton!=null)updateCollectButton();
    }
    void enableCollection(boolean on){
        samples.setContinuous(on);
    }
    private void displayModel(){
        modelButton.setText(current.name()+"  ▾");
        modelButton.setContentDescription("选择识别模型，当前为 "+current.name());
        disable(modelButton,false);
    }
    private void chooseModel(){
        if(pendingShot||picking)return;
        String[] names=recognizers.stream().map(Recognizer::name).toArray(String[]::new);
        new AlertDialog.Builder(this).setTitle("选择识别模型")
            .setSingleChoiceItems(names,recognizers.indexOf(current),(dialog,index)->{
                dialog.dismiss();
                Recognizer next=recognizers.get(index);
                if(next==current)return;
                if(edits.isEmpty())switchModel(next);
                else new AlertDialog.Builder(this).setTitle("重新识别这张照片？")
                    .setMessage("切换模型后会清除手动修正。")
                    .setNegativeButton("取消",null).setPositiveButton("切换",(d,w)->switchModel(next)).show();
            }).setNeutralButton("识别设置",(d,w)->chooseRules()).setNegativeButton("取消",null).show();
    }
    private void chooseRules(){
        if(viewingRules || pendingShot || picking || viewingHistory)return;
        viewingRules=true;
        showProblem(null);
        if(feed!=null)feed.continuous(false);
        worker.execute(()->{if(engine!=null)engine.reset(false);});
        new RuleSettings(this).show(values -> worker.execute(()->rules=values), ()->{
            viewingRules=false;
            if(feed!=null)feed.continuous(automatic);
        });
    }
    private void switchModel(Recognizer next){
        stop();
        int id=generation;
        Bitmap photo=held;
        disable(modelButton,true);
        footer.removeAllViews();
        prompt.setVisibility(View.GONE);
        hint.setText(photo==null?"正在切换模型…":"正在用 "+next.name()+" 重新识别…");
        hint.setVisibility(View.VISIBLE);
        worker.execute(()->{
            try{
                if(id!=generation)return;
                PlateEngine target=scanner(next);
                if(photo!=null)loadPixels(photo);
                List<Plate> results=photo==null?null:target.scan(pixels,photo.getWidth(),photo.getHeight(),false);
                runOnUiThread(()->{
                    if(id!=generation)return;
                    current=next;
                    getPreferences(MODE_PRIVATE).edit().putString(Recognizer.PREFERENCE,current.id()).apply();
                    if(photo==null)showCamera();
                    else {photoEntries.clear();showResults(photo,results,0,title.getText().toString());}
                });
            }catch(Exception|LinkageError|OutOfMemoryError e){
                runOnUiThread(()->{
                    if(id!=generation)return;
                    if(photo==null)showCamera();
                    else {displayModel();hint.setVisibility(View.GONE);render();}
                    toast("切换失败，仍使用 "+current.name());
                });
            }
        });
    }
    private void help(){
        new AlertDialog.Builder(this).setTitle("使用说明")
            .setMessage("点顶部模型名可切换离线识别模型，当前照片会自动重新识别。菜单中的识别设置可调节补读和确认阈值。应用会记住选择。\n\n将车牌放在取景框中，点画面可对焦。默认四帧内三次读到同一号码并通过复核后，缩略图出现在右下方，相机继续扫描。远处车牌请对准画面中央。自动变焦会逐渐放大寻找车牌，复核成功后平滑缩回 1×。途中发现新车牌会停下复核。倍率下方显示当前镜头和变焦方式，弱光下系统可能改用主摄裁切。双指缩放或点倍率可锁定，点「手动变焦」恢复自动。取景器左下角显示变焦倒计时或暂停原因。轻度发热时降频，严重发热时暂停自动搜索。点缩略图核对或复制，点已扫收起列表。也可以点拍照键，或从相册选图。\n\n双指缩放照片，放大后单指拖动。双击局部放大，再双击还原。多块车牌可点上一块或下一块切换。点号码可修正，复制前请对照原图。\n\n点右上角时钟查看识别历史和样本采集。默认采集相册选图、拍照和实时复核通过的车牌，可在采集页关闭。采集照片仅保存在本机，导出 ZIP 可在 Mac 上复核。本机保留最近 200 条记录和压缩照片。点记录查看大图，可删除单条或全部清空。复制后号码会进入系统剪贴板。\n\nHiggs LPR 0.3 · 试用版\nYOLO26 定位车牌，识别模型从校正后的整牌读取号码。底色由独立分类头估计。特殊号牌、弱光和反光场景请人工核对。检测模型来自 we0091234/yolo26-plate。使用 ONNX Runtime 与 CameraX。")
            .setPositiveButton("知道了",null).show();
    }
    boolean beginHistory(){
        if(pendingShot||picking||viewingHistory||!modelButton.isEnabled())return false;
        if(!history.ready){toast("正在读取识别历史");return false;}
        viewingHistory=true;
        showProblem(null);
        if(feed!=null)feed.continuous(false);
        worker.execute(()->{if(engine!=null)engine.reset(false);});
        return true;
    }
    void endHistory(){
        viewingHistory=false;
        if(feed!=null)feed.continuous(automatic);
        if(review&&held!=null&&!photoEntries.isEmpty()){
            for(int i=0;i<photoEntries.size();i++){
                ScanHistory.Entry item=photoEntries.get(i);
                if(!item.original.equals(item.number))edits.put(i,item.number);
                else edits.remove(i);
            }
            render();
        }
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
    private void showProblem(Bitmap crop){
        problemCrop.setImageBitmap(crop);
        problemCrop.setVisibility(crop==null?View.GONE:View.VISIBLE);
    }
    private void stop(){
        if(zoomBar!=null)zoomBar.setVisibility(View.GONE);
        if(zoomStatus!=null)zoomStatus.setVisibility(View.GONE);
        zoom=null;lastZoom=1;
        if(problemCrop!=null)showProblem(null);
        if(samples!=null)samples.resetSession();
        generation++;pendingShot=false;torch=false;
        if(feed!=null){feed.close();feed=null;}
        if(historyPanel!=null)historyPanel.hide();
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    private void clearPhoto(){
        sampleID=null;collectButton=null;photoEntries.clear();overlay.live(false);held=null;plates=Collections.emptyList();edits.clear();selected=0;
    }
    private void showCamera(){
        stop();clearPhoto();review=false;displayModel();
        title.setText(R.string.app_name);preview.setVisibility(View.VISIBLE);
        prompt.setVisibility(View.GONE);overlay.live(true); hint.setVisibility(View.VISIBLE);hint.setText("正在启动相机…");
        collectionStatus();
        liveActions();
        if(!hasCameraPermission()){unavailable(false);return;}
        int id=generation;
        preview.post(()->{if(id==generation&&active&&!picking) bindCamera(id);});
    }
    private void liveActions(){
        footer.removeAllViews();
        zoomBar=row();
        zoomBar.setGravity(Gravity.CENTER);
        zoomBar.setVisibility(View.INVISIBLE);
        zoomToggle=button("自动变焦",false,v->{
            if(feed!=null&&zoom!=null&&!pendingShot)
                feed.smoothZoom(zoom.automatic()?zoom.ratio():1,!zoom.automatic());
        });
        zoomToggle.setTextSize(12);
        zoomToggle.setAutoSizeTextTypeUniformWithConfiguration(9,12,1,TypedValue.COMPLEX_UNIT_SP);
        add(zoomBar,zoomToggle,106,44,0);
        for(int i=0;i<4;i++){
            TextView preset=label("",15,WHITE,true);
            preset.setSingleLine(true);
            preset.setAutoSizeTextTypeUniformWithConfiguration(11,15,1,TypedValue.COMPLEX_UNIT_SP);
            preset.setFocusable(true);
            preset.setOnClickListener(v->{if(feed!=null&&!pendingShot)feed.smoothZoom((Float)v.getTag(),false);});
            add(zoomBar,preset,44,48,0);
        }
        add(footer,zoomBar,M,50,0);
        LinearLayout modes=row();
        TextView caption=label("对准车牌，保持稳定",14,MUTED,false);caption.setGravity(Gravity.CENTER_VERTICAL);
        add(modes,caption,0,M,1);historyPanel.attach(caption);
        autoSwitch=new Switch(this);autoSwitch.setText("自动识别  ");autoSwitch.setTextSize(14);
        autoSwitch.setTextColor(WHITE);autoSwitch.setChecked(automatic);
        autoSwitch.setOnCheckedChangeListener((v,on)->{
            automatic=on;showProblem(null);worker.execute(()->{if(engine!=null)engine.reset(false);});
            updateZoom();
            if(feed!=null){feed.continuous(on);hint.setText(on?"将车牌放入框内":"点拍照键识别当前画面");}
        });
        add(modes,autoSwitch,W,M,0);add(footer,modes,M,58,0);
        LinearLayout actions=row();
        add(actions,button("相册",false,v->pick()),0,53,1);add(actions,new Space(this),12,1,0);
        shutter=button("拍照识别",true,v->{
            if(feed==null){requestCamera();return;}
            if(pendingShot)return;
            pendingShot=true;updateSearchStatus();hint.setText("正在识别…");feed.snap();
            int id=generation;
            shutter.postDelayed(()->{if(id==generation&&pendingShot){pendingShot=false;updateSearchStatus();hint.setText("相机响应较慢，可使用相册");}},10000);
        });
        add(actions,shutter,0,62,1.55f);add(actions,new Space(this),12,1,0);
        flash=button("补光",false,v->{
            if(feed==null)return;
            torch=!torch;feed.light(torch);flash.setTextColor(torch?MINT:WHITE);flash.setText(torch?"关闭灯":"补光");
        });
        add(actions,flash,0,53,1);disable(flash,true);disable(shutter,true);
        add(footer,actions,M,70,0);
    }
    private void updateSearchStatus(){
        boolean show=automatic&&zoom!=null&&zoom.automatic()&&!pendingShot;
        zoomStatus.setVisibility(show?View.VISIBLE:View.GONE);
        if(show&&!TextUtils.equals(zoomStatus.getText(),zoom.searchStatus))zoomStatus.setText(zoom.searchStatus);
    }
    private void updateZoom(){
        updateSearchStatus();
        if(zoom==null||zoom.max<=zoom.min){
            zoomBar.setVisibility(View.GONE);
            return;
        }
        zoomBar.setVisibility(View.VISIBLE);
        boolean available=automatic&&zoom.canSearch(), searching=available&&zoom.automatic();
        zoomToggle.setEnabled(available);
        zoomToggle.setSelected(searching);
        zoomToggle.setTextColor(searching?MINT:WHITE);
        zoomToggle.setText((available?(searching?"自动变焦":"手动变焦"):"当前倍率")+
            String.format(Locale.ROOT," %.1f×\n",zoom.ratio())+zoom.lensStatus);
        for(int i=1;i<zoomBar.getChildCount();i++){
            TextView preset=(TextView)zoomBar.getChildAt(i);
            if(i>zoom.presets.size()){preset.setVisibility(View.GONE);continue;}
            float ratio=zoom.presets.get(i-1);
            if(!Float.valueOf(ratio).equals(preset.getTag())){
                preset.setTag(ratio);
                preset.setText(String.format(Locale.ROOT,ratio==Math.round(ratio)?"%.0f×":"%.1f×",ratio));
            }
            preset.setVisibility(View.VISIBLE);
            boolean selected=Math.abs(zoom.ratio()-ratio)<.05f;
            preset.setSelected(selected);
            preset.setTextColor(selected?MINT:WHITE);
        }
    }
    private void disable(View v,boolean off){v.setEnabled(!off);v.setAlpha(off?.45f:1f);}
    private void unavailable(boolean failure){
        stop();preview.setVisibility(View.GONE);
        hint.setText(failure?"相机不可用，可从相册选图":"可开启相机，也可直接从相册选图");
        prompt.setText(failure?"重试相机":"开启相机");prompt.setVisibility(View.VISIBLE);
        disable(flash,true);disable(shutter,true);disable(autoSwitch,true);
    }
    private void bindCamera(int id){
        worker.execute(()->{if(engine!=null)engine.reset(false);});
        feed=new CameraFeed(this,preview,worker,new CameraFeed.Listener(){
            public void ready(boolean light){
                if(id!=generation)return;
                updateZoom();
                disable(shutter,false);disable(flash,!light);
                hint.setText(automatic?"将车牌放入框内":"点拍照键识别当前画面");
                getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            }
            public void searchStatusChanged(){
                if(id==generation)updateSearchStatus();
            }
            public boolean hasCandidate(){return engine!=null&&engine.hits()>0;}
            public boolean onlyVerified(){return engine!=null&&engine.onlyVerified();}
            public boolean probe(Bitmap image){
                if(id!=generation)return false;
                try {
                    loadPixels(image);
                    return scanner().hasNewPlate(pixels,image.getWidth(),image.getHeight());
                }catch(Exception|LinkageError|OutOfMemoryError e){
                    runOnUiThread(()->{if(id==generation)unavailable(true);});
                    return false;
                }
            }
            public void zoomChanged(CameraZoom value){
                if(id!=generation)return;
                zoom=value;
                if(value.moving()){
                    if(lastZoom>0)showProblem(null);
                    lastZoom=0;
                }else if(lastZoom!=value.ratio()){
                    lastZoom=value.ratio();
                    worker.execute(()->{if(engine!=null)engine.reset(true);});
                    showProblem(null);
                }
                updateZoom();
            }
            public void failed(){if(id==generation) unavailable(true);}
            public void frame(Bitmap frame,boolean manual,long time,boolean hot){
                if(id!=generation){frame.recycle();return;}
                try {
                    loadPixels(frame);
                    int w=frame.getWidth(),h=frame.getHeight();
                    List<Plate> results;
                    if(manual) results=scanner().scan(pixels,w,h,false);
                    else {
                        PlateEngine.LiveScan scan=scanner().scanLive(pixels,w,h,time,hot);
                        if(scan.plate()==null){
                            int hits=engine.hits(), required=rules.frames;
                            Plate problem=scan.preview();
                            boolean update=time>=nextPreview;
                            Bitmap crop=problem!=null&&update?ScanHistory.thumbnail(frame,problem):null;
                            if(crop!=null)nextPreview=time+900;
                            frame.recycle();
                            runOnUiThread(()->{
                                if(id!=generation||!automatic||viewingHistory||viewingRules||pendingShot)return;
                                if(problem!=null&&!update&&problemCrop.getVisibility()==View.VISIBLE)return;
                                showProblem(crop);
                                if(problem!=null){
                                    String message=problem.plausible()?"未通过自动确认":problem.status();
                                    hint.setText(message+"  "+problem.number);
                                }else hint.setText(scan.mismatch()?"两次读数不一致，请靠近或拍照":
                                    hits>0?"正在核对  "+hits+" / "+required:history.recent.isEmpty()?"将车牌放入框内":"继续扫描 · 点时钟查看识别历史");
                            });
                            return;
                        }
                        results=java.util.Arrays.asList(scan.candidates());
                    }
                    runOnUiThread(()->{
                        if(id!=generation||(!manual&&(!automatic||pendingShot||viewingHistory||viewingRules))){frame.recycle();return;}
                        if(manual){
                            savePhoto(frame,results,ScanHistory.PHOTO);
                            return;
                        }
                        showProblem(null);
                        samples.live(frame,results,current);
                        List<ScanHistory.Entry> added=history.add(frame,Collections.singletonList(results.get(0)),
                            ScanHistory.LIVE,current.name(),current.weights());
                        if(!added.isEmpty())historyPanel.insert(added.get(0));
                        if(feed!=null)feed.verified(time);
                        hint.setText("继续扫描 · 点时钟查看识别历史");
                    });
                }catch(Exception|LinkageError|OutOfMemoryError e){
                    frame.recycle();
                    runOnUiThread(()->{if(id==generation){unavailable(true);hint.setText("识别引擎异常，请重试或重新打开应用");}});
                }
            }
        });
        feed.start(automatic&&!viewingHistory&&!viewingRules);
    }
    private File modelDirectory() throws IOException {
        // The code cache belongs to this APK installation; publish only complete model files.
        File dir=new File(getCodeCacheDir(),"models-"+new File(getApplicationInfo().sourceDir).lastModified());
        if(!dir.isDirectory() && !dir.mkdirs() && !dir.isDirectory())throw new IOException("Cannot create model cache");
        for(String file:getAssets().list("models")){
            if(!file.endsWith(".onnx"))continue;
            File target=new File(dir,file);
            if(target.isFile())continue;
            File tmp=File.createTempFile("model-",null,dir);
            try {
                try(InputStream in=getAssets().open("models/"+file)){
                    java.nio.file.Files.copy(in,tmp.toPath(),java.nio.file.StandardCopyOption.REPLACE_EXISTING);
                }
                java.nio.file.Files.move(tmp.toPath(),target.toPath(),java.nio.file.StandardCopyOption.ATOMIC_MOVE);
            } finally {java.nio.file.Files.deleteIfExists(tmp.toPath());}
        }
        return dir;
    }
    private PlateEngine scanner() throws Exception{
        return scanner(current);
    }
    private PlateEngine scanner(Recognizer recognizer) throws Exception{
        if(engine==null)engine=new PlateEngine(modelDirectory(),recognizer.file(),recognizer.alphabet());
        else engine.selectRecognitionModel(recognizer.file(),recognizer.alphabet());
        engine.configure(rules);
        return engine;
    }
    private static String numbers(List<Plate> items){
        List<String> values=new ArrayList<>();
        for(Plate p:items){
            String value=p.rawNumber.isEmpty()?"未读出":p.rawNumber;
            values.add(value+" · "+p.status()+(p.ctcFallback?" · "+p.fallbackNote():""));
        }
        return values.isEmpty()?"未定位到车牌":TextUtils.join("\n",values);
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
                report=numbers(scanner().originalPhoto(pixels,photo.getWidth(),photo.getHeight()));
            }catch(Exception|LinkageError|OutOfMemoryError e){
                report="原版识别失败，请重试";
            }
            String original=report;
            runOnUiThread(()->{
                button.setEnabled(true);button.setAlpha(1f);
                if(id!=generation||held!=photo||!review||isFinishing()||isDestroyed())return;
                hint.setVisibility(View.GONE);
                new AlertDialog.Builder(this).setTitle("同一张照片的识别结果")
                    .setMessage(current.name()+"\n"+numbers(plates)+"\n\n原版 CNN + CTC\n"+original+
                        "\n\n两组均显示识别流程的结果，不含手动修正。多块车牌的顺序可能不同，请对照原图核对。")
                    .setPositiveButton("知道了",null).show();
            });
        });
    }
    private void updateCollectButton(){
        String value=plates.isEmpty()?"":edits.getOrDefault(selected,plates.get(selected).number);
        boolean saved=sampleID!=null&&samples.items.stream().anyMatch(item->
            sampleID.equals(item.optString("id"))&&current.name().equals(item.optString("model"))&&SampleCollection.containsNumber(item,value));
        collectButton.setText(saved?"已采集":"加入采集");
        collectButton.setEnabled(!saved);
    }
    private void compareRow(String note,int color){
        LinearLayout row=row();
        TextView msg=label(note,13,color,false);
        msg.setGravity(Gravity.CENTER_VERTICAL);
        add(row,msg,0,M,1);
        collectButton=label("",14,MINT,true);
        updateCollectButton();
        collectButton.setOnClickListener(v->{
            Plate plate=plates.isEmpty()?null:plates.get(selected);
            String value=plate==null?"":edits.getOrDefault(selected,plate.number);
            sampleID=samples.collect(held,plate,title.getText().toString(),current.name(),current.weights(),value,null,plates);
            v.setEnabled(false);
        });
        add(row,collectButton,78,M,0);
        if(BuildConfig.LPR_REFERENCE && !current.id().equals("cnn_ctc_ref")) {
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
        if(picking||!modelButton.isEnabled())return;
        picking=true;stop();
        try{open.launch("image/*");}
        catch(ActivityNotFoundException e){picking=false;if(!review)showCamera();toast("未找到图片选择器");}
    }
    private void readPhoto(Uri uri){
        stop();clearPhoto();review=true;disable(modelButton,true);
        preview.setVisibility(View.GONE);prompt.setVisibility(View.GONE);
        footer.removeAllViews();title.setText("相册识别");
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
                runOnUiThread(()->{if(id==generation){overlay.result(b,Collections.emptyList(),0);hint.setText("正在识别车牌…");}});
                loadPixels(b);
                List<Plate> found=scanner().scan(pixels,b.getWidth(),b.getHeight(),false);
                runOnUiThread(()->{if(id==generation)savePhoto(b,found,ScanHistory.ALBUM);});
            }catch(Exception|LinkageError|OutOfMemoryError e){
                runOnUiThread(()->{if(id==generation){displayModel();hint.setText("图片读取或识别失败，请换一张照片");}});
            }
        });
    }
    private void savePhoto(Bitmap frame,List<Plate> found,String source){
        photoEntries.clear();
        photoEntries.addAll(history.add(frame,found,source,current.name(),current.weights()));
        sampleID=samples.photo(frame,found,source,current);
        showResults(frame,found,0,source);
    }
    private void showResults(Bitmap photo,List<Plate> results,int index,String source){
        stop();review=true;displayModel();held=photo;plates=results;selected=index;edits.clear();
        preview.setVisibility(View.GONE);prompt.setVisibility(View.GONE);
        title.setText(source);hint.setVisibility(View.GONE);collectionStatus();render();
    }
    private void render(){
        footer.removeAllViews();overlay.result(held,plates,selected);
        if(plates.isEmpty()){
            add(footer,label("未定位到车牌",20,WHITE,true),M,52,0);
            compareRow("请靠近车牌，避开反光和遮挡",MUTED);
        }else{
            Plate p=plates.get(selected);String value=edits.containsKey(selected)?edits.get(selected):p.number;
            LinearLayout meta=row();
            String color=p.color.isEmpty() ? "未提供底色" : p.color;
            String state=edits.containsKey(selected)?"原始"+p.status():p.status();
            TextView type=label(color+" · "+(p.doubleRow?"双层":"单层")+" · "+state,14,p.plausible()?MINT:0xffffc972,true);
            type.setSingleLine(true);
            type.setAutoSizeTextTypeUniformWithConfiguration(9,14,1,TypedValue.COMPLEX_UNIT_SP);
            type.setGravity(Gravity.CENTER_VERTICAL);add(meta,type,0,M,1);
            if(plates.size()>1){
                TextView prev=label("上一块",14,WHITE,false),next=label("下一块",14,WHITE,false);
                prev.setOnClickListener(v->{selected=(selected+plates.size()-1)%plates.size();render();});
                next.setOnClickListener(v->{selected=(selected+1)%plates.size();render();});
                add(meta,prev,58,M,0);add(meta,label((selected+1)+" / "+plates.size(),14,MUTED,false),46,M,0);add(meta,next,58,M,0);
            }
            add(footer,meta,M,48,0);
            LinearLayout line=row();line.setBackground(fill(PANEL,17));line.setPadding(dp(12),0,dp(8),0);
            ImageView crop=new ImageView(this);
            crop.setImageBitmap(ScanHistory.thumbnail(held,p));
            crop.setPadding(0,0,dp(6),0);
            add(line,crop,82,48,0);
            TextView number=label(value.isEmpty()?"未读出":value,31,WHITE,true);
            number.setGravity(Gravity.CENTER_VERTICAL);number.setSingleLine(true);number.setLetterSpacing(.04f);
            number.setAutoSizeTextTypeUniformWithConfiguration(15,32,1,TypedValue.COMPLEX_UNIT_SP);
            number.setOnClickListener(v->edit(value));add(line,number,0,62,1);
            TextView edit=label("修正",15,MUTED,false);edit.setOnClickListener(v->edit(value));add(line,edit,50,50,0);
            TextView copyButton=button("复制",true,v->copy(value));
            copyButton.setEnabled(!value.isEmpty());
            add(line,copyButton,65,44,0);
            add(footer,line,M,72,0);
            boolean corrected=!p.rawNumber.equals(p.number);
            String note=edits.containsKey(selected)?"已手动修正":p.ctcFallback?
                p.fallbackNote()+(corrected?"，第二位 0 按 O 显示，请核对":"，请核对号码和底色"):
                corrected?"第二位 0 按字母 O 显示，请核对":
                p.stableCandidate()?"请对照原图核对号码":"请仔细核对，可点号码修正";
            compareRow(note,p.stableCandidate()&&!corrected&&!p.ctcFallback?MUTED:0xffffc972);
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
            .setNegativeButton("取消",null).setNeutralButton("恢复原值",(a,b)->{edits.remove(selected);saveEdit(plates.get(selected).number);render();})
            .setPositiveButton("确定",null).create();
        d.show();d.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
            String edited=Plate.clean(field.getText().toString());
            if(!edited.matches("[A-Z0-9一-龥]{5,10}")){field.setError("请输入 5 至 10 位汉字、字母或数字");return;}
            edits.put(selected,edited);saveEdit(edited);d.dismiss();render();
        });
    }
    private void saveEdit(String number){
        if(selected<photoEntries.size())history.edit(photoEntries.get(selected),number);
    }
    void copy(String text){
        ClipData clip=ClipData.newPlainText("车牌号",text);
        PersistableBundle extras=new PersistableBundle();extras.putBoolean("android.content.extra.IS_SENSITIVE",true);
        clip.getDescription().setExtras(extras);
        getSystemService(android.content.ClipboardManager.class).setPrimaryClip(clip);
        if(Build.VERSION.SDK_INT<33)toast("车牌号已复制");
    }
    private void toast(String message){Toast.makeText(this,message,Toast.LENGTH_SHORT).show();}
    @Override protected void onResume(){
        super.onResume();active=true;
        if(current!=null&&!review&&!picking&&(feed==null||fromSettings)){fromSettings=false;showCamera();}
    }
    @Override protected void onPause(){active=false;if(!review)stop();super.onPause();}
    @Override protected void onStop(){if(samples!=null)samples.resetSession();super.onStop();}
    @Override protected void onDestroy(){
        stop();clearPhoto();
        worker.execute(()->{pixels=null;if(engine!=null)try{engine.close();}catch(Exception ignored){}});
        if(history!=null)history.close();
        worker.shutdown();super.onDestroy();
    }
}
