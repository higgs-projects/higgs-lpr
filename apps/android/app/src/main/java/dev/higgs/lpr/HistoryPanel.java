package dev.higgs.lpr;

import android.app.AlertDialog;
import android.app.Dialog;
import android.graphics.Color;
import android.text.*;
import android.util.TypedValue;
import android.view.*;
import android.widget.*;
import dev.higgs.lpr.ScanHistory.Entry;
import java.text.SimpleDateFormat;
import java.util.*;
import static dev.higgs.lpr.MainActivity.*;

/** Scrollable rail above the preview and the full, device-local recognition history. */
final class HistoryPanel {
    private final MainActivity host;
    private final ScanHistory history;
    private final ScrollView rail;
    private final LinearLayout cards;
    private final SimpleDateFormat date=new SimpleDateFormat("yyyy-MM-dd HH:mm",Locale.getDefault());
    private boolean expanded=true;
    private TextView counter;
    private int frameHeight;

    HistoryPanel(MainActivity host,ScanHistory history,FrameLayout stage){
        this.host=host;
        this.history=history;
        rail=new ScrollView(host);
        cards=column();
        rail.addView(cards,new ScrollView.LayoutParams(M,W));
        rail.setVerticalScrollBarEnabled(false);
        rail.setVisibility(View.GONE);
        FrameLayout.LayoutParams params=new FrameLayout.LayoutParams(dp(112),W,Gravity.END|Gravity.BOTTOM);
        params.setMargins(0,0,dp(10),dp(10));
        stage.addView(rail,params);
        stage.addOnLayoutChangeListener((v,l,t,r,b,ol,ot,or,ob)->{
            frameHeight=b-t;
            resize();
        });
    }
    private int dp(float v){return host.dp(v);}
    private LinearLayout column(){
        LinearLayout group=new LinearLayout(host);
        group.setOrientation(LinearLayout.VERTICAL);
        group.setGravity(Gravity.CENTER_HORIZONTAL);
        return group;
    }
    void attach(TextView caption){
        counter=caption;
        counter.setOnClickListener(v->{expanded=!expanded;resize();});
        refresh();
    }
    void hide(){
        counter=null;
        rail.setVisibility(View.GONE);
    }
    private void resize(){
        if(counter==null)return;
        int count=history.recent.size();
        counter.setEnabled(count>0);
        counter.setTextColor(count==0?MUTED:MINT);
        counter.setText(count==0?"对准车牌，保持稳定":"已扫 "+count+(expanded?"  收起":"  展开"));
        rail.setVisibility(count>0&&expanded?View.VISIBLE:View.GONE);
        if(count==0)return;
        int shown=Math.min(count,Math.max(1,(int)(frameHeight*.38f/dp(68))));
        ViewGroup.LayoutParams params=rail.getLayoutParams();
        int target=shown*(dp(62)+dp(6))-dp(6);
        if(params.height!=target){params.height=target;rail.setLayoutParams(params);}
    }
    private ImageView thumbnail(Entry entry){
        ImageView image=new ImageView(host);
        image.setScaleType(ImageView.ScaleType.FIT_CENTER);
        image.setImageBitmap(entry.thumbnail());
        return image;
    }
    private View card(Entry entry){
        LinearLayout card=column();
        card.setGravity(Gravity.CENTER);
        card.setBackground(host.fill(0xf00b1921,11));
        host.add(card,thumbnail(entry),102,32,0);
        TextView text=host.label(entry.number,15,WHITE,true);
        text.setSingleLine(true);
        text.setAutoSizeTextTypeUniformWithConfiguration(10,15,1,TypedValue.COMPLEX_UNIT_SP);
        host.add(card,text,M,22,0);
        card.setOnClickListener(v->{
            if(!host.beginHistory())return;
            detail(entry,history.recent,()->{host.endHistory();refresh();});
        });
        card.setFocusable(true);
        card.setContentDescription("核对 "+entry.number);
        LinearLayout.LayoutParams params=new LinearLayout.LayoutParams(M,dp(62));
        params.bottomMargin=dp(6);
        card.setLayoutParams(params);
        return card;
    }
    private void highlight(){
        if(cards.getChildCount()==0)return;
        android.graphics.drawable.GradientDrawable bg=host.fill(0xf00b1921,11);
        bg.setStroke(dp(1),MINT);
        cards.getChildAt(0).setBackground(bg);
    }
    private void refresh(){
        cards.removeAllViews();
        for(Entry entry:history.recent)cards.addView(card(entry));
        highlight();
        resize();
    }
    void insert(Entry entry){
        if(cards.getChildCount()>0)cards.getChildAt(0).setBackground(host.fill(0xf00b1921,11));
        View view=card(entry);
        cards.addView(view,0);
        if(cards.getChildCount()>ScanHistory.VISIBLE_LIMIT)cards.removeViewAt(cards.getChildCount()-1);
        highlight();
        resize();
        rail.scrollTo(0,0);
        view.setPivotX(dp(112));view.setScaleX(1.18f);view.setScaleY(1.18f);view.setAlpha(0);
        view.animate().alpha(1).scaleX(1).scaleY(1).setDuration(220).start();
    }
    private Dialog page(LinearLayout body,String title,TextView action){
        Dialog dialog=new Dialog(host,R.style.AppTheme);
        page(dialog,body,title,action);
        return dialog;
    }
    private void page(Dialog dialog,LinearLayout body,String title,TextView action){
        dialog.setTitle(title);
        body.setBackgroundColor(INK);
        body.setPadding(dp(16),dp(6),dp(16),dp(16));
        LinearLayout header=host.row();
        TextView back=host.label("‹  返回",16,MINT,false);
        back.setOnClickListener(v->dialog.dismiss());
        host.add(header,back,68,48,0);
        host.add(header,host.label(title,18,WHITE,true),0,48,1);
        host.add(header,action,68,48,0);
        host.add(body,header,M,58,0);
        dialog.setContentView(body);
    }
    void show(){
        if(!host.beginHistory())return;
        BaseAdapter adapter=new BaseAdapter(){
            @Override public int getCount(){return history.records.size();}
            @Override public Entry getItem(int i){return history.records.get(i);}
            @Override public long getItemId(int i){return i;}
            @Override public View getView(int i,View reuse,ViewGroup parent){
                Entry item=getItem(i);
                LinearLayout row=host.row(),text=column();
                row.setPadding(dp(12),dp(9),dp(12),dp(9));
                host.add(row,thumbnail(item),82,46,0);
                host.add(row,new Space(host),8,1,0);
                TextView number=host.label(item.number.isEmpty()?"未读出":item.number,17,WHITE,true);
                String problem=item.problem==null?"":item.number.equals(item.original)?item.problem:"已修正";
                TextView meta=host.label((problem.isEmpty()?"":problem+" · ")+item.source+" · "+date.format(new Date(item.time)),12,problem.isEmpty()?MUTED:0xffffc972,false);
                for(TextView label:new TextView[]{number,meta}) {
                    label.setGravity(Gravity.CENTER_VERTICAL);
                    label.setSingleLine(true);
                    label.setAutoSizeTextTypeUniformWithConfiguration(9,label==number?17:12,1,TypedValue.COMPLEX_UNIT_SP);
                    host.add(text,label,M,25,0);
                }
                host.add(row,text,0,W,1);
                host.add(row,host.label("›",22,MUTED,false),16,48,0);
                return row;
            }
        };
        LinearLayout body=column();
        TextView clear=host.label("清空",16,MINT,false);
        Dialog dialog=page(body,"识别历史",clear);
        TextView collect=host.label("样本采集   ›",16,MINT,true);
        collect.setOnClickListener(v->collection());
        host.add(body,collect,M,48,0);
        ListView list=new ListView(host);
        list.setBackground(host.fill(PANEL,16));
        list.setClipToOutline(true);
        list.setDivider(new android.graphics.drawable.ColorDrawable(0xff32424c));
        list.setDividerHeight(1);
        list.setAdapter(adapter);
        host.add(body,list,M,W,0);
        TextView empty=host.label("暂无识别记录",16,MUTED,false);
        host.add(body,empty,M,86,0);
        list.setEmptyView(empty);
        TextView note=host.label("仅本机保留最近 200 条记录和压缩照片",13,MUTED,false);
        host.add(body,note,M,52,0);
        list.setOnItemClickListener((l,v,i,id)->detail(history.records.get(i),history.records,adapter::notifyDataSetChanged));
        dialog.setOnDismissListener(d->{host.endHistory();refresh();});
        dialog.show();
        dialog.getWindow().setLayout(M,M);
        clear.setOnClickListener(v->{
            if(history.records.isEmpty())return;
            new AlertDialog.Builder(host).setTitle("清空本机全部识别记录和关联图片？")
                .setNegativeButton("取消",null).setPositiveButton("全部清空",(d,w)->{
                    history.clear();
                    adapter.notifyDataSetChanged();
                }).show();
        });
    }
    private void collection(){
        SampleCollection samples=host.samples;
        LinearLayout box=column();
        TextView clear=host.label("清空全部",14,MUTED,false);
        Dialog dialog=page(box,"样本采集",clear);
        Switch toggle=new Switch(host);
        toggle.setTextColor(WHITE);toggle.setTextSize(17);
        toggle.setText("自动采集");
        toggle.setChecked(samples.continuous);
        toggle.setOnCheckedChangeListener((b,on)->host.enableCollection(on));
        host.add(box,toggle,M,52,0);
        host.add(box,host.label("相册选图和拍照每张保存一份整车图，含未定位和识别失败的照片。实时扫描只保存复核通过的不同车牌。仅保存在本机，开关会记住上次选择。",13,MUTED,false),M,68,0);
        ListView list=new ListView(host);
        list.setBackground(host.fill(PANEL,16));
        BaseAdapter adapter=new BaseAdapter(){
            @Override public int getCount(){return samples.items.size();}
            @Override public org.json.JSONObject getItem(int i){return samples.items.get(i);}
            @Override public long getItemId(int i){return i;}
            @Override public View getView(int i,View reuse,ViewGroup parent){
                org.json.JSONObject row=getItem(i);
                LinearLayout line=host.row(),text=column();
                String value=row.optString("number");
                LinearLayout title=host.row();
                host.add(title,host.label(value.isEmpty()?"未读出":value,16,WHITE,true),0,34,1);
                boolean done=samples.exported(row);
                host.add(title,host.label(done?"已导出":"待导出",12,done?MUTED:MINT,false),60,34,0);
                host.add(text,title,M,34,0);
                String info=(row.has("problem")?row.optString("problem")+" · ":"")+row.optString("source")+(row.optBoolean("history")?" · 历史":"")+" · "+
                    row.optInt("width")+"×"+row.optInt("height");
                host.add(text,host.label(info+" · "+date.format(new Date(row.optLong("capturedAt"))),11,MUTED,false),M,28,0);
                host.add(line,text,0,68,1);
                TextView remove=host.label("删除",14,0xffff938b,false);
                remove.setEnabled(!samples.busy);
                remove.setOnClickListener(v->new AlertDialog.Builder(host).setTitle("删除这张采集照片？")
                    .setNegativeButton("取消",null).setPositiveButton("删除",(d,w)->samples.remove(Collections.singletonList(row))).show());
                host.add(line,remove,52,50,0);
                return line;
            }
        };
        list.setAdapter(adapter);host.add(box,list,M,0,1);
        TextView summary=host.label("",13,MUTED,false);
        host.add(box,summary,M,54,0);
        TextView export=host.label("",16,INK,true);
        export.setBackground(host.fill(MINT,16));
        host.add(box,export,M,52,0);
        export.setOnClickListener(v->samples.chooseFolder());
        TextView cleanup=host.label("",15,MINT,false);
        host.add(box,cleanup,M,48,0);
        cleanup.setOnClickListener(v->new AlertDialog.Builder(host)
            .setTitle("清理 "+samples.exportedCount()+" 张已导出样本？")
            .setMessage("请先确认 ZIP 已在 Mac 打开。未导出样本、识别历史和导出的文件都会保留。")
            .setNegativeButton("取消",null).setPositiveButton("清理已导出",(d,w)->samples.cleanExported()).show());
        clear.setOnClickListener(v->new AlertDialog.Builder(host).setTitle("清空全部采集照片和记录？")
            .setMessage("包含 "+(samples.items.size()-samples.exportedCount())+" 张未导出样本，删除后无法恢复。")
            .setNegativeButton("取消",null).setPositiveButton("全部删除",(d,w)->samples.remove(new ArrayList<>(samples.items))).show());
        samples.changed=()->{
            adapter.notifyDataSetChanged();
            toggle.setChecked(samples.continuous);
            int done=samples.exportedCount(),waiting=samples.items.size()-done;
            summary.setText("待导出 "+waiting+" 张  ·  已导出 "+done+" 张\n选一次文件夹，每包最多 "+SampleExports.LIMIT+" 张，包含照片与号码");
            export.setText(samples.busy?samples.progress:waiting==0?"暂无待导出样本":
                "导出 "+waiting+" 张  ·  "+SampleExports.parts(waiting)+" 个 ZIP");
            export.setEnabled(!samples.busy&&waiting>0);
            export.setAlpha(export.isEnabled()?1:.55f);
            cleanup.setText("清理已导出样本（"+done+"）");
            cleanup.setEnabled(!samples.busy&&done>0);
            cleanup.setAlpha(cleanup.isEnabled()?1:.45f);
            clear.setEnabled(!samples.busy&&!samples.items.isEmpty());
            clear.setAlpha(clear.isEnabled()?1:.45f);
        };
        samples.changed.run();
        dialog.setOnDismissListener(d->samples.changed=()->{});
        dialog.show();dialog.getWindow().setLayout(M,M);
    }
    private void detail(Entry entry,List<Entry> entries,Runnable done){
        Dialog dialog=new Dialog(host,R.style.AppTheme);
        dialog.setOnDismissListener(d->done.run());
        showEntry(dialog,entry,entries,null);
        dialog.getWindow().setLayout(M,M);
        dialog.getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_HIDDEN
            |WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
    }
    private void showEntry(Dialog dialog,Entry entry,List<Entry> entries,android.graphics.Bitmap prefetched){
        LinearLayout box=column();
        TextView save=host.label("完成",16,MINT,false);
        int index=entries.indexOf(entry);
        page(dialog,box,"核对车牌  "+(index+1)+"/"+entries.size(),save);
        host.add(box,host.label(entry.source+" · "+date.format(new Date(entry.time)),13,MUTED,false),M,32,0);
        Finder scene=new Finder(host);
        scene.setBackground(host.fill(PANEL,18));
        scene.setClipToOutline(true);
        FrameLayout photos=new FrameLayout(host);
        Finder adjacent=new Finder(host);
        adjacent.setVisibility(View.INVISIBLE);
        photos.addView(adjacent);
        photos.addView(scene);
        host.add(box,photos,M,0,1);
        host.add(box,new Space(host),1,12,0);
        host.add(box,thumbnail(entry),M,54,0);
        if(entry.problem!=null)host.add(box,host.label("原始结果 · "+entry.problem,14,0xffffc972,true),M,26,0);
        TextView meta=host.label(entry.model+" · "+entry.info,13,MUTED,false);
        host.add(box,meta,M,46,0);
        EditText value=new EditText(host);
        value.setSingleLine(true);value.setTextSize(22);
        value.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS|InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        value.setHint("未读出，点此修正");
        value.setText(entry.number);
        value.setSelection(entry.number.length());
        value.setBackgroundColor(Color.TRANSPARENT);
        value.setTextColor(WHITE);
        value.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
        LinearLayout actions=host.row();
        actions.setPadding(dp(10),0,dp(6),0);
        actions.setBackground(host.fill(PANEL,16));
        TextView copy=host.label("复制",16,MINT,true),remove=host.label("删除",15,0xffff938b,false);
        host.add(actions,value,0,56,1);
        host.add(actions,copy,54,48,0);
        host.add(actions,remove,54,48,0);
        host.add(box,actions,M,66,0);
        TextView collect=host.label("加入采集 · 历史压缩图",16,MINT,true);
        collect.setEnabled(false);
        host.add(box,collect,M,48,0);
        scene.onPageSwipe(new Finder.PageSwipe(){
            Entry neighbor;
            android.graphics.Bitmap preview;
            boolean settling;

            public void drag(float distance){
                if(settling)return;
                int width=photos.getWidth();
                int next=entries.indexOf(entry)+(distance<0?1:-1);
                Entry target=distance!=0 && next>=0 && next<entries.size()?entries.get(next):null;
                if(target!=neighbor){
                    neighbor=target;
                    preview=null;
                    adjacent.setVisibility(View.INVISIBLE);
                    if(target!=null)history.load(target,image->{
                        if(neighbor!=target || box.getParent()==null)return;
                        preview=image;
                        android.graphics.Bitmap bitmap=image!=null?image:target.thumbnail();
                        if(bitmap!=null){
                            adjacent.result(bitmap,image!=null?target.outline(image):Collections.emptyList(),0);
                            adjacent.setVisibility(View.VISIBLE);
                        }
                    });
                }
                float offset=Math.max(-width,Math.min(width,distance));
                if(target==null)offset*=0.22f;
                scene.setTranslationX(offset);
                adjacent.setTranslationX(offset+(distance<0?width:-width));
            }

            public void release(int direction){
                if(settling)return;
                float offset=scene.getTranslationX();
                int next=entries.indexOf(entry)+direction;
                Entry target=direction!=0 && next>=0 && next<entries.size()?entries.get(next):null;
                String raw=value.getText().toString();
                String edit=dev.higgs.lpr.engine.Plate.clean(raw);
                if(target!=null && !entry.number.equals(raw) && !edit.matches("[A-Z0-9一-龥]{5,10}")){
                    value.setError("请输入 5 至 10 位汉字、字母或数字");
                    target=null;
                }
                if(target==null && offset==0)return;
                final Entry destination=target;
                settling=true;
                float end=target==null?0:-direction*photos.getWidth();
                adjacent.animate().translationX(adjacent.getTranslationX()+end-offset).setDuration(190).start();
                scene.animate().translationX(end).setDuration(190).withEndAction(()->{
                    settling=false;
                    if(destination!=null && dialog.isShowing()){
                        if(!entry.number.equals(raw))history.edit(entry,edit);
                        showEntry(dialog,destination,entries,destination==neighbor?preview:null);
                    }
                }).start();
            }
        });
        if(!dialog.isShowing())dialog.show();
        java.util.function.Consumer<android.graphics.Bitmap> display=image->{
            if(!dialog.isShowing() || box.getParent()==null)return;
            if(image!=null){
                List<dev.higgs.lpr.engine.Plate> plates=entry.outline(image);
                scene.result(image,plates,0);
                collect.setEnabled(true);
                collect.setOnClickListener(v->host.samples.collect(image,plates.isEmpty()?null:plates.get(0),
                    entry.source,entry.model,entry.weights,dev.higgs.lpr.engine.Plate.clean(value.getText().toString()),entry));
            }
            else {
                android.graphics.Bitmap crop=entry.thumbnail();
                if(crop!=null)scene.result(crop,Collections.emptyList(),0);
                meta.setText("大图不可用");
            }
        };
        if(prefetched!=null)display.accept(prefetched);else history.load(entry,display);
        remove.setOnClickListener(v->
            new AlertDialog.Builder(host).setTitle("删除这条识别记录？").setNegativeButton("取消",null)
                .setPositiveButton("删除",(d,w)->{history.remove(entry);dialog.dismiss();}).show());
        for(TextView action:new TextView[]{copy,save}){
            action.setOnClickListener(v->{
                String result=dev.higgs.lpr.engine.Plate.clean(value.getText().toString());
                if(!result.matches("[A-Z0-9一-龥]{5,10}")){value.setError("请输入 5 至 10 位汉字、字母或数字");return;}
                history.edit(entry,result);
                if(action==copy)host.copy(result);
                dialog.dismiss();
            });
        }
    }
}
