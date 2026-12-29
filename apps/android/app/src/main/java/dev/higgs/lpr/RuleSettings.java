package dev.higgs.lpr;

import android.app.AlertDialog;
import android.content.SharedPreferences;
import android.view.Gravity;
import android.widget.*;
import dev.higgs.lpr.engine.Rules;
import java.util.*;
import java.util.function.Consumer;
import static dev.higgs.lpr.MainActivity.*;

/** Draft values never reach the serial inference worker before Save. */
final class RuleSettings {
    private final MainActivity host;
    private final SharedPreferences preferences;
    private final Map<String,Integer> draft = new HashMap<>();
    private final LinearLayout rows;

    RuleSettings(MainActivity host) {
        this.host = host;
        preferences = host.getSharedPreferences("inference.rules.v1", MainActivity.MODE_PRIVATE);
        Map<String,?> saved = preferences.getAll();
        for (Rules.Field field : Rules.FIELDS) draft.put(field.key(), field.read(saved));
        if (conflict(draft) != null) defaults();
        rows = new LinearLayout(host);
        rows.setOrientation(LinearLayout.VERTICAL);
        rows.setPadding(host.dp(18),host.dp(8),host.dp(18),host.dp(20));
        rows.setBackgroundColor(INK);
    }

    Rules load() { return new Rules(draft); }

    private void defaults() {
        for (Rules.Field field : Rules.FIELDS) draft.put(field.key(), field.initial());
    }

    static String conflict(Map<String,Integer> values) {
        for (Rules.Field field : Rules.FIELDS) {
            if (field.floor().isEmpty()) continue;
            int value = values.get(field.key()), floor = values.get(field.floor());
            if (value < floor + field.gap()) {
                for (Rules.Field other : Rules.FIELDS) if (other.key().equals(field.floor()))
                    return "请调高「"+field.title()+"」或调低「"+other.title()+"」";
            }
        }
        return null;
    }

    void show(Consumer<Rules> save, Runnable close) {
        ScrollView scroll = new ScrollView(host);
        scroll.addView(rows);
        render();
        AlertDialog dialog = new AlertDialog.Builder(host).setTitle("识别设置").setView(scroll)
                .setNegativeButton("取消",null).setNeutralButton("恢复默认",null)
                .setPositiveButton("保存",null).create();
        dialog.setOnDismissListener(d -> close.run());
        dialog.show();
        dialog.getButton(AlertDialog.BUTTON_NEUTRAL).setOnClickListener(v -> {
            defaults();
            render();
        });
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v -> {
            String error = conflict(draft);
            if (error != null) { Toast.makeText(host,error,Toast.LENGTH_LONG).show(); return; }
            SharedPreferences.Editor editor = preferences.edit();
            draft.forEach(editor::putInt);
            editor.apply();
            save.accept(load());
            dialog.dismiss();
        });
    }

    private void render() {
        rows.removeAllViews();
        TextView info = host.label("本机所有模型共用。保存后从下一次扫描或新图片生效，已识别的照片和手动修正保持不变。降低阈值可能增加误识别。",14,MUTED,false);
        info.setGravity(Gravity.START);
        rows.addView(info);
        String group = "";
        for (Rules.Field field : Rules.FIELDS) {
            if (!group.equals(field.group())) {
                group = field.group();
                TextView heading = host.label(group,16,MINT,true);
                heading.setGravity(Gravity.START);
                heading.setPadding(0,host.dp(22),0,host.dp(12));
                rows.addView(heading);
            }
            int value = draft.get(field.key());
            if (field.unit().equals("bool")) {
                Switch toggle = new Switch(host);
                toggle.setText(field.title());
                toggle.setMinHeight(host.dp(48));
                toggle.setTextColor(WHITE);
                toggle.setChecked(value == 1);
                toggle.setOnCheckedChangeListener((v,on) -> draft.put(field.key(),on ? 1 : 0));
                rows.addView(toggle);
            } else {
                TextView label = host.label(display(field,value),15,WHITE,false);
                label.setGravity(Gravity.START);
                rows.addView(label);
                SeekBar slider = new SeekBar(host);
                slider.setContentDescription(field.title());
                slider.setMin(field.low());
                slider.setMax(field.high());
                slider.setProgress(value);
                slider.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
                    public void onProgressChanged(SeekBar bar,int progress,boolean user) {
                        draft.put(field.key(),progress);
                        label.setText(display(field,progress));
                    }
                    public void onStartTrackingTouch(SeekBar bar) {}
                    public void onStopTrackingTouch(SeekBar bar) {}
                });
                rows.addView(slider,M,host.dp(48));
            }
        }
    }

    private static String display(Rules.Field field,int value) {
        String formatted = field.unit().equals("x10") ? String.format(Locale.ROOT,"%.1f",value/10.0) : value+field.unit();
        return field.title()+"   "+formatted;
    }
}
