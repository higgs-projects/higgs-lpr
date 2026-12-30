package dev.higgs.lpr;

import android.content.SharedPreferences;
import android.content.res.AssetManager;
import org.json.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.stream.Collectors;

/** The build supplies the recognizer names and verified interfaces shared with iOS. */
record Recognizer(String id, String name, String file, String alphabet, String weights) {
    static final String PREFERENCE="recognizer.v2";

    static String savedId(SharedPreferences preferences) {
        if(preferences.contains(PREFERENCE))return preferences.getString(PREFERENCE,null);
        String legacy=preferences.getString("recognizer",null);
        if("clearlpr".equals(legacy))return "clearlpr_ref";
        if("spatial_attention".equals(legacy))return "clearlpr";
        return legacy;
    }

    static Recognizer load(AssetManager assets, List<Recognizer> choices, String saved)
            throws IOException, JSONException {
        JSONObject catalog;
        try (BufferedReader input=new BufferedReader(new InputStreamReader(
                assets.open("models/recognizers.json"), StandardCharsets.UTF_8))) {
            catalog=new JSONObject(input.lines().collect(Collectors.joining()));
        }
        JSONArray entries=catalog.getJSONArray("recognizers");
        String initial=catalog.getString("default");
        Recognizer fallback=null, preferred=null;
        for(int i=0;i<entries.length();i++){
            JSONObject item=entries.getJSONObject(i);
            JSONArray colors=item.getJSONArray("color_order");
            StringBuilder order=new StringBuilder();
            for(int j=0;j<colors.length();j++)order.append(colors.getString(j));
            String id=item.getString("recognizer");
            boolean colorsValid=id.equals("clearlpr_ref") ? colors.length()==0 :
                    colors.length()==5 && "黑蓝绿白黄".contentEquals(order);
            if(item.getInt("blank")!=0 || !colorsValid)
                throw new IOException("Incompatible recognition interface");
            Recognizer recognizer=new Recognizer(id,item.getString("name"),
                                             item.getString("file"),item.getString("alphabet"),item.optString("weights_sha256",null));
            choices.add(recognizer);
            if(recognizer.id.equals(initial))fallback=recognizer;
            if(recognizer.id.equals(saved))preferred=recognizer;
        }
        if(fallback==null)throw new IOException("Missing default recognizer");
        return preferred!=null ? preferred : fallback;
    }
}
