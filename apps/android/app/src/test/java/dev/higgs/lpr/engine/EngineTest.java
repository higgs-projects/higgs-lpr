package dev.higgs.lpr.engine;

import java.util.Map;
import org.junit.Test;
import static org.junit.Assert.*;

public class EngineTest {
    @Test public void nativeRulesUseValidatedIntegersInSchemaOrder(){
        Rules rules=new Rules(Map.of("frames",2,"minDetection",99,"correctZero",0));
        int[] values=rules.nativeValues();
        for(int i=0;i<values.length;i++){
            var field=Rules.FIELDS.get(i);
            int expected=switch(field.key()){case "frames"->2;case "correctZero"->0;default->field.initial();};
            assertEquals(expected,values[i]);
        }
    }
    @Test public void nativeResultsKeepOriginalAndDisplayNumber(){
        var plate=new Plate("粤OA0069","粤0A0069","蓝牌",new float[8],.96f,.99f,.9f,false,true,0,4);
        assertEquals("粤0A0069",plate.rawNumber);
        assertEquals("粤OA0069",plate.number);
        assertEquals("识别正常",plate.status());
        assertTrue(plate.plausible());
        assertTrue(plate.ctcFallback);
        assertEquals("原版 CNN + CTC 格式补读",plate.fallbackNote());
    }
}
