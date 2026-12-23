package dev.higgs.lpr;

import dev.higgs.lpr.engine.Rules;
import java.util.*;
import org.junit.Test;
import static org.junit.Assert.*;

public class RuleSettingsTest {
    @Test public void defaultsAndDependentRanges() {
        Map<String,Integer> values=new HashMap<>();
        for (Rules.Field field : Rules.FIELDS) {
            assertNull(values.put(field.key(), field.initial()));
            assertTrue(field.low() <= field.initial() && field.initial() <= field.high());
        }
        assertNull(RuleSettings.conflict(values));
        values.put("checkMargin",values.get("margin"));
        assertNotNull(RuleSettings.conflict(values));
        values.put("checkMargin",values.get("margin")+1);
        assertNull(RuleSettings.conflict(values));
        values.put("minDetection",values.get("stableDetection")+1);
        assertNotNull(RuleSettings.conflict(values));
    }
}
