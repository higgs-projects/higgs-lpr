import dev.higgs.lpr.engine.PlateEngine;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.io.File;


/** Private child process of training.checks.mobile_parity. The pipe carries predictions, never redirect it to a log. */
public class Parity {
    public static void main(String[] args) throws Exception {
        try (var engine = new PlateEngine(new File(args[0]),args[1],null);
             var in = new DataInputStream(new BufferedInputStream(System.in))) {
            engine.configure(dev.higgs.lpr.engine.Rules.DEFAULT);
            int[] blank=new int[160*64];
            var live=engine.scanLive(blank,160,64,1000,false);
            if(live.plate()!=null || live.preview()!=null || live.mismatch() || engine.hits()!=0 ||
               engine.hasNewPlate(blank,160,64))throw new AssertionError("Blank live frame");
            engine.reset(true);
            engine.reset(false);
            while (true) {
                int w = Integer.reverseBytes(in.readInt());
                int h = Integer.reverseBytes(in.readInt());
                if (w == 0) {
                    if (h == 0) return;
                    engine.selectRecognitionModel(args[h],null);
                    continue;
                }
                if (w < 2 || h < 2 || w > 4096 || h > 4096) throw new IllegalArgumentException("frame");
                int[] pixels = new int[w*h];
                ByteBuffer.wrap(in.readNBytes(4*w*h)).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(pixels);
                var results = engine.scan(pixels, w, h, false);
                StringBuilder output = new StringBuilder().append(results.size());
                if (!results.isEmpty()) {
                    var first = results.get(0);
                    int color = first.color.isEmpty() ? 0 : first.color.codePointAt(0);
                    output.append(" ").append(color).append(" ").append(first.doubleRow ? 1 : 0);
                    first.number.codePoints().forEach(c -> output.append(" ").append(c));
                }
                System.out.println(output);
            }
        }
    }
}
