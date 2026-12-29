import dev.higgs.lpr.engine.*;
import java.awt.image.BufferedImage;
import javax.imageio.ImageIO;
import java.nio.file.*;
import java.util.*;

public class ScanFolder {
    public static void main(String... args) throws Exception {
        if(args.length<2) throw new IllegalArgumentException("ScanFolder <models> <images> [quick]");
        boolean quick=args.length>2;
        try(PlateEngine engine=new PlateEngine(new java.io.File(args[0]),"recog.onnx",null);
            var files=Files.list(Path.of(args[1]))) {
            for(Path path:files.filter(Files::isRegularFile).sorted().toList()) {
                BufferedImage im=ImageIO.read(path.toFile()); if(im==null) continue;
                int w=im.getWidth(),h=im.getHeight();
                int[] data=im.getRGB(0,0,w,h,null,0,w);
                var results=engine.scan(data,w,h,quick);
                System.out.printf("%s  %dx%d  %d%n",path.getFileName(),w,h,results.size());
                for(var p:results) System.out.printf("  %s %s %s det=%.3f avg=%.3f min=%.3f @%.0f,%.0f%n",
                    p.number,p.color,p.doubleRow?"双层":"单层",p.detection,p.mean,p.weakest,p.centerX(),p.centerY());
            }
            if (!engine.scan(new int[640*480],640,480,quick).isEmpty()) throw new AssertionError("False positive on blank");
            System.out.println("Blank frame: OK");
        }
    }
}
