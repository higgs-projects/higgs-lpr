package dev.higgs.lpr;

import java.io.*;
import java.nio.file.Files;
import java.util.*;

/** Exercise the Android ZIP writer without a device. This fixture is a failed read. */
public class CaptureFixture {
    public static void main(String[] args) throws Exception {
        File root=new File(args[0]);
        byte[] photo=Files.readAllBytes(new File("tests/samples/ccpd-green.jpg").toPath());
        String id=UUID.randomUUID().toString(),sha=CaptureArchive.digest(photo);
        Files.write(new File(root,id+".jpg").toPath(),photo);
        String json="""
            {"id":"%s","platform":"android","source":"拍照识别","model":"CNN + CTC",
             "capturedAt":1800000000000,"history":false,"fallback":false,
             "predicted":"","number":"","color":"","doubleRow":false,"corners":[],
             "width":720,"height":1160,"sha256":"%s"}
            """.formatted(id,sha);
        CaptureArchive.write(new FileOutputStream(new File(root,"android.zip")),root,
            List.of(new CaptureArchive.Item(id,json,sha)));
    }
}
