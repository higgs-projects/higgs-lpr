package dev.higgs.lpr;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.security.*;
import java.util.*;
import java.util.zip.*;

/** ZIP32 STORE, shared with the Apple exporter. JPEG data is already compressed. */
final class CaptureArchive {
    record Item(String id,String json,String digest) {}
    static String digest(byte[] data) {
        try {
            StringBuilder text=new StringBuilder();
            for(byte b:MessageDigest.getInstance("SHA-256").digest(data))
                text.append(Integer.toHexString(256+(b&255)).substring(1));
            return text.toString();
        } catch(NoSuchAlgorithmException e){throw new AssertionError(e);}
    }
    private static void entry(ZipOutputStream out,String name,byte[] data) throws IOException {
        ZipEntry item=new ZipEntry(name);
        CRC32 crc=new CRC32();
        crc.update(data);
        item.setMethod(ZipEntry.STORED);
        item.setSize(data.length);
        item.setCompressedSize(data.length);
        item.setCrc(crc.getValue());
        out.putNextEntry(item);
        out.write(data);
        out.closeEntry();
    }
    static void write(OutputStream output,File root,List<Item> items) throws IOException {
        try(ZipOutputStream out=new ZipOutputStream(new BufferedOutputStream(output))){
            StringJoiner array=new StringJoiner(",","[","]");
            for(Item item:items)array.add(item.json);
            String manifest="{\"schema\":\"higgs.capture/v1\",\"samples\":"+array+"}";
            entry(out,"samples.json",manifest.getBytes(StandardCharsets.UTF_8));
            for(Item item:items){
                String file=UUID.fromString(item.id).toString()+".jpg";
                byte[] data=java.nio.file.Files.readAllBytes(new File(root,file).toPath());
                if(!digest(data).equals(item.digest))throw new IOException("采集照片已损坏");
                entry(out,"images/"+file,data);
            }
        }
    }
}
