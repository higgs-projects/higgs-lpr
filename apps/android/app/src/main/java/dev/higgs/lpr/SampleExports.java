package dev.higgs.lpr;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.security.*;
import java.util.*;

/** A checkpoint lists only stable sample IDs. The ZIP format sent to the Mac is unchanged. */
final class SampleExports {
    static final int LIMIT=250;
    private final Path index;
    private Set<String> saved;

    SampleExports(File root) throws IOException {
        index=new File(root,"exported.ids").toPath();
        saved=Files.exists(index)?new HashSet<>(Files.readAllLines(index,StandardCharsets.UTF_8)):new HashSet<>();
    }

    Set<String> ids(){return Collections.unmodifiableSet(saved);}
    static int parts(int count){return (count+LIMIT-1)/LIMIT;}

    private void replace(Set<String> next) throws IOException {
        Path temp=index.resolveSibling("exported.part");
        Files.write(temp,next,StandardCharsets.UTF_8);
        Files.move(temp,index,StandardCopyOption.REPLACE_EXISTING,StandardCopyOption.ATOMIC_MOVE);
        saved=next;
    }
    void forget(Collection<String> ids) throws IOException {
        Set<String> next=new HashSet<>(saved);
        if(next.removeAll(ids))replace(next);
    }

    interface Destination {
        void save(String name,List<CaptureArchive.Item> part) throws IOException;
    }
    interface Progress {
        void saved(int part,int total,Set<String> ids);
    }

    void export(List<CaptureArchive.Item> snapshot,Destination destination,Progress progress) throws IOException {
        List<CaptureArchive.Item> pending=new ArrayList<>();
        Set<String> seen=new HashSet<>(saved);
        for(CaptureArchive.Item row:snapshot)if(seen.add(row.id()))pending.add(row);
        String prefix="Higgs-"+System.currentTimeMillis()+"-"+UUID.randomUUID().toString().substring(0,8);
        int count=parts(pending.size());
        for(int i=0;i<count;i++){
            List<CaptureArchive.Item> batch=pending.subList(i*LIMIT,Math.min(pending.size(),(i+1)*LIMIT));
            String name=String.format(Locale.ROOT,"%s-%03d-of-%03d.zip",prefix,i+1,count);
            destination.save(name,batch);
            Set<String> next=new HashSet<>(saved);
            for(CaptureArchive.Item item:batch)next.add(item.id());
            replace(next);
            progress.saved(i+1,count,ids());
        }
    }

    static MessageDigest checksum(){
        try {return MessageDigest.getInstance("SHA-256");}
        catch(NoSuchAlgorithmException e){throw new AssertionError(e);}
    }
    static void verify(InputStream source,byte[] expected) throws IOException {
        if(source==null)throw new IOException("无法读回 ZIP");
        MessageDigest hash=checksum();
        byte[] buffer=new byte[128*1024];
        int n;
        while((n=source.read(buffer))!=-1)hash.update(buffer,0,n);
        if(!MessageDigest.isEqual(expected,hash.digest()))throw new IOException("ZIP 校验失败");
    }
}
