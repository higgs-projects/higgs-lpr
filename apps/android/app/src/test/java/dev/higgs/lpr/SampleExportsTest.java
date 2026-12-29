package dev.higgs.lpr;

import static org.junit.Assert.*;
import java.io.*;
import java.nio.file.Files;
import java.util.*;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class SampleExportsTest {
    @Rule public TemporaryFolder directory=new TemporaryFolder();

    private static CaptureArchive.Item row(){
        return new CaptureArchive.Item(UUID.randomUUID().toString(),"{}","");
    }
    private static List<CaptureArchive.Item> rows(int count){
        List<CaptureArchive.Item> result=new ArrayList<>();
        for(int i=0;i<count;i++)result.add(row());
        return result;
    }

    @Test public void exactBoundariesAndFrozenSnapshot() throws Exception {
        assertEquals(0,SampleExports.parts(0));
        assertEquals(1,SampleExports.parts(250));
        assertEquals(2,SampleExports.parts(251));
        assertEquals(4,SampleExports.parts(1000));
        SampleExports tracker=new SampleExports(directory.getRoot());
        List<CaptureArchive.Item> items=rows(501);
        List<Integer> sizes=new ArrayList<>();
        Set<String> names=new HashSet<>();
        CaptureArchive.Item extra=row();
        tracker.export(items,(name,part)->{
            if(sizes.isEmpty())items.add(0,extra);
            assertTrue(names.add(name));
            sizes.add(part.size());
        },(part,total,ids)->assertEquals(3,total));
        assertEquals(Arrays.asList(250,250,1),sizes);
        assertFalse(tracker.ids().contains(extra.id()));
        new SampleExports(directory.getRoot()).export(items,(name,part)->{
            assertEquals(Collections.singletonList(extra),part);
        },(part,total,ids)->assertEquals(502,ids.size()));
        new SampleExports(directory.getRoot()).export(items,(name,part)->fail("already exported"),(i,n,set)->fail());
    }

    @Test public void failedSecondPackageRetriesOnlyPending() throws Exception {
        File root=directory.getRoot();
        SampleExports tracker=new SampleExports(root);
        List<CaptureArchive.Item> items=rows(501);
        assertThrows(IOException.class,()->tracker.export(items,(name,batch)->{
            if(batch.get(0)==items.get(250))throw new IOException("simulated write error");
        },(i,total,ids)->assertEquals(1,i)));
        SampleExports restart=new SampleExports(root);
        assertEquals(250,restart.ids().size());
        assertFalse(restart.ids().contains(items.get(250).id()));
        List<CaptureArchive.Item> retried=new ArrayList<>();
        restart.export(items,(name,part)->retried.addAll(part),(i,total,ids)->{});
        assertEquals(items.subList(250,501),retried);
        restart.forget(Collections.singleton(items.get(0).id()));
        assertEquals(500,new SampleExports(root).ids().size());
    }

    @Test public void corruptedProviderOutputNeverGetsMarked() throws Exception {
        byte[] bytes={1,2,3};
        byte[] expected=SampleExports.checksum().digest(bytes);
        SampleExports.verify(new ByteArrayInputStream(bytes),expected);
        SampleExports state=new SampleExports(directory.getRoot());
        assertThrows(IOException.class,()->state.export(rows(1),(name,batch)->
            SampleExports.verify(new ByteArrayInputStream(new byte[]{1,2}),expected),(i,n,set)->fail()));
        assertTrue(new SampleExports(directory.getRoot()).ids().isEmpty());
    }

    @Test public void checkpointFailureRetainsPendingState() throws Exception {
        File root=directory.getRoot();
        SampleExports state=new SampleExports(root);
        Files.createDirectory(new File(root,"exported.part").toPath());
        assertThrows(IOException.class,()->state.export(rows(1),(name,batch)->{},(i,n,set)->fail()));
        assertTrue(state.ids().isEmpty());
        assertTrue(new SampleExports(root).ids().isEmpty());
    }
}
