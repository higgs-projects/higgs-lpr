package main

import (
	"archive/tar"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestLiveFrame(t *testing.T) {
	previous := captureRun
	captureRun = t.TempDir()
	t.Cleanup(func() { captureRun = previous })
	handler := management("test-camera")
	fetch := func(after string, authorized bool) *httptest.ResponseRecorder {
		r := httptest.NewRequest("GET", "/live.jpg?after="+after, nil)
		r.RemoteAddr = "192.168.1.2:2345"
		r.Header.Set("X-Higgs-Action", "1")
		if authorized {
			r.SetBasicAuth("higgs", "test-camera")
		}
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, r)
		return w
	}
	if fetch("", false).Code != http.StatusUnauthorized {
		t.Fatal("preview requires authentication")
	}
	if _, err := os.Stat(captureRun + "/live.request"); !os.IsNotExist(err) {
		t.Fatal("unauthorized demand")
	}
	if fetch("", true).Code != http.StatusNoContent {
		t.Fatal("expected warmup")
	}
	if _, err := os.Stat(captureRun + "/live.request"); err != nil {
		t.Fatal(err)
	}
	path := captureRun + "/live.jpg"
	if err := os.WriteFile(path, []byte("camera-frame"), 0600); err != nil {
		t.Fatal(err)
	}
	frame := fetch("", true)
	id := frame.Header().Get("X-Frame-ID")
	if frame.Code != 200 || id == "" || frame.Body.String() != "camera-frame" || frame.Header().Get("Cache-Control") != "no-store" {
		t.Fatal("missing live frame")
	}
	if fetch(id, true).Code != http.StatusNoContent {
		t.Fatal("duplicate frame")
	}
	old := time.Now().Add(-5 * time.Second)
	if err := os.Chtimes(path, old, old); err != nil {
		t.Fatal(err)
	}
	if fetch("", true).Code != http.StatusNoContent {
		t.Fatal("stale frame")
	}
}

func TestMobileWorkflow(t *testing.T) {
	oldState, oldStore, oldExports, oldInfo, oldExporter := state, store, exports, mountInfo, exporter
	defer func() {
		state, store, exports, mountInfo, exporter = oldState, oldStore, oldExports, oldInfo, oldExporter
	}()
	dir := t.TempDir()
	state = dir
	store = dir + "/higgs"
	exports = dir + "/exports"
	mountInfo = dir + "/mounts"
	exporter = dir + "/export"
	write := func(path, text string) {
		t.Helper()
		if e := os.WriteFile(path, []byte(text), 0700); e != nil {
			t.Fatal(e)
		}
	}
	write(dir+"/systemctl", "#!/bin/sh\nif [ \"$1\" = show ]; then echo active; else echo \"$2\" >> '"+dir+"/commands'; fi\n")
	t.Setenv("PATH", dir+":"+os.Getenv("PATH"))
	handler := management("local-test-password")
	request := func(method, path, body string, auth, action bool) *httptest.ResponseRecorder {
		r := httptest.NewRequest(method, path, strings.NewReader(body))
		r.RemoteAddr = "192.168.0.4:1200"
		if auth {
			r.SetBasicAuth("higgs", "local-test-password")
		}
		if action {
			r.Header.Set("X-Higgs-Action", "1")
		}
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, r)
		return w
	}
	if request("GET", "/status", "", false, false).Code != 401 || request("POST", "/start", "", true, false).Code != 403 {
		t.Fatal("access guards")
	}
	if request("POST", "/start", "", true, true).Code != 409 {
		t.Fatal("missing SSD")
	}
	write(mountInfo, "30 2 8:0 / /mnt/ssd rw - ext4 /dev/sda rw\n")
	if request("POST", "/start", "", true, true).Code != 200 || request("POST", "/stop", "", true, true).Code != 200 {
		t.Fatal("control")
	}
	if request("POST", "/config", `{"Width":1}`, true, true).Code != 400 {
		t.Fatal("invalid settings")
	}
	if request("POST", "/config", `{"Width":1280,"Height":720,"FPS":30,"Shutter":1000,"Record":true}`, true, true).Code != 200 {
		t.Fatal("config")
	}
	c, e := configFile()
	if e != nil || c.Width != 1280 || !c.Record || c.Shutter != 1000 {
		t.Fatal(c, e)
	}
	commands, _ := os.ReadFile(dir + "/commands")
	if string(commands) != "start\nstop\nrestart\n" {
		t.Fatal(string(commands))
	}
	id := "aaaa0000-0000-4000-b000-000000000000"
	if e = os.MkdirAll(store+"/pending/"+id, 0700); e != nil {
		t.Fatal(e)
	}
	write(store+"/latest.jpg", "test-preview")
	if !strings.Contains(request("GET", "/status", "", true, false).Body.String(), `"pending":1`) || request("GET", "/preview", "", true, false).Body.String() != "test-preview" {
		t.Fatal("status/preview")
	}
	os.Mkdir(exports, 0700)
	write(exporter, "#!/bin/sh\nfor n in a b; do p=\"$2/higgs-pi-$n.zip\"; echo data > \"$p\"; echo \"$p\"; done\n")
	if request("POST", "/export", "", true, true).Code != 200 {
		t.Fatal("export")
	}
	deadline := time.Now().Add(3 * time.Second)
	for {
		jobMu.Lock()
		j := current
		jobMu.Unlock()
		if !j.Busy {
			if j.Error != "" || len(j.Files) != 2 {
				t.Fatal(j)
			}
			res := request("GET", "/batch?id="+strconv.Itoa(j.ID), "", true, false)
			tr := tar.NewReader(res.Body)
			for _, name := range j.Files {
				h, e := tr.Next()
				if e != nil || h.Name != name {
					t.Fatal("batch entry", e)
				}
				bytes, e := io.ReadAll(tr)
				if e != nil || string(bytes) != "data\n" {
					t.Fatal("batch contents")
				}
				if request("GET", "/downloads/"+filepath.Base(name), "", true, false).Code != 200 {
					t.Fatal("individual download")
				}
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("export timeout")
		}
		time.Sleep(time.Millisecond * 10)
	}
}
