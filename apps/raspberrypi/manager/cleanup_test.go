package main

import (
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
)

func TestCleanupExported(t *testing.T) {
	root := t.TempDir()
	oldStore, oldExports, oldMount, oldJob := store, exports, mountInfo, current
	t.Cleanup(func() { store, exports, mountInfo, current = oldStore, oldExports, oldMount, oldJob })
	store, exports, mountInfo = root+"/higgs", root+"/packages", root+"/mounts"
	write := func(path, content string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
	}
	call := func(path, body string, expected int) cleanupPlan {
		t.Helper()
		r := httptest.NewRequest("POST", path, strings.NewReader(body))
		r.Header.Set("X-Higgs-Action", "1")
		w := httptest.NewRecorder()
		api(w, r)
		if w.Code != expected {
			t.Fatalf("%s: got %d %s", path, w.Code, w.Body.String())
		}
		var result cleanupPlan
		if expected == 200 {
			if err := json.Unmarshal(w.Body.Bytes(), &result); err != nil {
				t.Fatal(err)
			}
		}
		return result
	}
	preview := func() cleanupPlan { return call("/cleanup/preview", "{}", 200) }
	confirm := func(plan cleanupPlan, code int) { call("/cleanup", `{"token":"`+plan.Token+`"}`, code) }
	id := "12345678-abcd-4000-b000-0123456789ab"
	dir := store + "/exported/" + id
	zip := exports + "/higgs-pi-" + id + ".zip"
	other := exports + "/higgs-pi-" + id + "-1.zip"
	write(dir+"/sample.json", "{}")
	write(dir+"/photo.jpg", "picture")
	write(zip, "zip")
	keep := []string{store + "/pending/" + id + "/photo.jpg", store + "/drives/run.mjpeg", exports + "/notes.zip", store + "/exported/notes.txt"}
	for _, path := range keep {
		write(path, "keep")
	}
	call("/cleanup/preview", "{}", 409)
	write(mountInfo, "30 2 8:0 / /mnt/ssd rw - ext4 /dev/sda rw\n")
	call("/cleanup", "{}", 400)
	first := preview()
	if first.Records != 1 || first.Packages != 1 || first.Bytes != 12 || first.Token == "" {
		t.Fatal(first)
	}
	write(other, "retry")
	confirm(first, 409)
	second := preview()
	if second.Packages != 2 || second.Bytes != 17 {
		t.Fatal(second)
	}
	lock, err := os.OpenFile(store+"/.export.lock", os.O_RDWR, 0600)
	if err != nil {
		t.Fatal(err)
	}
	if err = syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Fatal(err)
	}
	confirm(second, 409)
	lock.Close()
	packageUse.RLock()
	confirm(second, 409)
	packageUse.RUnlock()
	if _, err = os.Stat(zip); err != nil {
		t.Fatal("deleted during export/download")
	}
	current = job{ID: 7, Files: []string{filepath.Base(zip)}}
	confirm(second, 200)
	for _, path := range []string{zip, other, dir} {
		if _, err = os.Stat(path); !os.IsNotExist(err) {
			t.Fatal("not cleaned", path)
		}
	}
	for _, path := range keep {
		if b, err := os.ReadFile(path); err != nil || string(b) != "keep" {
			t.Fatal("unexpected deletion", path)
		}
	}
	if len(current.Files) != 0 || preview().Bytes != 0 {
		t.Fatal("stale packages")
	}
	confirm(second, 409)
	if err = os.Symlink(store+"/pending/"+id, dir); err != nil {
		t.Fatal(err)
	}
	if preview().Records != 0 {
		t.Fatal("followed symlink")
	}
}
