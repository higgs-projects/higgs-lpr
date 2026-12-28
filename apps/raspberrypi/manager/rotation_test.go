package main

import (
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

func rotationFixture(t *testing.T) {
	t.Helper()
	oldMount, oldStore, oldState, oldRun, oldInfo := mount, store, state, captureRun, mountInfo
	t.Cleanup(func() {
		mount, store, state, captureRun, mountInfo = oldMount, oldStore, oldState, oldRun, oldInfo
	})
	mount = t.TempDir()
	store, state, captureRun, mountInfo = mount+"/higgs", t.TempDir(), t.TempDir(), mount+"/mountinfo"
	if err := os.MkdirAll(store+"/drives", 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mountInfo, []byte("30 2 8:0 / "+mount+" rw - ext4 /dev/sda rw\n"), 0600); err != nil {
		t.Fatal(err)
	}
}

func TestRotation(t *testing.T) {
	rotationFixture(t)
	dir := store + "/drives/"
	const suffix = "-12345678-abcd-4000-b000-0123456789ab.mjpeg"
	active, first, second, third := "1700000000000"+suffix, "1700000000002"+suffix, "1700000000003"+suffix, "1700000000004"+suffix
	link := "1700000000001" + suffix
	write := func(path, value string) {
		t.Helper()
		if err := os.WriteFile(path, []byte(value), 0600); err != nil {
			t.Fatal(err)
		}
	}
	check := func(path string, present bool) {
		t.Helper()
		_, err := os.Lstat(path)
		if (present && err != nil) || (!present && !os.IsNotExist(err)) {
			t.Fatalf("expected %s present=%t, err=%v", path, present, err)
		}
	}
	for _, name := range []string{third, active, second, first, "other.mjpeg"} {
		write(dir+name, "frame")
	}
	if err := os.Symlink(dir+active, dir+link); err != nil {
		t.Fatal(err)
	}
	write(store+"/"+first, "keep")
	marker, pause := captureRun+"/recording", captureRun+"/pause-recording"
	rotate := func(free ...uint64) {
		t.Helper()
		err := rotateRecordings(20*gigabyte, func() (uint64, uint64, error) {
			if len(free) == 0 {
				t.Fatal("unexpected space check")
			}
			n := free[0]
			free = free[1:]
			return n * gigabyte, 500 * gigabyte, nil
		})
		if err != nil || len(free) > 0 {
			t.Fatalf("rotation error=%v remaining checks=%v", err, free)
		}
	}
	rotate(18) // No active marker: older binary or stopped camera.
	check(dir+first, true)
	write(marker, active)
	write(state+"/reserve-gb", "bad value")
	if checkRecording() == nil {
		t.Fatal("invalid configuration must stop recording without deleting files")
	}
	check(pause, true)
	check(dir+first, true)
	write(state+"/reserve-gb", "20")
	write(mountInfo, "")
	rotate(18)
	check(dir+first, true)
	write(mountInfo, "30 2 8:0 / "+mount+" rw - ext4 /dev/sda rw\n")
	rotate(20)
	check(pause, false)
	check(dir+first, true)
	rotate(18, 19, 20)
	check(dir+first, false)
	check(dir+second, false)
	check(dir+third, true)
	check(pause, false)
	rotate(17, 18)
	check(dir+third, false)
	check(pause, true)
	for _, path := range []string{dir + active, dir + link, dir + "other.mjpeg", store + "/" + first} {
		check(path, true)
	}
	write(marker, "-") // The recorder has now closed its last file.
	rotate(19, 20)
	check(dir+active, false)
	check(pause, false)
}

func TestRotationSetting(t *testing.T) {
	rotationFixture(t)
	if gb, err := reserveGB(); err != nil || gb != 20 {
		t.Fatal(gb, err)
	}
	call := func(value string, expected int) {
		t.Helper()
		r := httptest.NewRequest("POST", "/rotation", strings.NewReader(`{"reserveGB":`+value+`}`))
		r.Header.Set("X-Higgs-Action", "1")
		w := httptest.NewRecorder()
		api(w, r)
		if w.Code != expected {
			t.Fatalf("got %d %s", w.Code, w.Body.String())
		}
	}
	call("1", 200)
	call("0", 400)
	call("3.5", 400)
	call("1000001", 400)
	if err := os.WriteFile(mountInfo, nil, 0600); err != nil {
		t.Fatal(err)
	}
	call("2", 409)
	if gb, err := reserveGB(); err != nil || gb != 1 {
		t.Fatal(gb, err)
	}
	if _, err := os.Stat(state + "/camera.env"); !os.IsNotExist(err) {
		t.Fatal("unexpected camera change")
	}
}
