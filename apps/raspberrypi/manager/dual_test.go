package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"

	"io"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"
)

func TestLightPolicy(t *testing.T) {
	c := defaults()
	var p lightPolicy
	start := time.Now()
	check := func(second int, lux float64, want string) {
		t.Helper()
		var reading *float64
		if lux >= 0 {
			reading = &lux
		}
		p.update(c, p.target, reading, start.Add(time.Duration(second)*time.Second))
		if p.target != want {
			t.Fatalf("at %ds: got %s want %s", second, p.target, want)
		}
	}
	check(0, 12, "day")
	check(9, 10, "day")
	check(10, 30, "day") // threshold equality cancels
	check(11, 10, "day")
	check(20, -1, "day") // sensor unavailable
	check(21, 12, "day")
	check(31, 11, "night")
	check(32, 2000, "night") // headlight flash
	check(33, 32, "night")
	check(48, 100, "night")
	check(49, 140, "night")
	check(63, 150, "night")
	check(64, 140, "day")
	c.Mode = "night"
	check(65, 900, "night")
	check(90, 900, "night")
	c.Mode = "day"
	check(91, -1, "day")
}

func TestDualHotSettings(t *testing.T) {
	old := state
	state = t.TempDir()
	defer func() { state = old }()
	c := defaults()
	c.Source = "dual"
	if err := saveConfig(c, ""); err != nil {
		t.Fatal(err)
	}
	// Only "show" succeeds: restarting the service would fail this test.
	if err := os.WriteFile(state+"/systemctl", []byte("#!/bin/sh\n[ \"$1\" = show ] || exit 1\necho active\n"), 0700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", state+":"+os.Getenv("PATH"))
	post := func(settings string, code int) {
		t.Helper()
		r := httptest.NewRequest("POST", "/config", strings.NewReader(`{"Source":"dual","FPS":25,`+settings+`}`))
		r.Header.Set("X-Higgs-Action", "1")
		w := httptest.NewRecorder()
		api(w, r)
		if w.Code != code {
			t.Fatalf("%d %s", w.Code, w.Body.String())
		}
	}
	post(`"Mode":"night","NightDevice":"/dev/video3","NightFPS":20,"LightAddress":92,"DarkLux":50,"BrightLux":200`, 200)
	post(`"Mode":"other"`, 400)
	post(`"LightAddress":42`, 400)
	post(`"DarkLux":100,"BrightLux":90`, 400)
	post(`"NightDevice":"/tmp/video0"`, 400)
	post(`"BrightSeconds":0`, 400)
	got, err := configFile()
	if err != nil || got.Mode != "night" || got.FPS != 25 || got.NightFPS != 20 || got.NightDevice != "/dev/video3" || got.LightAddress != 92 || got.DarkLux != 50 || got.BrightLux != 200 {
		t.Fatal(got, err)
	}
}

func TestDualAutoStream(t *testing.T) {
	oldState, oldRun := state, captureRun
	state, captureRun = t.TempDir(), t.TempDir()
	defer func() { state, captureRun = oldState, oldRun }()
	c := defaults()
	c.Source = "dual"
	c.DarkSeconds = 1
	if err := saveConfig(c, ""); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 6*time.Second)
	defer cancel()
	// Feed a steady bright-camera stream until a dark reading is sustained.
	// The replacement takes two more cycles to become available.
	start := func(ctx context.Context, p profile, events chan<- cameraEvent) *feed {
		child, stop := context.WithCancel(ctx)
		f := &feed{profile: p, cancel: stop, started: time.Now(), ack: make(chan struct{}, 1)}
		go func() {
			ticker := time.NewTicker(30 * time.Millisecond)
			defer ticker.Stop()
			if p.name == "night" {
				time.Sleep(120 * time.Millisecond)
			}
			for {
				select {
				case <-child.Done():
					return
				case <-ticker.C:
				}
				select {
				case <-child.Done():
					return
				case events <- cameraEvent{from: f, jpeg: []byte(p.name)}:
				}
				select {
				case <-child.Done():
					return
				case <-f.ack:
				}
			}
		}()
		return f
	}
	sample := func(int) (float64, error) { return 4, nil }
	r, w := io.Pipe()
	done := make(chan error, 1)
	go func() { err := switchCameras(ctx, w, sample, start); w.Close(); done <- err }()
	first, switched := false, false
	for {
		var h [5]byte
		if _, err := io.ReadFull(r, h[:]); err != nil {
			break
		}
		b := make([]byte, binary.BigEndian.Uint32(h[1:]))
		if _, err := io.ReadFull(r, b); err != nil {
			break
		}
		if string(b) == "day" && h[0] == 'd' {
			first = true
		}
		if string(b) == "night" && h[0] == 'n' {
			switched = true
			cancel()
		}
	}
	if err := <-done; err != nil || !first || !switched {
		t.Fatal(first, switched, err)
	}
}

func TestDualFrameBoundaries(t *testing.T) {
	// Fake APP segment embeds a thumbnail end marker that must not split the frame.
	frame := []byte{0xff, 0xd8, 0xff, 0xe1, 0, 4, 0xff, 0xd9, 0xff, 0xda, 0, 2, 1, 0xff, 0xd9}
	scanner := bufio.NewScanner(bytes.NewReader(bytes.Repeat(append(frame, 0, 0), 3)))
	scanner.Buffer(make([]byte, 4), 64)
	scanner.Split(scanJPEG())
	for i := 0; i < 3; i++ {
		if !scanner.Scan() || !bytes.Equal(frame, scanner.Bytes()) {
			t.Fatal(i, scanner.Err())
		}
	}
	if scanner.Scan() || scanner.Err() != nil {
		t.Fatal("extra data")
	}
	if _, _, err := scanJPEG()([]byte{0xff, 0xd8, 0xff, 0xda, 0, 1}, true); err == nil {
		t.Fatal("accepted invalid JPEG")
	}
}
