package main

import (
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

func TestCameraSources(t *testing.T) {
	previous := state
	state = t.TempDir()
	t.Cleanup(func() { state = previous })
	t.Setenv("PATH", state+":"+os.Getenv("PATH"))
	if err := os.WriteFile(state+"/systemctl", []byte("#!/bin/sh\necho inactive\n"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(state+"/camera.env", []byte("CAMERA=1\nFPS=25\nRECORD=0\n"), 0600); err != nil {
		t.Fatal(err)
	}
	read := func() config {
		t.Helper()
		c, err := configFile()
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	post := func(body string, code int) {
		t.Helper()
		req := httptest.NewRequest("POST", "/config", strings.NewReader(body))
		req.Header.Set("X-Higgs-Action", "1")
		w := httptest.NewRecorder()
		api(w, req)
		if w.Code != code {
			t.Fatalf("unexpected %d %s", w.Code, w.Body.String())
		}
	}
	if c := read(); c.Source != "libcamera" || c.Camera != 1 || c.Record || c.FPS != 25 {
		t.Fatal(c)
	}
	post(`{"Source":"v4l2","Device":"/dev/video12","Format":"uyvy422","Width":1920,"Height":1080,"FPS":30,"Record":true}`, 200)
	if c := read(); c.Source != "v4l2" || c.Device != "/dev/video12" || c.Format != "uyvy422" || !c.Record {
		t.Fatal(c)
	}
	for _, bad := range []string{
		`{"Source":"unknown","FPS":30}`,
		`{"Source":"v4l2","Device":"/dev/video0\\nRECORD=0","FPS":30}`,
		`{"Source":"v4l2","Device":"/dev/../etc","FPS":30}`,
		`{"Source":"v4l2","Format":"wrong","FPS":30}`,
		`{"Source":"rtsp","FPS":30}`,
		`{"Source":"rtsp","RTSPURL":"file:///etc/hosts","FPS":30}`,
		`{"Source":"rtsp","RTSPURL":"rtsp://cam:99999/test","FPS":30}`,
		`{"Source":"rtsp","Transport":"raw","RTSPURL":"rtsp://cam","FPS":30}`,
	} {
		post(bad, 400)
	}
	if read().Source != "v4l2" {
		t.Fatal("invalid request changed source")
	}
	post(`{"Source":"rtsp","Transport":"tcp","RTSPURL":"rtsp://user:private@cam:554/main?token=hidden","FPS":15}`, 200)
	post(`{"Source":"rtsp","Transport":"udp","FPS":10,"Record":false}`, 200)
	if c := read(); c.Source != "rtsp" || c.Transport != "udp" || c.FPS != 10 || c.Record {
		t.Fatal(c)
	}
	data, err := os.ReadFile(state + "/rtsp.url")
	if err != nil || strings.TrimSpace(string(data)) != "rtsp://user:private@cam:554/main?token=hidden" {
		t.Fatal("address lost")
	}
	if st, err := os.Stat(state + "/rtsp.url"); err != nil || st.Mode().Perm() != 0600 {
		t.Fatal("address permissions")
	}
	w := httptest.NewRecorder()
	api(w, httptest.NewRequest("GET", "/status", nil))
	env, err := os.ReadFile(state + "/camera.env")
	if err != nil || !strings.Contains(w.Body.String(), `"rtspConfigured":true`) {
		t.Fatal("missing status")
	}
	for _, secret := range []string{"private", "hidden", "rtsp://"} {
		if strings.Contains(w.Body.String()+string(env), secret) {
			t.Fatal("camera address leaked")
		}
	}
}
