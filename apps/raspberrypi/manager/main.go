package main

import (
	"archive/tar"
	"context"
	"crypto/subtle"
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

//go:embed index.html
var page []byte

//go:embed manager.js
var script []byte

//go:embed manager.css
var styles []byte

var mount = "/mnt/ssd"

var state = "/var/lib/higgs-manager"

const unit = "higgs-capture.service"

var zipName = regexp.MustCompile("^higgs-pi-[a-f0-9-]+[.]zip$")
var uuid = regexp.MustCompile("^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

func saveSetting(name, data string) error {
	f, e := os.CreateTemp(state, "."+name+"-")
	if e != nil {
		return e
	}
	defer os.Remove(f.Name())
	_, e = f.WriteString(data)
	if e == nil {
		e = f.Sync()
	}
	ce := f.Close()
	if e != nil {
		return e
	}
	if ce != nil {
		return ce
	}
	return os.Rename(f.Name(), state+"/"+name)
}

var mountInfo = "/proc/self/mountinfo"

func mounted() bool {
	data, e := os.ReadFile(mountInfo)
	if e != nil {
		return false
	}
	for _, line := range strings.Split(string(data), "\n") {
		f := strings.Fields(line)
		if len(f) > 5 && f[4] == mount {
			return true
		}
	}
	return false
}
func control(action string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Second)
	defer cancel()
	args := []string{"--no-ask-password", action, unit}
	if action == "show" {
		args = []string{"show", "-p", "ActiveState", "--value", unit}
	}
	b, e := exec.CommandContext(ctx, "systemctl", args...).CombinedOutput()
	if e != nil {
		return "", fmt.Errorf("systemctl %s: %s (%v)", action, strings.TrimSpace(string(b)), e)
	}
	return strings.TrimSpace(string(b)), nil
}

var store = mount + "/higgs"
var exports = mount + "/higgs-exports"
var captureRun = "/run/higgs-capture"

// /run is shared with the capture service. Renew demand on each authenticated
// poll. A slow viewer reads one immutable JPEG, never a queue of stale frames.
func liveFrame(w http.ResponseWriter, r *http.Request) {
	if r.Header.Get("X-Higgs-Action") != "1" {
		http.Error(w, "请求无效", 403)
		return
	}
	if err := os.WriteFile(captureRun+"/live.request", []byte("1"), 0600); err != nil {
		http.Error(w, "相机预览暂不可用", 503)
		return
	}
	f, err := os.Open(captureRun + "/live.jpg")
	if err != nil {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > 16<<20 {
		http.Error(w, "预览帧不可用", 503)
		return
	}
	stamp := strconv.FormatInt(info.ModTime().UnixNano(), 10)
	age := time.Since(info.ModTime())
	if stamp == r.URL.Query().Get("after") || age < 0 || age > 1500*time.Millisecond {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	w.Header().Set("X-Frame-ID", stamp)
	w.Header().Set("Content-Type", "image/jpeg")
	w.Header().Set("Content-Length", strconv.FormatInt(info.Size(), 10))
	io.Copy(w, f)
}

type job struct {
	Busy  bool
	Error string
	Files []string
	ID    int
}

var jobMu, controlMu sync.Mutex
var current job

var exporter = "/opt/higgs-lpr/build/higgs-export"

func startExport(ids []string) (job, bool) {
	jobMu.Lock()
	defer jobMu.Unlock()
	if current.Busy || !packageUse.TryRLock() {
		return current, false
	}
	current = job{Busy: true, ID: current.ID + 1}
	go func() {
		defer packageUse.RUnlock()
		args := []string{store, exports}
		if len(ids) > 0 {
			args = append(args, "--selected")
		}
		cmd := exec.Command(exporter, args...)
		if len(ids) > 0 {
			cmd.Stdin = strings.NewReader(strings.Join(ids, "\n") + "\n")
		}
		stdout, e := cmd.Output()
		files := []string{}
		for _, line := range strings.Split(strings.TrimSpace(string(stdout)), "\n") {
			name := filepath.Base(strings.Trim(line, "\""))
			if zipName.MatchString(name) {
				files = append(files, name)
			}
		}
		jobMu.Lock()
		defer jobMu.Unlock()
		current.Files = files
		current.Busy = false
		if e != nil {
			current.Error = "导出失败，请检查 SSD 剩余空间和服务日志"
			log.Printf("export: %v", e)
			if ee, ok := e.(*exec.ExitError); ok {
				log.Printf("%s", ee.Stderr)
			}
		}
	}()
	return current, true
}

func exportRequest(w http.ResponseWriter, r *http.Request) {
	var ids []string
	if r.URL.Path == "/export/selected" {
		var input struct {
			IDs []string `json:"ids"`
		}
		decoder := json.NewDecoder(r.Body)
		decoder.DisallowUnknownFields()
		if decoder.Decode(&input) != nil || decoder.Decode(new(any)) != io.EOF || len(input.IDs) == 0 || len(input.IDs) > 5000 {
			http.Error(w, "每次请选择 1 至 5000 条记录", 400)
			return
		}
		seen := make(map[string]bool)
		for _, id := range input.IDs {
			if !uuid.MatchString(id) || seen[id] {
				http.Error(w, "记录编号无效或重复", 400)
				return
			}
			seen[id] = true
		}
		ids = input.IDs
	} else {
		// A request carrying a selection must never silently export every pending record.
		data, err := io.ReadAll(r.Body)
		if err != nil || (len(data) > 0 && strings.TrimSpace(string(data)) != "{}") {
			http.Error(w, "导出请求无效", 400)
			return
		}
	}
	j, ok := startExport(ids)
	if !ok {
		http.Error(w, "正在导出或清理，请稍后重试", 409)
		return
	}
	respond(w, j)
}
func respond(w http.ResponseWriter, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

// A batch of native ZIPs downloads in one stream without making another copy on SSD.
func batchDownload(w http.ResponseWriter, r *http.Request) {
	jobMu.Lock()
	j := current
	jobMu.Unlock()
	if j.Busy || len(j.Files) == 0 || strconv.Itoa(j.ID) != r.URL.Query().Get("id") {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "application/x-tar")
	w.Header().Set("Content-Disposition", fmt.Sprintf("attachment; filename=higgs-export-%d.tar", j.ID))
	tw := tar.NewWriter(w)
	for _, name := range j.Files {
		if !zipName.MatchString(name) {
			return
		}
		f, e := os.Open(filepath.Join(exports, name))
		if e != nil {
			log.Print(e)
			return
		}
		info, e := f.Stat()
		if e == nil {
			e = tw.WriteHeader(&tar.Header{Name: name, Size: info.Size(), Mode: 0600, ModTime: info.ModTime()})
		}
		if e == nil {
			_, e = io.Copy(tw, f)
		}
		f.Close()
		if e != nil {
			log.Print(e)
			return
		}
	}
	if e := tw.Close(); e != nil {
		log.Print(e)
	}
}
func api(w http.ResponseWriter, r *http.Request) {
	if r.Method == "POST" {
		if r.Header.Get("X-Higgs-Action") != "1" {
			http.Error(w, "请求无效", 403)
			return
		}
		limit := int64(2048)
		if r.URL.Path == "/config" {
			limit = 4096
		}
		if r.URL.Path == "/export/selected" {
			limit = 256 << 10
		}
		r.Body = http.MaxBytesReader(w, r.Body, limit)
	} else if r.Method != "GET" {
		http.Error(w, "method", 405)
		return
	}
	if r.Method == "GET" && (r.URL.Path == "/batch" || strings.HasPrefix(r.URL.Path, "/downloads/")) {
		if !packageUse.TryRLock() {
			http.Error(w, "正在清理，请稍后重试", 409)
			return
		}
		defer packageUse.RUnlock()
	}
	switch {
	case r.Method == "GET" && r.URL.Path == "/":
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Write(page)
	case r.Method == "GET" && r.URL.Path == "/manager.js":
		w.Header().Set("Content-Type", "text/javascript; charset=utf-8")
		w.Write(script)
	case r.Method == "GET" && r.URL.Path == "/manager.css":
		w.Header().Set("Content-Type", "text/css; charset=utf-8")
		w.Write(styles)
	case r.Method == "GET" && (r.URL.Path == "/records" || strings.HasPrefix(r.URL.Path, "/photo/")):
		if !mounted() {
			http.Error(w, "SSD 未挂载", 409)
			return
		}
		if r.URL.Path == "/records" {
			recordsPage(w, r)
		} else {
			recordImage(w, r)
		}
	case r.Method == "GET" && r.URL.Path == "/live.jpg":
		liveFrame(w, r)
	case r.Method == "POST" && r.URL.Path == "/rotation":
		saveRotation(w, r)
	case r.Method == "GET" && r.URL.Path == "/status":
		c, e := configFile()
		if e != nil {
			http.Error(w, e.Error(), 500)
			return
		}
		active, e := control("show")
		if e != nil {
			active = "unknown"
		}
		jobMu.Lock()
		j := current
		jobMu.Unlock()
		s := map[string]interface{}{"active": active, "mounted": mounted(), "config": c, "job": j}
		s["rotation"] = rotationStatus()
		if c.Source == "dual" && active == "active" {
			s["dual"] = dualStatus()
		}
		s["rtspConfigured"] = hasRTSP()
		s["videoDevices"] = videoDevices()
		if active == "active" {
			if info, e := os.Stat(captureRun + "/frames"); e == nil && time.Since(info.ModTime()) < 10*time.Second {
				s["receiving"] = true
			}
		}
		if s["mounted"] == true {
			if free, total, err := diskSpace(); err == nil {
				s["free"] = free
				s["capacity"] = total
			}
			entries, err := os.ReadDir(store + "/pending")
			if err == nil || os.IsNotExist(err) {
				n := 0
				for _, ent := range entries {
					if ent.IsDir() && uuid.MatchString(ent.Name()) {
						n++
					}
				}
				s["pending"] = n
			}
			if info, e := os.Stat(store + "/latest.jpg"); e == nil {
				s["preview"] = info.ModTime().UnixNano() / 1e6
			}
			names := []string{}
			entries, _ = os.ReadDir(exports)
			for _, ent := range entries {
				if ent.Type().IsRegular() && zipName.MatchString(ent.Name()) {
					names = append(names, ent.Name())
				}
			}
			sort.Strings(names)
			s["files"] = names
		}
		respond(w, s)
	case r.Method == "GET" && r.URL.Path == "/batch":
		if !mounted() {
			http.Error(w, "SSD 未挂载", 409)
			return
		}
		batchDownload(w, r)
	case r.Method == "GET" && (r.URL.Path == "/preview" || strings.HasPrefix(r.URL.Path, "/downloads/")):
		if !mounted() {
			http.Error(w, "SSD 未挂载", 409)
			return
		}
		if r.URL.Path == "/preview" {
			http.ServeFile(w, r, store+"/latest.jpg")
			return
		}
		name := strings.TrimPrefix(r.URL.Path, "/downloads/")
		if !zipName.MatchString(name) {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Disposition", fmt.Sprintf("attachment; filename=%q", name))
		http.ServeFile(w, r, filepath.Join(exports, name))
	case r.Method == "POST" && (r.URL.Path == "/cleanup/preview" || r.URL.Path == "/cleanup"):
		cleanupRequest(w, r)
	case r.Method == "POST" && (r.URL.Path == "/export" || r.URL.Path == "/export/selected"):
		if !mounted() {
			http.Error(w, "SSD 未挂载", 409)
			return
		}
		exportRequest(w, r)
	case r.Method == "POST" && (r.URL.Path == "/start" || r.URL.Path == "/stop" || r.URL.Path == "/config"):
		controlMu.Lock()
		defer controlMu.Unlock()
		action := strings.TrimPrefix(r.URL.Path, "/")
		if action == "start" && !mounted() {
			http.Error(w, "SSD 未挂载", 409)
			return
		}
		if action == "config" {
			c, address, err := readCameraRequest(r.Body)
			if err != nil {
				http.Error(w, err.Error(), 400)
				return
			}
			previous, previousErr := configFile()
			if previousErr == nil && previous == c && address == "" {
				respond(w, true)
				return
			}
			active, e := control("show")
			if e != nil {
				http.Error(w, e.Error(), 503)
				return
			}
			if e = saveConfig(c, address); e != nil {
				http.Error(w, e.Error(), 500)
				return
			}
			// The dual input process reads the camera settings once per second.
			hot := previousErr == nil && previous.Source == "dual" && c.Source == "dual" && previous.Record == c.Record && previous.Misses == c.Misses
			if hot || (active != "active" && active != "activating") {
				respond(w, true)
				return
			}
			action = "restart"
		}
		if _, e := control(action); e != nil {
			http.Error(w, e.Error(), 503)
			return
		}
		respond(w, true)
	default:
		http.NotFound(w, r)
	}
}
func management(password string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		host, _, _ := net.SplitHostPort(r.RemoteAddr)
		ip := net.ParseIP(host)
		if !(ip.IsPrivate() || ip.IsLoopback() || ip.IsLinkLocalUnicast()) {
			http.Error(w, "仅供局域网使用", 403)
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("X-Frame-Options", "DENY")
		user, pw, ok := r.BasicAuth()
		if !ok || user != "higgs" || subtle.ConstantTimeCompare([]byte(pw), []byte(password)) != 1 {
			w.Header().Set("WWW-Authenticate", `Basic realm="Higgs LPR", charset="UTF-8"`)
			http.Error(w, "请使用设备管理密码登录", 401)
			return
		}
		api(w, r)
	})
}
func main() {
	if len(os.Args) == 2 && os.Args[1] == "dual" {
		if err := runDual(); err != nil {
			log.Fatal(err)
		}
		return
	}
	key, e := os.ReadFile("/etc/higgs-lpr/manager.key")
	if e != nil {
		log.Fatal(e)
	}
	password := strings.TrimSpace(string(key))
	if len(password) < 16 {
		log.Fatal("invalid manager key")
	}
	handler := management(password)
	go monitorRecording()
	log.Fatal((&http.Server{Addr: ":8787", Handler: handler, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 15 * time.Second, IdleTimeout: 60 * time.Second}).ListenAndServe())
}
