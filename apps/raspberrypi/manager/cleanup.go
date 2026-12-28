package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sync"
	"syscall"
)

// Exports and downloads may coexist. Cleanup needs exclusive use of packages,
// plus the same process-level flock as the native command-line exporter.
var packageUse sync.RWMutex
var generatedZIP = regexp.MustCompile(`^higgs-pi-[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}(-[0-9]+)?\.zip$`)

type cleanupPlan struct {
	Records  int    `json:"records"`
	Packages int    `json:"packages"`
	Bytes    int64  `json:"bytes"`
	Token    string `json:"token"`
	paths    []string
}

func cleanupEntries(dir string) ([]os.DirEntry, error) {
	info, err := os.Lstat(dir)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("unexpected cleanup directory %s", dir)
	}
	return os.ReadDir(dir)
}

// Use a deterministic digest of the approved files. A new export between
// preview and confirmation invalidates the preview, even for equal counts.
func planCleanup() (cleanupPlan, error) {
	var plan cleanupPlan
	digest := sha256.New()
	add := func(path string, entry os.DirEntry) error {
		info, err := entry.Info()
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() && !info.IsDir() {
			return fmt.Errorf("unexpected file %s", path)
		}
		fmt.Fprintf(digest, "%s\x00%d\x00%d\n", path, info.Size(), info.ModTime().UnixNano())
		if info.Mode().IsRegular() {
			plan.Bytes += info.Size()
		}
		plan.paths = append(plan.paths, path)
		return nil
	}
	root := filepath.Join(store, "exported")
	rows, err := cleanupEntries(root)
	if err != nil {
		return plan, err
	}
	for _, row := range rows {
		if !row.IsDir() || !uuid.MatchString(row.Name()) {
			continue
		}
		dir := filepath.Join(root, row.Name())
		files, err := cleanupEntries(dir)
		if err != nil {
			return plan, err
		}
		// Never recursively remove unexpected files. A retry can finish a
		// partially removed sample after a power loss.
		for _, file := range files {
			if (file.Name() != "photo.jpg" && file.Name() != "sample.json") || !file.Type().IsRegular() {
				return plan, fmt.Errorf("unexpected sample entry %s/%s", dir, file.Name())
			}
			if err := add(filepath.Join(dir, file.Name()), file); err != nil {
				return plan, err
			}
		}
		if err := add(dir, row); err != nil {
			return plan, err
		}
		plan.Records++
	}
	packages, err := cleanupEntries(exports)
	if err != nil {
		return plan, err
	}
	for _, file := range packages {
		if !file.Type().IsRegular() || !generatedZIP.MatchString(file.Name()) {
			continue
		}
		if err := add(filepath.Join(exports, file.Name()), file); err != nil {
			return plan, err
		}
		plan.Packages++
	}
	plan.Token = fmt.Sprintf("%x", digest.Sum(nil))
	return plan, nil
}

func invalidateCleanupCaches() {
	history.mu.Lock()
	history.root = ""
	history.rows = nil
	history.mu.Unlock()
	thumbnailSlot <- struct{}{}
	thumbnails = make(map[string][]byte)
	thumbnailOrder = nil
	<-thumbnailSlot
	jobMu.Lock()
	current = job{ID: current.ID}
	jobMu.Unlock()
}

func cleanupRequest(w http.ResponseWriter, r *http.Request) {
	if !mounted() {
		http.Error(w, "SSD 未挂载", 409)
		return
	}
	var confirmation struct {
		Token string `json:"token"`
	}
	preview := r.URL.Path == "/cleanup/preview"
	if !preview {
		decoder := json.NewDecoder(r.Body)
		decoder.DisallowUnknownFields()
		if decoder.Decode(&confirmation) != nil || decoder.Decode(new(any)) != io.EOF || confirmation.Token == "" {
			http.Error(w, "请先确认清理范围", 400)
			return
		}
	}
	if !packageUse.TryLock() {
		http.Error(w, "正在导出、下载或清理，请稍后重试", 409)
		return
	}
	defer packageUse.Unlock()
	info, err := os.Lstat(store)
	if err != nil || !info.IsDir() {
		http.Error(w, "采集目录不可用", 409)
		return
	}
	lock, err := os.OpenFile(filepath.Join(store, ".export.lock"), os.O_CREATE|os.O_RDWR|syscall.O_NOFOLLOW, 0600)
	if err != nil {
		http.Error(w, "无法锁定采集目录", 409)
		return
	}
	defer lock.Close()
	if syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) != nil {
		http.Error(w, "导出器正在使用采集目录，请稍后重试", 409)
		return
	}
	plan, err := planCleanup()
	if err != nil {
		log.Printf("cleanup scan: %v", err)
		http.Error(w, "清理范围内有异常文件，请检查管理服务日志", 409)
		return
	}
	if preview {
		respond(w, plan)
		return
	}
	if confirmation.Token != plan.Token || !mounted() {
		http.Error(w, "已导出内容已变化，请重新确认", 409)
		return
	}
	if len(plan.paths) > 0 {
		defer invalidateCleanupCaches()
	}
	for _, path := range plan.paths {
		if err := os.Remove(path); err != nil {
			log.Printf("cleanup: %v", err)
			http.Error(w, "清理中断，请检查 SSD 后重新清理剩余内容", 500)
			return
		}
	}
	respond(w, plan)
}
