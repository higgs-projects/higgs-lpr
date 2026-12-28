package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const gigabyte = 1_000_000_000
const defaultReserveGB = 20
const maxRemovals = 16

// The recorder uses a 13-digit Unix timestamp in milliseconds and a UUID.
// ReadDir returns these names in recording order, including pre-upgrade files.
var segmentName = regexp.MustCompile(`^[0-9]{13}-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.mjpeg$`)
var rotationMu sync.Mutex
var rotationChanged = make(chan struct{}, 1)

func diskSpace() (uint64, uint64, error) {
	var stat syscall.Statfs_t
	if err := syscall.Statfs(mount, &stat); err != nil {
		return 0, 0, err
	}
	size := uint64(stat.Bsize)
	return uint64(stat.Bavail) * size, uint64(stat.Blocks) * size, nil
}

func reserveGB() (int, error) {
	data, err := os.ReadFile(state + "/reserve-gb")
	if os.IsNotExist(err) {
		return defaultReserveGB, nil
	}
	if err != nil {
		return 0, err
	}
	value, err := strconv.Atoi(strings.TrimSpace(string(data)))
	if err != nil || value < 1 || value > 1_000_000 {
		return 0, errors.New("录像空间阈值无效")
	}
	return value, nil
}

func rotationStatus() map[string]any {
	gb, err := reserveGB()
	active, _ := os.ReadFile(captureRun + "/recording")
	result := map[string]any{"reserveGB": gb, "paused": string(active) == "-", "managed": segmentName.Match(active) || string(active) == "-"}
	if err != nil {
		result["error"] = "请重新设置录像空间阈值"
	}
	return result
}

func saveRotation(w http.ResponseWriter, r *http.Request) {
	var input struct {
		ReserveGB int `json:"reserveGB"`
	}
	decoder := json.NewDecoder(r.Body)
	decoder.DisallowUnknownFields()
	if decoder.Decode(&input) != nil || decoder.Decode(new(any)) != io.EOF || input.ReserveGB < 1 || input.ReserveGB > 1_000_000 {
		http.Error(w, "请填写正整数 GB", 400)
		return
	}
	_, total, err := diskSpace()
	if err != nil || !mounted() {
		http.Error(w, "请先挂载 SSD", 409)
		return
	}
	if uint64(input.ReserveGB)*gigabyte >= total {
		http.Error(w, "预留空间必须小于 SSD 容量", 400)
		return
	}
	rotationMu.Lock()
	err = saveSetting("reserve-gb", strconv.Itoa(input.ReserveGB)+"\n")
	rotationMu.Unlock()
	if err != nil {
		http.Error(w, "录像空间阈值保存失败", 500)
		return
	}
	select {
	case rotationChanged <- struct{}{}:
	default:
	}
	respond(w, rotationStatus())
}

func setRecordingPause(pause bool) error {
	path := captureRun + "/pause-recording"
	if !pause {
		err := os.Remove(path)
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	if _, err := os.Stat(path); err == nil {
		return nil
	}
	return os.WriteFile(path, []byte("1"), 0600)
}

func monitorRecording() {
	tick := time.NewTicker(5 * time.Second)
	defer tick.Stop()
	for {
		if err := checkRecording(); err != nil {
			log.Printf("录像空间检查失败: %v", err)
		}
		select {
		case <-tick.C:
		case <-rotationChanged:
		}
	}
}

func checkRecording() error {
	// Absence of the marker means recording is off or an old capture binary
	// is in use. Never guess which of its segments might still be open.
	if _, err := os.Stat(captureRun + "/recording"); err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	if !mounted() {
		return nil
	}
	rotationMu.Lock()
	defer rotationMu.Unlock()
	gb, err := reserveGB()
	if err == nil {
		err = rotateRecordings(uint64(gb)*gigabyte, diskSpace)
	}
	if err != nil {
		// If cleanup fails, prefer samples over filling the rest of the SSD.
		if stopErr := setRecordingPause(true); stopErr != nil {
			return fmt.Errorf("%w，暂停录像失败: %v", err, stopErr)
		}
	}
	return err
}

func rotateRecordings(reserve uint64, space func() (uint64, uint64, error)) error {
	free, total, err := space()
	if err != nil {
		return err
	}
	if reserve >= total {
		// A smaller replacement SSD needs a new threshold. Preserve its files.
		return setRecordingPause(true)
	}
	if free >= reserve {
		return setRecordingPause(false)
	}

	dir := filepath.Join(store, "drives")
	disk, err := os.Stat(mount)
	if err != nil {
		return err
	}
	for _, path := range []string{store, dir} {
		info, err := os.Lstat(path)
		if err != nil {
			return err
		}
		if !info.IsDir() || info.Sys().(*syscall.Stat_t).Dev != disk.Sys().(*syscall.Stat_t).Dev {
			return fmt.Errorf("录像目录无效: %s", path)
		}
	}
	files, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	// List first, then read the active name. Any file opened after this point
	// has a fresh UUID and cannot be in the list.
	active, err := os.ReadFile(captureRun + "/recording")
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	if string(active) != "-" && !segmentName.Match(active) {
		return errors.New("当前录像文件名无效")
	}

	removed := 0
	for _, entry := range files {
		name := entry.Name()
		if name == string(active) || !segmentName.MatchString(name) || !entry.Type().IsRegular() {
			continue
		}
		if !mounted() {
			return nil
		}
		if err := os.Remove(filepath.Join(dir, name)); err != nil {
			return err
		}
		removed++
		free, _, err = space()
		if err != nil {
			return err
		}
		if free >= reserve {
			break
		}
		// Limit I/O bursts when the threshold was raised by many GB.
		if removed == maxRemovals {
			break
		}
	}
	if removed > 0 {
		log.Printf("已清理 %d 段旧录像，剩余 %.2f GB", removed, float64(free)/gigabyte)
		if removed == maxRemovals && free < reserve {
			return nil
		}
	}
	// With no closed segments left, let the writer finalize its current file.
	// On the next check this too is eligible, and recording can resume.
	return setRecordingPause(free < reserve)
}
