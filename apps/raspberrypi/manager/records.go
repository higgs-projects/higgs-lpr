package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

type plate struct {
	Number    string       `json:"number"`
	Predicted string       `json:"predicted,omitempty"`
	Problem   string       `json:"problem,omitempty"`
	Color     string       `json:"color,omitempty"`
	DoubleRow bool         `json:"doubleRow,omitempty"`
	Fallback  bool         `json:"fallback,omitempty"`
	Corners   [][2]float64 `json:"corners"`
}

type record struct {
	ID         string  `json:"id"`
	CapturedAt int64   `json:"capturedAt"`
	Model      string  `json:"model"`
	Exported   bool    `json:"exported"`
	Plates     []plate `json:"plates"`
	Result     string  `json:"result"`
}

func openSample(id, name string) (*os.File, error) {
	if !uuid.MatchString(id) {
		return nil, os.ErrNotExist
	}
	// Export atomically moves a directory from pending to exported.
	for _, state := range []string{"pending", "exported"} {
		dir := filepath.Join(store, state, id)
		info, err := os.Lstat(dir)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return nil, err
		}
		if !info.IsDir() {
			return nil, os.ErrNotExist
		}
		path := filepath.Join(dir, name)
		info, err = os.Lstat(path)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return nil, err
		}
		if !info.Mode().IsRegular() {
			return nil, os.ErrNotExist
		}
		f, err := os.Open(path)
		if os.IsNotExist(err) {
			continue
		}
		return f, err
	}
	return nil, os.ErrNotExist
}

func readRecord(id string) (record, error) {
	f, err := openSample(id, "sample.json")
	if err != nil {
		return record{}, err
	}
	defer f.Close()
	var row struct {
		ID         string
		CapturedAt int64
		Model      string
		plate
		AdditionalPlates []plate
	}
	if err = json.NewDecoder(io.LimitReader(f, 1<<20)).Decode(&row); err != nil {
		return record{}, err
	}
	if row.ID != id || row.CapturedAt <= 0 {
		return record{}, errors.New("invalid sample metadata")
	}
	item := record{ID: id, CapturedAt: row.CapturedAt, Model: row.Model, Result: "miss", Plates: []plate{}}
	for _, p := range append([]plate{row.plate}, row.AdditionalPlates...) {
		if len(p.Corners) != 4 {
			continue
		}
		item.Plates = append(item.Plates, p)
		if item.Result == "miss" {
			item.Result = "read"
		}
		if p.Problem != "" || p.Number == "" {
			item.Result = "review"
		}
	}
	return item, nil
}

// Capture publishes immutable UUID directories. Cache metadata, never full JPEGs.
// A snapshot stays valid for concurrent readers while the next one is built.
type catalog struct {
	mu      sync.Mutex
	root    string
	stamps  [2]time.Time
	rows    []record
	skipped int
}

var history catalog

func (c *catalog) snapshot() ([]record, int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	dirs := [2]string{store + "/pending", store + "/exported"}
	var stamps [2]time.Time
	for i, dir := range dirs {
		info, err := os.Stat(dir)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return nil, 0, err
		}
		stamps[i] = info.ModTime()
	}
	if c.root == store && stamps == c.stamps {
		return c.rows, c.skipped, nil
	}
	known := make(map[string]int, len(c.rows))
	if c.root == store {
		for i, item := range c.rows {
			known[item.ID] = i
		}
	}
	rows := make([]record, 0, len(c.rows))
	// A move during enumeration may expose the same ID in both directories.
	pending := make(map[string]int)
	skipped := 0
	for i, dir := range dirs {
		if stamps[i].IsZero() {
			continue
		}
		entries, err := os.ReadDir(dir)
		if err != nil {
			return nil, 0, err
		}
		for _, entry := range entries {
			id := entry.Name()
			if !entry.IsDir() || !uuid.MatchString(id) {
				continue
			}
			if pos, ok := pending[id]; ok {
				rows[pos].Exported = true
				continue
			}
			var item record
			if pos, ok := known[id]; ok {
				item = c.rows[pos]
			} else {
				item, err = readRecord(id)
				if err != nil {
					skipped++
					continue
				}
			}
			item.Exported = i == 1
			if !item.Exported {
				pending[id] = len(rows)
			}
			rows = append(rows, item)
		}
	}
	sort.Slice(rows, func(i, j int) bool {
		if rows[i].CapturedAt == rows[j].CapturedAt {
			return rows[i].ID > rows[j].ID
		}
		return rows[i].CapturedAt > rows[j].CapturedAt
	})
	c.root, c.stamps, c.rows, c.skipped = store, stamps, rows, skipped
	return rows, skipped, nil
}

func (item record) matches(query string) bool {
	if query == "" {
		return true
	}
	for _, p := range item.Plates {
		if strings.Contains(p.Number, query) || strings.Contains(p.Predicted, query) {
			return true
		}
	}
	return false
}

func recordsPage(w http.ResponseWriter, r *http.Request) {
	params := r.URL.Query()
	query := strings.ToUpper(strings.TrimSpace(params.Get("q")))
	state, result := params.Get("state"), params.Get("result")
	from, until := params.Get("from"), params.Get("until")
	start, e1 := strconv.ParseInt("0"+from, 10, 64)
	end, e2 := strconv.ParseInt("0"+until, 10, 64)
	before, id, hasCursor := strings.Cut(params.Get("before"), ",")
	timestamp, e3 := strconv.ParseInt("0"+before, 10, 64)
	if e1 != nil || e2 != nil || e3 != nil || len(query) > 64 ||
		(params.Has("before") && (!hasCursor || !uuid.MatchString(id) || timestamp == 0)) ||
		(state != "" && state != "pending" && state != "exported") ||
		(result != "" && result != "read" && result != "review" && result != "miss") {
		http.Error(w, "筛选条件无效", 400)
		return
	}
	rows, skipped, err := history.snapshot()
	if err != nil {
		http.Error(w, "读取采集目录失败", 500)
		return
	}
	const pageSize = 20
	page := make([]record, 0, pageSize)
	next := ""
	for _, row := range rows {
		if hasCursor && (row.CapturedAt > timestamp || row.CapturedAt == timestamp && row.ID >= id) {
			continue
		}
		if row.CapturedAt < start {
			break
		}
		if end > 0 && row.CapturedAt >= end || state != "" && row.Exported != (state == "exported") ||
			result != "" && row.Result != result || !row.matches(query) {
			continue
		}
		if len(page) == pageSize {
			last := page[len(page)-1]
			next = fmt.Sprintf("%d,%s", last.CapturedAt, last.ID)
			break
		}
		page = append(page, row)
	}
	respond(w, map[string]interface{}{"items": page, "next": next, "skipped": skipped})
}

func recordImage(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimPrefix(r.URL.Path, "/photo/")
	if !uuid.MatchString(id) {
		http.NotFound(w, r)
		return
	}
	if r.URL.Query().Has("thumb") {
		serveThumbnail(w, r, id)
		return
	}
	f, err := openSample(id, "photo.jpg")
	if err != nil {
		http.NotFound(w, r)
		return
	}
	defer f.Close()
	w.Header().Set("Content-Type", "image/jpeg")
	http.ServeContent(w, r, "photo.jpg", time.Time{}, f)
}
