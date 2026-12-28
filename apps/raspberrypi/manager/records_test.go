package main

import (
	"encoding/json"
	"fmt"
	"image"
	"image/jpeg"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

func TestRecordBrowser(t *testing.T) {
	oldStore, oldInfo := store, mountInfo
	t.Cleanup(func() { store, mountInfo = oldStore, oldInfo })
	store = t.TempDir()
	mountInfo = store + "/mounts"
	if err := os.WriteFile(mountInfo, []byte("30 2 8:0 / /mnt/ssd rw - ext4 /dev/sda rw\n"), 0600); err != nil {
		t.Fatal(err)
	}
	id := func(n int) string { return fmt.Sprintf("aaaa0000-0000-4000-b000-%012d", n) }
	add := func(n int) {
		dir := store + "/pending/" + id(n)
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
		data := map[string]any{"id": id(n), "capturedAt": 1000 + n/2, "number": "桂A12345", "corners": [][2]float64{{0, 0}, {0.5, 0}, {0.5, 0.25}, {0, 0.25}}}
		if n == 21 {
			data["additionalPlates"] = []any{map[string]any{"number": "粤B9", "problem": "读数待核对", "corners": data["corners"]}}
		}
		if n == 1 {
			data["corners"] = nil
		}
		meta, _ := json.Marshal(data)
		if err := os.WriteFile(dir+"/sample.json", meta, 0600); err != nil {
			t.Fatal(err)
		}
	}
	for i := 1; i <= 21; i++ {
		add(i)
	}
	call := func(method, path, body string) *httptest.ResponseRecorder {
		r := httptest.NewRequest(method, path, strings.NewReader(body))
		r.Header.Set("X-Higgs-Action", "1")
		w := httptest.NewRecorder()
		api(w, r)
		return w
	}
	list := func(query string) ([]record, string) {
		w := call("GET", "/records?"+query, "")
		var page struct {
			Items []record
			Next  string
		}
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &page) != nil {
			t.Fatal(w.Body.String())
		}
		return page.Items, page.Next
	}
	first, cursor := list("")
	if len(first) != 20 || first[0].ID != id(21) || cursor == "" {
		t.Fatal("wrong order or page size")
	}
	add(22)
	last, _ := list("before=" + cursor)
	if len(last) != 1 || last[0].ID != id(1) || last[0].Result != "miss" {
		t.Fatal("new captures shifted pages")
	}
	matches, _ := list("q=b9&result=review&from=1010&until=1011&state=pending")
	if len(matches) != 1 || len(matches[0].Plates) != 2 {
		t.Fatal("secondary plate not found")
	}
	f, err := os.Create(store + "/pending/" + id(21) + "/photo.jpg")
	if err != nil {
		t.Fatal(err)
	}
	if err = jpeg.Encode(f, image.NewRGBA(image.Rect(0, 0, 200, 100)), nil); err != nil {
		t.Fatal(err)
	}
	f.Close()
	if err = os.Mkdir(store+"/exported", 0700); err != nil {
		t.Fatal(err)
	}
	if err = os.Rename(store+"/pending/"+id(21), store+"/exported/"+id(21)); err != nil {
		t.Fatal(err)
	}
	moved, _ := list("state=exported")
	if len(moved) != 1 || !moved[0].Exported {
		t.Fatal("exported sample missing")
	}
	for suffix, size := range map[string]image.Point{"": {200, 100}, "?thumb": {100, 25}} {
		w := call("GET", "/photo/"+id(21)+suffix, "")
		img, e := jpeg.Decode(w.Body)
		if e != nil || img.Bounds().Size() != size {
			t.Fatal("incorrect image", suffix, e)
		}
	}
	if call("GET", "/photo/../mounts", "").Code != 404 {
		t.Fatal("invalid photo path")
	}
	for _, bad := range []string{"", "{}", `{"ids":[]}`, `{"ids":["../"]}`, fmt.Sprintf(`{"ids":[%q,%q]}`, id(1), id(1))} {
		if call("POST", "/export/selected", bad).Code != 400 {
			t.Fatal("unsafe selection", bad)
		}
	}
}
