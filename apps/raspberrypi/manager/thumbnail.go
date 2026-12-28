package main

import (
	"bytes"
	"image"
	"image/jpeg"
	"io"
	"math"
	"net/http"
)

// Only one JPEG decode at a time, even when multiple phones open the list.
// Cache just the last 96 small previews in RAM. Nothing is written to the SSD.
var thumbnailSlot = make(chan struct{}, 1)
var thumbnails = make(map[string][]byte)
var thumbnailOrder []string

func serveThumbnail(w http.ResponseWriter, r *http.Request, id string) {
	select {
	case thumbnailSlot <- struct{}{}:
	case <-r.Context().Done():
		return
	}
	key := store + "/" + id
	data := thumbnails[key]
	if data == nil {
		data = thumbnail(id)
		if data != nil {
			if len(thumbnailOrder) >= 96 {
				delete(thumbnails, thumbnailOrder[0])
				thumbnailOrder = thumbnailOrder[1:]
			}
			thumbnails[key] = data
			thumbnailOrder = append(thumbnailOrder, key)
		}
	}
	<-thumbnailSlot
	if data == nil {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "image/jpeg")
	w.Write(data)
}

func thumbnail(id string) []byte {
	row, err := readRecord(id)
	if err != nil {
		return nil
	}
	f, err := openSample(id, "photo.jpg")
	if err != nil {
		return nil
	}
	defer f.Close()
	cfg, err := jpeg.DecodeConfig(f)
	if err != nil || cfg.Width > 8192 || cfg.Height > 8192 || cfg.Width*cfg.Height > 24000000 {
		return nil
	}
	if _, err = f.Seek(0, io.SeekStart); err != nil {
		return nil
	}
	scene, err := jpeg.Decode(io.LimitReader(f, 16<<20))
	if err != nil {
		return nil
	}
	box := scene.Bounds()
	if len(row.Plates) > 0 {
		left, top, right, bottom := 1., 1., 0., 0.
		for _, p := range row.Plates[0].Corners {
			left = math.Min(left, p[0])
			top = math.Min(top, p[1])
			right = math.Max(right, p[0])
			bottom = math.Max(bottom, p[1])
		}
		width, height := float64(cfg.Width), float64(cfg.Height)
		crop := image.Rect(int(left*width), int(top*height), int(math.Ceil(right*width)), int(math.Ceil(bottom*height))).Intersect(box)
		if !crop.Empty() {
			box = crop
		}
	}
	scale := math.Min(1, math.Min(240/float64(box.Dx()), 120/float64(box.Dy())))
	width, height := int(math.Ceil(float64(box.Dx())*scale)), int(math.Ceil(float64(box.Dy())*scale))
	small := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			small.Set(x, y, scene.At(box.Min.X+x*box.Dx()/width, box.Min.Y+y*box.Dy()/height))
		}
	}
	var out bytes.Buffer
	if jpeg.Encode(&out, small, &jpeg.Options{Quality: 85}) != nil {
		return nil
	}
	return out.Bytes()
}
