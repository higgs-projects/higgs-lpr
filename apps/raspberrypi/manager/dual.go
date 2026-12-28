package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image/jpeg"
	"io"
	"log"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"syscall"
	"time"
)

type lightPolicy struct {
	target, pending string
	since           time.Time
}

// A change requires consecutive observations on the same side of the dead band.
// Sensor loss cancels a pending transition, never a manual selection.
func (p *lightPolicy) update(c config, active string, lux *float64, now time.Time) {
	if c.Mode != "auto" {
		p.target, p.pending = c.Mode, ""
		return
	}
	if p.target == "" {
		p.target = "day"
	}
	if lux == nil {
		if active != "" {
			p.target = active
		}
		p.pending = ""
		return
	}
	next, seconds := "", 0
	if *lux < float64(c.DarkLux) {
		next, seconds = "night", c.DarkSeconds
	}
	if *lux > float64(c.BrightLux) {
		next, seconds = "day", c.BrightSeconds
	}
	if next == p.target || next == "" {
		p.pending = ""
		return
	}
	if p.pending != next {
		p.pending, p.since = next, now
		return
	}
	if now.Sub(p.since) >= time.Duration(seconds)*time.Second {
		p.target, p.pending = next, ""
	}
}

type dualState struct {
	Active, Target, Starting, Pending, Failed string
	Lux                                       *float64
	SensorError, Deferred                     bool
}

func dualStatus() *dualState {
	path := captureRun + "/dual.json"
	st, err := os.Stat(path)
	if err != nil || time.Since(st.ModTime()) > 4*time.Second {
		return nil
	}
	b, err := os.ReadFile(path)
	var s dualState
	if err != nil || json.Unmarshal(b, &s) != nil {
		return nil
	}
	return &s
}

func (s dualState) publish() {
	b, _ := json.Marshal(s)
	path := captureRun + "/dual.json"
	if os.WriteFile(path+".tmp", b, 0600) == nil {
		os.Rename(path+".tmp", path)
	}
}

type profile struct {
	name, device, format        string
	width, height, fps, shutter int
}

func cameraProfile(c config, name string) profile {
	if name == "night" {
		return profile{name, c.NightDevice, c.NightFormat, c.NightWidth, c.NightHeight, c.NightFPS, 0}
	}
	return profile{name, strconv.Itoa(c.Camera), "mjpeg", c.Width, c.Height, c.FPS, c.Shutter}
}

func (p profile) command(ctx context.Context) *exec.Cmd {
	if p.name == "night" {
		// A frame-only child uses the same V4L2 converter, with no ONNX sessions.
		cmd := exec.CommandContext(ctx, filepath.Join(filepath.Dir(os.Args[0]), "higgs-capture"), "--v4l2-feed", strconv.Itoa(p.fps))
		cmd.Env = append(os.Environ(), "VIDEO_DEVICE="+p.device, "VIDEO_FORMAT="+p.format,
			"WIDTH="+strconv.Itoa(p.width), "HEIGHT="+strconv.Itoa(p.height))
		return cmd
	}
	args := []string{"--nopreview", "--timeout", "0", "--codec", "mjpeg", "--camera", p.device,
		"--width", strconv.Itoa(p.width), "--height", strconv.Itoa(p.height), "--framerate", strconv.Itoa(p.fps), "--output", "-"}
	if p.shutter > 0 {
		args = append(args, "--shutter", strconv.Itoa(p.shutter))
	}
	return exec.CommandContext(ctx, "rpicam-vid", args...)
}

type feed struct {
	profile
	cancel        context.CancelFunc
	ack           chan struct{}
	started, last time.Time
}
type cameraEvent struct {
	from *feed
	jpeg []byte
	err  error
}

// Only scan newly arrived bytes. The reader owns one reusable JPEG buffer and
// waits for the writer to finish before touching it again.
func scanJPEG() bufio.SplitFunc {
	offset := 2
	inScan := false
	end := []byte{0xff, 0xd9}
	return func(data []byte, eof bool) (int, []byte, error) {
		if len(data) < 2 {
			return 0, nil, nil
		}
		// UVC packets can have alignment padding between images.
		if data[0] != 0xff || data[1] != 0xd8 {
			if i := bytes.Index(data, []byte{0xff, 0xd8}); i > 0 {
				return i, nil, nil
			}
			return len(data) - 1, nil, nil
		}
		// Skip APP/EXIF segments by length, including any embedded thumbnails.
		for !inScan && len(data) >= offset+4 {
			if data[offset] != 0xff {
				return 0, nil, errors.New("invalid JPEG header")
			}
			marker := data[offset+1]
			if marker == 0xff {
				offset++
				continue
			}
			length := int(binary.BigEndian.Uint16(data[offset+2:]))
			if length < 2 {
				return 0, nil, errors.New("invalid JPEG segment")
			}
			offset += 2 + length
			inScan = marker == 0xda
		}
		if !inScan || len(data) <= offset {
			return 0, nil, nil
		}
		if i := bytes.Index(data[offset:], end); i >= 0 {
			size := offset + i + 2
			offset, inScan = 2, false
			return size, data[:size], nil
		}
		offset = len(data) - 1
		return 0, nil, nil
	}
}

func (f *feed) read(ctx context.Context, events chan<- cameraEvent) error {
	cmd := f.command(ctx)
	cmd.Stderr = os.Stderr
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	if err = cmd.Start(); err != nil {
		return err
	}
	defer func() { f.cancel(); pipe.Close(); cmd.Wait() }()
	scanner := bufio.NewScanner(pipe)
	scanner.Buffer(make([]byte, 256<<10), 16<<20)
	scanner.Split(scanJPEG())
	// Do the startup checks here so the other camera can keep streaming while
	// a single candidate frame is decoded. No extra decoding after handover.
	warm := 0
	for scanner.Scan() {
		if warm < 3 {
			info, e := jpeg.DecodeConfig(bytes.NewReader(scanner.Bytes()))
			if e != nil || info.Width != f.width || info.Height != f.height {
				return fmt.Errorf("unexpected JPEG %dx%d, requested %dx%d", info.Width, info.Height, f.width, f.height)
			}
			warm++
			if warm < 3 {
				continue
			}
			if _, err := jpeg.Decode(bytes.NewReader(scanner.Bytes())); err != nil {
				return err
			}
		}
		select {
		case events <- cameraEvent{from: f, jpeg: scanner.Bytes()}:
		case <-ctx.Done():
			return ctx.Err()
		}
		select {
		case <-f.ack:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	if err := scanner.Err(); err != nil {
		return err
	}
	return io.EOF
}

func launchFeed(ctx context.Context, p profile, events chan<- cameraEvent) *feed {
	child, cancel := context.WithCancel(ctx)
	f := &feed{profile: p, cancel: cancel, ack: make(chan struct{}, 1), started: time.Now()}
	go func() {
		err := f.read(child, events)
		select {
		case events <- cameraEvent{from: f, err: err}:
		case <-ctx.Done():
		}
	}()
	return f
}

// The persistent C++ consumer sees an ID and a big-endian length followed by
// the original JPEG. No re-encoding, and no inference or recording in standby.
func writeFrame(w io.Writer, name string, jpg []byte) error {
	var h [5]byte
	h[0] = name[0]
	binary.BigEndian.PutUint32(h[1:], uint32(len(jpg)))
	if _, err := w.Write(h[:]); err != nil {
		return err
	}
	_, err := w.Write(jpg)
	return err
}

type lightSample struct {
	address int
	lux     float64
	err     error
}

func runDual() error {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	return switchCameras(ctx, os.Stdout, measureLux, launchFeed)
}

type startFeed func(context.Context, profile, chan<- cameraEvent) *feed

func switchCameras(ctx context.Context, out io.Writer, readLux func(int) (float64, error), start startFeed) error {
	c, err := configFile()
	if err != nil {
		return err
	}
	events := make(chan cameraEvent)
	samples := make(chan lightSample, 1)
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	var active, candidate *feed
	defer func() {
		if active != nil {
			active.cancel()
		}
		if candidate != nil {
			candidate.cancel()
		}
		os.Remove(captureRun + "/dual.json")
	}()
	var policy lightPolicy
	var state dualState
	var lastSample time.Time
	measuring := false
	sample := func() {
		if measuring {
			return
		}
		measuring = true
		go func(addr int) {
			lux, err := readLux(addr)
			samples <- lightSample{addr, lux, err}
		}(c.LightAddress)
	}
	retry := map[string]time.Time{}
	fail := func(f *feed, err error) {
		log.Printf("%s camera: %v", f.name, err)
		retry[f.name] = time.Now().Add(30 * time.Second)
		state.Failed = f.name
		f.cancel()
		if f == active {
			active = nil
			state.Active = ""
		}
		if f == candidate {
			candidate = nil
		}
	}
	reconcile := func() {
		now := time.Now()
		desired := policy.target
		if active == nil && now.Before(retry[desired]) {
			if desired == "day" {
				desired = "night"
			} else {
				desired = "day"
			}
		}
		p := cameraProfile(c, desired)
		if candidate != nil && (p != candidate.profile || desired == state.Active) {
			candidate.cancel()
			candidate = nil
		}
		if candidate == nil && desired != state.Active && !now.Before(retry[desired]) {
			candidate = start(ctx, p, events)
		}
		state.Starting = ""
		if candidate != nil {
			state.Starting = candidate.name
		}
		state.Deferred = active != nil && active.profile != cameraProfile(c, active.name)
		state.Target, state.Pending = policy.target, policy.pending
		state.publish()
	}
	policy.update(c, "", nil, time.Now())
	sample()
	reconcile()
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ticker.C:
			now := time.Now()
			if newConfig, e := configFile(); e == nil && newConfig.Source == "dual" && c != newConfig {
				if newConfig.LightAddress != c.LightAddress {
					state.Lux = nil
				}
				c = newConfig
				policy = lightPolicy{target: state.Active}
				policy.update(c, state.Active, nil, now)
				retry = map[string]time.Time{}
				state.Failed = ""
			}
			if !lastSample.IsZero() && now.Sub(lastSample) > 2500*time.Millisecond {
				state.Lux = nil
				state.SensorError = true
				policy.update(c, state.Active, nil, now)
			}
			if candidate != nil && now.Sub(candidate.started) > 8*time.Second {
				fail(candidate, errors.New("startup timeout"))
			}
			if active != nil && now.Sub(active.last) > 4*time.Second {
				fail(active, errors.New("stream stalled"))
			}
			sample()
			reconcile()
		case s := <-samples:
			measuring = false
			if s.address != c.LightAddress {
				continue
			}
			lastSample = time.Now()
			state.SensorError = s.err != nil
			if s.err != nil {
				state.Lux = nil
			} else {
				state.Lux = &s.lux
			}
			policy.update(c, state.Active, state.Lux, lastSample)
			reconcile()
		case ev := <-events:
			f := ev.from
			if f != active && f != candidate {
				continue
			}
			if ev.err != nil {
				fail(f, ev.err)
				reconcile()
				continue
			}
			f.last = time.Now()
			if err := writeFrame(out, f.name, ev.jpeg); err != nil {
				return err
			}
			f.ack <- struct{}{}
			if f == candidate {
				if active != nil {
					active.cancel()
				}
				active, candidate = f, nil
				state.Active = f.name
				if state.Failed == f.name {
					state.Failed = ""
				}
				reconcile()
			}
		}
	}
}
