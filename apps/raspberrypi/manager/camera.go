package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

var videoDevice = regexp.MustCompile(`^/dev/video[0-9]{1,4}$`)

// Enumerate names only. Probing a busy node could interrupt the active stream.
func videoDevices() []string {
	paths, _ := filepath.Glob("/dev/video*")
	nodes := []string{}
	for _, path := range paths {
		if videoDevice.MatchString(path) {
			nodes = append(nodes, path)
		}
	}
	return nodes
}

func hasRTSP() bool {
	st, err := os.Stat(state + "/rtsp.url")
	return err == nil && st.Mode().IsRegular() && st.Size() > 0
}

// The camera address can contain a password or token. It is write-only in the
// API and stored separately from the environment passed to systemd.
func readCameraRequest(body io.Reader) (config, string, error) {
	var input struct {
		config
		RTSPURL string
	}
	input.config = defaults()
	input.FPS = 0 // Require an explicit rate, including from older clients.
	decoder := json.NewDecoder(body)
	decoder.DisallowUnknownFields()
	if decoder.Decode(&input) != nil || decoder.Decode(new(any)) != io.EOF || !input.valid() {
		return config{}, "", errors.New("请检查相机类型、设备、格式、尺寸、帧率和曝光时间")
	}
	address := input.RTSPURL
	if input.Source == "rtsp" && address == "" && !hasRTSP() {
		return config{}, "", errors.New("请填写 RTSP 地址")
	}
	if address != "" {
		u, err := url.Parse(address)
		if input.Source != "rtsp" || !strings.HasPrefix(address, "rtsp://") || len(address) > 1536 || strings.ContainsAny(address, " \t\r\n") ||
			err != nil || u.Hostname() == "" || u.Fragment != "" || strings.HasSuffix(u.Host, ":") {
			return config{}, "", errors.New("请输入完整的 rtsp:// 地址，特殊字符请使用 URL 编码")
		}
		if port := u.Port(); port != "" {
			n, err := strconv.Atoi(port)
			if err != nil || n < 1 || n > 65535 {
				return config{}, "", errors.New("RTSP 端口无效")
			}
		}
	}
	return input.config, address, nil
}

type dualConfig struct {
	Mode, NightDevice, NightFormat                               string
	NightWidth, NightHeight, NightFPS                            int
	LightAddress, DarkLux, BrightLux, DarkSeconds, BrightSeconds int
}

type config struct {
	dualConfig
	Source, Device, Format, Transport   string
	Camera, Width, Height, FPS, Shutter int
	Record, Misses                      bool
}

func defaults() config {
	return config{
		Source: "libcamera", Device: "/dev/video0", Format: "mjpeg", Transport: "tcp",
		Width: 1456, Height: 1088, FPS: 30, Record: true,
		dualConfig: dualConfig{
			Mode: "auto", NightDevice: "/dev/video0", NightFormat: "uyvy422",
			NightWidth: 1920, NightHeight: 1080, NightFPS: 30,
			LightAddress: 0x23, DarkLux: 30, BrightLux: 100, DarkSeconds: 10, BrightSeconds: 15,
		},
	}
}

func (c config) valid() bool {
	switch c.Source {
	case "libcamera", "v4l2", "rtsp", "dual":
	default:
		return false
	}
	if c.Mode != "auto" && c.Mode != "day" && c.Mode != "night" {
		return false
	}
	return (c.Transport == "tcp" || c.Transport == "udp") && c.Camera >= 0 && c.Camera <= 7 &&
		validVideo(c.Device, c.Format, c.Width, c.Height, c.FPS) &&
		validVideo(c.NightDevice, c.NightFormat, c.NightWidth, c.NightHeight, c.NightFPS) &&
		c.Shutter >= 0 && c.Shutter <= 1000000 && ((c.Source != "libcamera" && c.Source != "dual") || c.Shutter <= 1000000/c.FPS) &&
		(c.LightAddress == 0x23 || c.LightAddress == 0x5c) &&
		c.DarkLux >= 1 && c.DarkLux < c.BrightLux && c.BrightLux <= 54000 &&
		c.DarkSeconds >= 1 && c.DarkSeconds <= 600 && c.BrightSeconds >= 1 && c.BrightSeconds <= 600
}

func validVideo(device, format string, w, h, fps int) bool {
	switch format {
	case "mjpeg", "yuyv422", "uyvy422", "nv12", "h264":
	default:
		return false
	}
	return videoDevice.MatchString(device) && w >= 320 && w <= 4096 && w%2 == 0 && h >= 240 && h <= 2160 && h%2 == 0 && fps >= 1 && fps <= 120
}

func configFile() (config, error) {
	c := defaults()
	data, err := os.ReadFile(state + "/camera.env")
	if errors.Is(err, os.ErrNotExist) {
		return c, nil
	}
	if err != nil {
		return c, err
	}
	for _, line := range strings.Fields(string(data)) {
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			return c, errors.New("参数文件损坏")
		}
		switch k {
		case "DUAL_MODE":
			c.Mode = v
			continue
		case "NIGHT_DEVICE":
			c.NightDevice = v
			continue
		case "NIGHT_FORMAT":
			c.NightFormat = v
			continue
		case "CAMERA_SOURCE":
			c.Source = v
			continue
		case "VIDEO_DEVICE":
			c.Device = v
			continue
		case "VIDEO_FORMAT":
			c.Format = v
			continue
		case "RTSP_TRANSPORT":
			c.Transport = v
			continue
		}
		n, e := strconv.Atoi(v)
		if e != nil {
			return c, e
		}
		switch k {
		case "NIGHT_WIDTH":
			c.NightWidth = n
		case "NIGHT_HEIGHT":
			c.NightHeight = n
		case "NIGHT_FPS":
			c.NightFPS = n
		case "LIGHT_ADDRESS":
			c.LightAddress = n
		case "DARK_LUX":
			c.DarkLux = n
		case "BRIGHT_LUX":
			c.BrightLux = n
		case "DARK_SECONDS":
			c.DarkSeconds = n
		case "BRIGHT_SECONDS":
			c.BrightSeconds = n
		case "CAMERA":
			c.Camera = n
		case "WIDTH":
			c.Width = n
		case "HEIGHT":
			c.Height = n
		case "FPS":
			c.FPS = n
		case "SHUTTER_US":
			c.Shutter = n
		case "RECORD":
			c.Record = n == 1
		case "KEEP_MISSES":
			c.Misses = n == 1
		default:
			return c, errors.New("未知相机参数")
		}
	}
	if !c.valid() {
		return c, errors.New("相机参数超出范围")
	}
	return c, nil
}
func bit(b bool) int {
	if b {
		return 1
	}
	return 0
}
func saveConfig(c config, address string) error {
	if address != "" {
		if err := saveSetting("rtsp.url", address+"\n"); err != nil {
			return err
		}
	}
	data := fmt.Sprintf("CAMERA=%d\nWIDTH=%d\nHEIGHT=%d\nFPS=%d\nSHUTTER_US=%d\nRECORD=%d\nKEEP_MISSES=%d\n", c.Camera, c.Width, c.Height, c.FPS, c.Shutter, bit(c.Record), bit(c.Misses))
	data += fmt.Sprintf("CAMERA_SOURCE=%s\nVIDEO_DEVICE=%s\nVIDEO_FORMAT=%s\nRTSP_TRANSPORT=%s\n", c.Source, c.Device, c.Format, c.Transport)
	data += fmt.Sprintf("DUAL_MODE=%s\nNIGHT_DEVICE=%s\nNIGHT_FORMAT=%s\nNIGHT_WIDTH=%d\nNIGHT_HEIGHT=%d\nNIGHT_FPS=%d\n", c.Mode, c.NightDevice, c.NightFormat, c.NightWidth, c.NightHeight, c.NightFPS)
	data += fmt.Sprintf("LIGHT_ADDRESS=%d\nDARK_LUX=%d\nBRIGHT_LUX=%d\nDARK_SECONDS=%d\nBRIGHT_SECONDS=%d\n", c.LightAddress, c.DarkLux, c.BrightLux, c.DarkSeconds, c.BrightSeconds)
	return saveSetting("camera.env", data)
}
