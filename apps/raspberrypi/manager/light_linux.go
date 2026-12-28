package main

import (
	"encoding/binary"
	"io"
	"os"
	"syscall"
	"time"
)

// One-shot high resolution: the BH1750 sleeps between samples. Never force
// access to an I2C address already owned by a kernel driver.
func measureLux(address int) (float64, error) {
	f, err := os.OpenFile("/dev/i2c-1", os.O_RDWR, 0)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	const i2cSlave = 0x0703
	if _, _, errno := syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), i2cSlave, uintptr(address)); errno != 0 {
		return 0, errno
	}
	if _, err = f.Write([]byte{0x20}); err != nil {
		return 0, err
	}
	time.Sleep(185 * time.Millisecond)
	var data [2]byte
	if _, err = io.ReadFull(f, data[:]); err != nil {
		return 0, err
	}
	return float64(binary.BigEndian.Uint16(data[:])) / 1.2, nil
}
