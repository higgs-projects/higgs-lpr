//go:build !linux

package main

import "errors"

func measureLux(int) (float64, error) {
	return 0, errors.New("BH1750 requires Linux i2c-dev")
}
