package mnist

import (
	_ "embed"
	"encoding/binary"
)

// TODO: implement a generic idx format parser and writer?

var images [][]byte
var labels []byte

//go:embed train-images-idx3-ubyte
var trainImages []byte

//go:embed train-labels-idx1-ubyte
var trainLabels []byte

//go:embed t10k-images-idx3-ubyte
var t10kImages []byte

//go:embed t10k-labels-idx1-ubyte
var t10kLabels []byte

// Don't really care about error handling here.
// I'd prefer to parse and convert data to my format once and
// autogenerate a ready to use package, but compilig huge files
// is too hard of a job for the go compiler.
func readbe(b *[]byte, v any) {
	n, err := binary.Decode(*b, binary.BigEndian, v)
	if err != nil {
		panic(err.Error())
	}
	*b = (*b)[n:]
}

func parseImages(b []byte) {
	var magic, n, r, c uint32
	readbe(&b, &magic)
	if magic != 2051 {
		panic("invalid magic")
	}
	readbe(&b, &n)
	readbe(&b, &r)
	readbe(&b, &c)
	if r != 28 || c != 28 {
		panic("invalid dimensions")
	}
	for i := 0; i < int(n); i++ {
		img := make([]byte, r*c)
		for j := 0; j < int(r); j++ {
			for k := 0; k < int(c); k++ {
				var p byte
				readbe(&b, &p)
				img[j*int(c)+k] = p
			}
		}
		images = append(images, img)
	}
}

func parseLabels(b []byte) {
	var magic, n uint32
	readbe(&b, &magic)
	if magic != 2049 {
		panic("invalid magic")
	}
	readbe(&b, &n)
	for i := 0; i < int(n); i++ {
		var l byte
		readbe(&b, &l)
		if l > 9 {
			panic("invalid label")
		}
		labels = append(labels, l)
	}
}

func Load() [][2][]float64 {
	parseImages(trainImages)
	parseLabels(trainLabels)
	parseImages(t10kImages)
	parseLabels(t10kLabels)
	if len(images) != len(labels) {
		panic("images and labels don't match")
	}
	digits := [][]float64{
		{1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
		{0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
		{0, 0, 1, 0, 0, 0, 0, 0, 0, 0},
		{0, 0, 0, 1, 0, 0, 0, 0, 0, 0},
		{0, 0, 0, 0, 1, 0, 0, 0, 0, 0},
		{0, 0, 0, 0, 0, 1, 0, 0, 0, 0},
		{0, 0, 0, 0, 0, 0, 1, 0, 0, 0},
		{0, 0, 0, 0, 0, 0, 0, 1, 0, 0},
		{0, 0, 0, 0, 0, 0, 0, 0, 1, 0},
		{0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
	}
	data := make([][2][]float64, len(images))
	for i := range images {
		data[i][0] = make([]float64, 28*28)
		for j := range images[i] {
			data[i][0][j] = float64(images[i][j]) / 255.0
		}
		data[i][1] = digits[labels[i]]
	}
	return data
}
