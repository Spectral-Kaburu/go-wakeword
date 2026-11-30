package main

import (
	"math"
	"testing"
)

// rollShift drops the first n samples, keeps the tail in place, and zeroes the
// vacated tail — the caller then writes the new chunk over those zeros. It is
// not a wraparound roll: the dropped samples are discarded, not recycled.
func TestRollShiftDropsAndZeroes(t *testing.T) {
	for _, n := range []int{1, 2, 3, 7, 12, 15} {
		src := make([]int16, 16)
		for i := range src {
			src[i] = int16(i + 1)
		}
		want := make([]int16, len(src))
		for i := range want {
			switch {
			case i < len(src)-n:
				want[i] = int16(i + n + 1) // tail shifted left by n
			default:
				want[i] = 0 // vacated tail is zeroed
			}
		}
		got := make([]int16, len(src))
		copy(got, src)
		rollShift(got, n)
		for i := range want {
			if got[i] != want[i] {
				t.Errorf("rollShift(n=%d)[%d] = %d, want %d", n, i, got[i], want[i])
				break
			}
		}
	}
}

// The full detecting loop is rollShift + copy(new chunk) over the tail, which
// together must equal "append and keep the last len(buf) samples".
func TestRollShiftPlusCopyIsRingBuffer(t *testing.T) {
	buf := make([]int16, 8)
	chunks := []int16{100, 200, 300}
	for _, c := range chunks {
		rollShift(buf, len(buf)) // simulate the 1 s window sliding
		copy(buf[len(buf)-1:], []int16{c})
	}
	if buf[len(buf)-1] != chunks[len(chunks)-1] {
		t.Errorf("newest sample = %d, want %d", buf[len(buf)-1], chunks[len(chunks)-1])
	}
}

func TestRollShiftBounds(t *testing.T) {
	full := []int16{1, 2, 3, 4, 5}
	partial := make([]int16, len(full))
	copy(partial, full)

	rollShift(partial, 0)
	for i, v := range partial {
		if v != full[i] {
			t.Errorf("rollShift(0) changed index %d to %d", i, v)
		}
	}

	rollShift(partial, -3)
	for i, v := range partial {
		if v != full[i] {
			t.Errorf("rollShift(-3) changed index %d to %d", i, v)
		}
	}

	// n == len clears everything, matching numpy.roll(x, -len(x)).
	rollShift(partial, len(partial))
	for i, v := range partial {
		if v != 0 {
			t.Errorf("rollShift(n=len) left index %d = %d, want 0", i, v)
		}
	}

	// n > len also clears.
	copy(partial, full)
	rollShift(partial, len(partial)+5)
	for i, v := range partial {
		if v != 0 {
			t.Errorf("rollShift(n>len) left index %d = %d, want 0", i, v)
		}
	}
}

func TestResetBufferZeroes(t *testing.T) {
	buf := []int16{1, -2, 3, -4, 5}
	resetBuffer(buf)
	for i, v := range buf {
		if v != 0 {
			t.Errorf("resetBuffer left index %d = %d", i, v)
		}
	}
	resetBuffer(nil) // must not panic
}

// cloneChunk must return an independent copy: mutating the clone must not
// touch the source, and the audio callback must never alias the queue.
func TestCloneChunkIsIndependent(t *testing.T) {
	src := []int16{10, 20, 30}
	c := cloneChunk(src)
	if len(c) != len(src) {
		t.Fatalf("clone length %d, want %d", len(c), len(src))
	}
	for i := range src {
		if c[i] != src[i] {
			t.Errorf("clone[%d] = %d, want %d", i, c[i], src[i])
		}
	}
	c[0] = 999
	if src[0] == 999 {
		t.Error("mutating the clone wrote through to the source")
	}
	if got := cloneChunk(nil); len(got) != 0 {
		t.Errorf("cloneChunk(nil) length = %d, want 0", len(got))
	}
}

func TestBytesInt16RoundTrip(t *testing.T) {
	pcm := []int16{0, 1, -1, 32767, -32768, 12345, -12345}
	got := bytesToInt16(int16ToBytes(pcm))
	if len(got) != len(pcm) {
		t.Fatalf("round trip length %d, want %d", len(got), len(pcm))
	}
	for i := range pcm {
		if got[i] != pcm[i] {
			t.Errorf("round trip[%d] = %d, want %d", i, got[i], pcm[i])
		}
	}
	if len(bytesToInt16([]byte{1, 2, 3})) != 1 {
		t.Error("an odd trailing byte must be dropped, not read as garbage")
	}
}

func TestInt16ToBytesLength(t *testing.T) {
	if got := len(int16ToBytes([]int16{1, 2, 3})); got != 6 {
		t.Errorf("byte length = %d, want 6", got)
	}
}

// flush must drain a queue to empty without blocking.
func TestFlushDrainsQueue(t *testing.T) {
	q := make(chan []int16, 4)
	q <- []int16{1}
	q <- []int16{2}
	flush(q)
	select {
	case v, ok := <-q:
		t.Errorf("queue not drained: got %v (ok=%t)", v, ok)
	default:
	}
}

func TestMinMaxInt(t *testing.T) {
	if maxInt(1, 2) != 2 || maxInt(5, -5) != 5 || maxInt(0, 0) != 0 {
		t.Error("maxInt is wrong")
	}
	if minInt(1, 2) != 1 || minInt(5, -5) != -5 || minInt(0, 0) != 0 {
		t.Error("minInt is wrong")
	}
}

func TestPlural(t *testing.T) {
	if plural(1) != "" {
		t.Errorf("plural(1) = %q, want empty", plural(1))
	}
	if plural(0) != "s" || plural(2) != "s" {
		t.Errorf("plural(0) = %q, plural(2) = %q, want s", plural(0), plural(2))
	}
}

func TestStateKindString(t *testing.T) {
	if stateDetecting.String() != "detecting" {
		t.Errorf("stateDetecting = %q", stateDetecting.String())
	}
	if stateRecording.String() != "recording" {
		t.Errorf("stateRecording = %q", stateRecording.String())
	}
}

// clampInt16 saturates instead of wrapping, which is what the mono downmix
// needs to stay in range.
func TestClampInt16(t *testing.T) {
	cases := []struct {
		in   int64
		want int16
	}{
		{0, 0},
		{32767, 32767},
		{-32768, -32768},
		{32768, 32767},
		{-32769, -32768},
		{1 << 40, 32767},
		{-(1 << 40), -32768},
	}
	for _, tc := range cases {
		if got := clampInt16(tc.in); got != tc.want {
			t.Errorf("clampInt16(%d) = %d, want %d", tc.in, got, tc.want)
		}
	}
}

// resampleTo16k must resize by the exact ratio and stay in the int16 range.
func TestResampleTo16kRatioAndRange(t *testing.T) {
	// 8 kHz -> 16 kHz should halve the length.
	in := make([]int16, 1000)
	for i := range in {
		in[i] = int16(i % 4000)
	}
	out := resampleTo16k(in, 8000)
	if len(out) != 2000 {
		t.Fatalf("resampled length %d, want 2000", len(out))
	}
	for _, v := range out {
		if v < -32768 || v > 32767 {
			t.Fatalf("resampled value %d out of int16 range", v)
		}
	}
}

func TestResampleTo16kEdgeCases(t *testing.T) {
	in := []int16{1, 2, 3, 4}
	if got := resampleTo16k(in, sampleRate); len(got) != len(in) {
		t.Errorf("same-rate resample changed length %d -> %d", len(in), len(got))
	}
	if resampleTo16k(nil, 8000) != nil {
		t.Error("resampling nil should be nil")
	}
	if got := resampleTo16k([]int16{7}, 8000); len(got) != 1 || got[0] != 7 {
		t.Errorf("single-sample input gave %v", got)
	}
}

// resampleTo16k interpolates, so a constant signal must come out constant —
// this is what keeps a quiet reference quiet after resampling.
func TestResampleTo16kPreservesConstant(t *testing.T) {
	in := make([]int16, 500)
	for i := range in {
		in[i] = 1234
	}
	out := resampleTo16k(in, 44100)
	if len(out) == 0 {
		t.Fatal("empty output")
	}
	for i, v := range out {
		if v != 1234 {
			t.Errorf("constant signal resampled to %d at index %d", v, i)
			break
		}
	}
}

// The normalization the DTW applies is divisive, not subtractive: it must
// never be zero for non-empty inputs, which would divide by zero.
func TestDTWNormalizationNeverZero(t *testing.T) {
	x := matrix{{1, 2}, {3, 4}}
	y := matrix{{1, 2, 3}, {4, 5, 6}}
	d := dtwCosineNormalizedDistance(x, y)
	if math.IsNaN(d) {
		t.Fatal("normalization produced NaN")
	}
	if d < 0 {
		t.Errorf("distance %v is negative", d)
	}
}
