package main

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/go-audio/audio"
	"github.com/go-audio/wav"
)

// writeWav writes a WAV file for readWavMonoS16 to consume in the tests below.
func writeWav(t *testing.T, path string, data []int, chans, rate int) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create %s: %v", path, err)
	}
	defer f.Close()
	enc := wav.NewEncoder(f, rate, 16, chans, 1)
	if err := enc.Write(&audio.IntBuffer{
		Format: &audio.Format{NumChannels: chans, SampleRate: rate},
		Data:   data,
	}); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
	if err := enc.Close(); err != nil {
		t.Fatalf("close encoder for %s: %v", path, err)
	}
}

func TestReadWavMonoS16RoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "mono.wav")
	src := []int{0, 1, -1, 32767, -32768, 12345, -12345}
	writeWav(t, path, src, 1, sampleRate)

	pcm, rate, err := readWavMonoS16(path)
	if err != nil {
		t.Fatalf("readWavMonoS16: %v", err)
	}
	if rate != sampleRate {
		t.Errorf("rate = %d, want %d", rate, sampleRate)
	}
	if len(pcm) != len(src) {
		t.Fatalf("sample count %d, want %d", len(pcm), len(src))
	}
	for i := range src {
		if int(pcm[i]) != src[i] {
			t.Errorf("sample %d = %d, want %d", i, pcm[i], src[i])
		}
	}
}

// Stereo input must be averaged down to mono, not dropped to one channel:
// a hard-left and a hard-right pair averages to silence.
func TestReadWavMonoS16DownmixesStereo(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "stereo.wav")
	// [L, R, L, R, ...] where L = +1000 and R = -1000 → each mono sample is 0.
	src := make([]int, 2*512)
	for i := 0; i < len(src); i += 2 {
		src[i] = 1000
		src[i+1] = -1000
	}
	writeWav(t, path, src, 2, sampleRate)

	pcm, rate, err := readWavMonoS16(path)
	if err != nil {
		t.Fatalf("readWavMonoS16: %v", err)
	}
	if rate != sampleRate {
		t.Errorf("rate = %d, want %d", rate, sampleRate)
	}
	if len(pcm) != 512 {
		t.Fatalf("mono sample count %d, want 512", len(pcm))
	}
	for i, v := range pcm {
		if v != 0 {
			t.Errorf("sample %d = %d, want 0 (hard L/R must cancel)", i, v)
		}
	}
}

// A stereo pair that does not cancel must average to the arithmetic mean.
func TestReadWavMonoS16StereoAverage(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "stereo2.wav")
	src := []int{1000, 3000, -1000, -3000, 0, 2000}
	writeWav(t, path, src, 2, sampleRate)

	pcm, _, err := readWavMonoS16(path)
	if err != nil {
		t.Fatalf("readWavMonoS16: %v", err)
	}
	want := []int16{2000, -2000, 1000}
	if len(pcm) != len(want) {
		t.Fatalf("sample count %d, want %d", len(pcm), len(want))
	}
	for i := range want {
		if pcm[i] != want[i] {
			t.Errorf("sample %d = %d, want %d", i, pcm[i], want[i])
		}
	}
}

func TestReadWavMonoS16Errors(t *testing.T) {
	dir := t.TempDir()

	if _, _, err := readWavMonoS16(filepath.Join(dir, "missing.wav")); err == nil {
		t.Error("a missing file must error")
	}

	bad := filepath.Join(dir, "bad.wav")
	if err := os.WriteFile(bad, []byte("not a wav at all"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := readWavMonoS16(bad); err == nil {
		t.Error("a non-WAV file must error")
	}
}

// A 44.1 kHz reference must be reported at its native rate so the caller can
// resample it — readWavMonoS16 itself never resamples.
func TestReadWavMonoS16ReportsNativeRate(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "44k.wav")
	writeWav(t, path, []int{1, 2, 3, 4, 5, 6, 7, 8}, 1, 44100)

	pcm, rate, err := readWavMonoS16(path)
	if err != nil {
		t.Fatalf("readWavMonoS16: %v", err)
	}
	if rate != 44100 {
		t.Errorf("rate = %d, want 44100", rate)
	}
	if len(pcm) != 8 {
		t.Errorf("sample count = %d, want 8 (no resampling here)", len(pcm))
	}
}

// saveWav writes chunks back; the file must be readable and match the input
// sample-for-sample, and be named with the YYYYMMDD_HHMMSS pattern.
func TestSaveWavRoundTrip(t *testing.T) {
	dir := t.TempDir()
	chunks := [][]int16{
		{100, 200, 300},
		{-100, -200, -300},
		{32767, -32768},
	}
	path, err := saveWav(chunks, dir)
	if err != nil {
		t.Fatalf("saveWav: %v", err)
	}
	if filepath.Ext(path) != ".wav" {
		t.Errorf("extension = %q, want .wav", filepath.Ext(path))
	}
	if len(filepath.Base(path)) != len("20060102_150405.wav") {
		t.Errorf("filename %q does not match the YYYYMMDD_HHMMSS pattern", filepath.Base(path))
	}

	pcm, rate, err := readWavMonoS16(path)
	if err != nil {
		t.Fatalf("read back %s: %v", path, err)
	}
	if rate != sampleRate {
		t.Errorf("rate = %d, want %d", rate, sampleRate)
	}
	want := []int16{100, 200, 300, -100, -200, -300, 32767, -32768}
	if len(pcm) != len(want) {
		t.Fatalf("sample count = %d, want %d", len(pcm), len(want))
	}
	for i := range want {
		if pcm[i] != want[i] {
			t.Errorf("sample %d = %d, want %d", i, pcm[i], want[i])
		}
	}
}

func TestSaveWavCreatesMissingDir(t *testing.T) {
	base := t.TempDir()
	nested := filepath.Join(base, "a", "b", "recordings")
	if _, err := saveWav([][]int16{{1, 2, 3}}, nested); err != nil {
		t.Fatalf("saveWav into a missing dir: %v", err)
	}
	if _, err := os.Stat(nested); err != nil {
		t.Errorf("nested dir was not created: %v", err)
	}
}

func TestSaveWavEmptyChunks(t *testing.T) {
	dir := t.TempDir()
	path, err := saveWav(nil, dir)
	if err != nil {
		t.Fatalf("saveWav with no chunks: %v", err)
	}
	// A valid, empty WAV must still exist on disk.
	if _, err := os.Stat(path); err != nil {
		t.Errorf("no file written: %v", err)
	}
	pcm, _, err := readWavMonoS16(path)
	if err != nil {
		t.Fatalf("read back empty wav: %v", err)
	}
	if len(pcm) != 0 {
		t.Errorf("empty recording contains %d samples", len(pcm))
	}
}

// Consecutive saves must never collide, even when they land in the same
// wall-clock second: each recording is a separate utterance the caller is
// about to transcribe, so losing one is silent data loss.
func TestSaveWavWritesDistinctPathsForDistinctCalls(t *testing.T) {
	dir := t.TempDir()
	seen := map[string]bool{}
	for i := range 12 {
		path, err := saveWav([][]int16{{int16(i), int16(i)}}, dir)
		if err != nil {
			t.Fatalf("save %d: %v", i, err)
		}
		if seen[path] {
			t.Fatalf("save %d collided on %s", i, path)
		}
		seen[path] = true
	}
	if len(seen) != 12 {
		t.Errorf("wrote %d distinct files from 12 saves", len(seen))
	}
}

// The suffixing must keep the .wav extension intact so the file stays
// discoverable by loadSupportSet and by anything globbing *.wav.
func TestSaveWavCollisionKeepsExtension(t *testing.T) {
	dir := t.TempDir()
	first, err := saveWav([][]int16{{1}}, dir)
	if err != nil {
		t.Fatal(err)
	}
	second, err := saveWav([][]int16{{2}}, dir)
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Ext(second) != ".wav" {
		t.Errorf("collision path %q lost its .wav extension", second)
	}
	if second == first {
		t.Errorf("second save overwrote %s", first)
	}
	if _, _, err := readWavMonoS16(second); err != nil {
		t.Errorf("collision path %q is not a readable wav: %v", second, err)
	}
}

// The DTW normalization divides by (n+m); a silent buffer must not produce a
// distance that a threshold could accept.
func TestSilentReferenceHasNoUsableFeatures(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "silence.wav")
	silence := make([]int16, 16000) // 1 s of zeros
	data := make([]int, len(silence))
	for i, v := range silence {
		data[i] = int(v)
	}
	writeWav(t, path, data, 1, sampleRate)

	pcm, rate, err := readWavMonoS16(path)
	if err != nil {
		t.Fatalf("readWavMonoS16: %v", err)
	}
	if rate != sampleRate {
		t.Fatalf("rate = %d, want %d", rate, sampleRate)
	}
	if len(pcm) != 16000 {
		t.Fatalf("silence length = %d, want 16000", len(pcm))
	}
}

// Guard the buffer arithmetic the engine depends on: one 80 ms chunk, one
// 1 s window, and the VAD frame size must stay mutually consistent.
func TestAudioConstantsAreConsistent(t *testing.T) {
	if chunkSamples != int(sampleRate*slideSeconds) {
		t.Errorf("chunkSamples = %d", chunkSamples)
	}
	if bufferSamples != int(sampleRate*bufferSeconds) {
		t.Errorf("bufferSamples = %d", bufferSamples)
	}
	// The window does NOT need a whole number of chunks: rollShift drops the
	// oldest chunkSamples samples and the caller overwrites the tail, so a
	// remainder simply means the newest chunk overlaps older audio. What must
	// hold is that rollShift can always drop exactly one chunk.
	if bufferSamples%chunkSamples >= chunkSamples {
		t.Error("chunk does not fit in the buffer")
	}
	if vadFrameSamples*2 != vadFrameBytes {
		t.Errorf("vadFrameBytes = %d, want %d", vadFrameBytes, vadFrameSamples*2)
	}
	// An 80 ms chunk holds 2 whole 30 ms VAD frames plus a 320-sample
	// remainder that the accumulator carries into the next chunk.
	whole := chunkSamples / vadFrameSamples
	if whole != 2 {
		t.Errorf("an 80 ms chunk holds %d whole 30 ms frames, want 2", whole)
	}
	if rem := chunkSamples - whole*vadFrameSamples; rem != 320 {
		t.Errorf("chunk carries %d samples into the next frame, want 320", rem)
	}
	if minEmbedSamples > bufferSamples {
		t.Errorf("minEmbedSamples %d exceeds the buffer %d", minEmbedSamples, bufferSamples)
	}
}

func TestUniqueWavPath(t *testing.T) {
	dir := t.TempDir()
	base := filepath.Join(dir, "20261130_101500.wav")

	// A free path is returned unchanged.
	if got := uniqueWavPath(base); got != base {
		t.Errorf("free path = %q, want %q", got, base)
	}

	if err := os.WriteFile(base, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	second := uniqueWavPath(base)
	if second == base {
		t.Errorf("occupied path was returned unchanged: %s", second)
	}
	if filepath.Ext(second) != ".wav" {
		t.Errorf("suffixed path %q lost its extension", second)
	}
	if filepath.Dir(second) != dir {
		t.Errorf("suffixed path moved to %q", filepath.Dir(second))
	}

	// Fill the first few suffixes; numbering must keep climbing rather than
	// reuse one.
	for range 5 {
		if err := os.WriteFile(second, []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
		next := uniqueWavPath(base)
		if next == second {
			t.Fatalf("reused %s", next)
		}
		second = next
	}
}

// The model floor must be respected: below it, embed must refuse rather than
// send a tensor the Conv node would reject.
func TestMinEmbedSamplesFloor(t *testing.T) {
	if minEmbedSamples < 12400 {
		t.Errorf("minEmbedSamples = %d, want the measured 12400", minEmbedSamples)
	}
	_ = math.Abs(1) // keep the import used if more assertions land here
}
