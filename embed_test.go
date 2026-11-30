package main

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/microsoft/onnxruntime/go/onnxruntime"
)

// newTestSession opens the vendored model. It reuses the process-wide ORT
// environment the engine sets up, so it must run after onnxruntime.Init().
func newTestSession(t *testing.T) *onnxruntime.Session {
	t.Helper()
	lib := onnxLibraryPath()
	if lib == "" {
		t.Skip("libonnxruntime.so not found: set WW_ORT_LIB")
	}
	onnxruntime.SetSharedLibraryPath(lib)
	if err := onnxruntime.Init(); err != nil {
		t.Skipf("onnxruntime init: %v", err)
	}
	opts, err := onnxruntime.NewSessionOptions()
	if err != nil {
		t.Fatalf("session options: %v", err)
	}
	t.Cleanup(func() { _ = opts.Close() })

	model := firstExisting(
		filepath.Join(sideDir, "models", "speech-embedding.onnx"),
		"models/speech-embedding.onnx",
		"../wakeword-go-port/models/speech-embedding.onnx",
	)
	if model == "" {
		t.Skip("models/speech-embedding.onnx not found next to the test binary")
	}
	sess, err := onnxruntime.NewSession(model, opts)
	if err != nil {
		t.Fatalf("load model %s: %v", model, err)
	}
	t.Cleanup(func() { _ = sess.Close() })
	return sess
}

// The model's output is [1, T, 1, 96] and the engine consumes emb[0, :, 0, :].T,
// so a live buffer must come back as exactly 96 rows.
func TestEmbedReturnsNinetySixRows(t *testing.T) {
	sess := newTestSession(t)
	pcm := make([]int16, bufferSamples) // 1 s of silence: reproducible, valid length
	features, err := embed(sess, pcm)
	if err != nil {
		t.Fatalf("embed on %d samples: %v", len(pcm), err)
	}
	if len(features) != 96 {
		t.Fatalf("feature rows = %d, want 96", len(features))
	}
	frames := len(features[0])
	if frames <= 0 {
		t.Fatalf("frame count = %d, want > 0", frames)
	}
	for k, row := range features {
		if len(row) != frames {
			t.Fatalf("row %d has %d frames, want %d", k, len(row), frames)
		}
	}
}

// Anything below the measured floor must be refused outright rather than sent
// to the Conv node, which rejects short inputs.
func TestEmbedRejectsShortInput(t *testing.T) {
	sess := newTestSession(t)
	for _, n := range []int{0, 1, 1000, minEmbedSamples - 1} {
		if _, err := embed(sess, make([]int16, n)); err == nil {
			t.Errorf("embed on %d samples (%d below the floor) should have failed", n, minEmbedSamples-n)
		}
	}
}

// Exactly at the floor, the model must still run.
func TestEmbedAcceptsFloorLength(t *testing.T) {
	sess := newTestSession(t)
	pcm := make([]int16, minEmbedSamples)
	for i := range pcm {
		pcm[i] = int16((i * 37) % 60000) // deterministic non-zero content
	}
	features, err := embed(sess, pcm)
	if err != nil {
		t.Fatalf("embed at the %d-sample floor: %v", minEmbedSamples, err)
	}
	if len(features) != 96 {
		t.Errorf("feature rows = %d, want 96", len(features))
	}
}

// The int16 input must be scaled into [-1, 1). Model outputs are unconstrained
// learned features, so the check here is on the INPUT side: the same samples
// read as raw int16 → float32 would be ~3.3e4, and the model would either
// reject them or return saturated garbage. Reading them scaled makes the
// embedding well-behaved, which these assertions verify indirectly by
// checking opposite-polarity signals produce genuinely different features.
func TestEmbedScalesInt16IntoUnitRange(t *testing.T) {
	sess := newTestSession(t)

	pcm := make([]int16, bufferSamples)
	for i := range pcm {
		pcm[i] = 32767
	}
	hi, err := embed(sess, pcm)
	if err != nil {
		t.Fatalf("embed on full-scale positive input: %v", err)
	}
	for i := range pcm {
		pcm[i] = -32768
	}
	lo, err := embed(sess, pcm)
	if err != nil {
		t.Fatalf("embed on full-scale negative input: %v", err)
	}

	// If the input were passed through unscaled, both inputs would saturate
	// the model identically and the features would match. They must not.
	if len(hi[0]) != len(lo[0]) {
		t.Fatalf("frame counts differ: %d vs %d", len(hi[0]), len(lo[0]))
	}
	identical := true
	for k := range hi {
		for f := range hi[k] {
			if hi[k][f] != lo[k][f] {
				identical = false
			}
		}
	}
	if identical {
		t.Error("opposite-polarity inputs produced identical features: the int16 → float32 scaling is suspect")
	}

	// Well-scaled input must not produce non-finite features.
	for _, m := range []matrix{hi, lo} {
		for _, row := range m {
			for _, v := range row {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					t.Fatalf("full-scale input produced a non-finite feature %v", v)
				}
			}
		}
	}
}

// A sine at a fixed frequency must embed consistently, and a much quieter
// version of the same sine must land closer to silence than the loud one —
// the embedding has to be amplitude-sensitive in the way librosa's pipeline is.
func TestEmbedRespondsToAmplitude(t *testing.T) {
	sess := newTestSession(t)

	loud := make([]int16, bufferSamples)
	quiet := make([]int16, bufferSamples)
	silence := make([]int16, bufferSamples)
	for i := range bufferSamples {
		loud[i] = int16(12000 * math.Sin(float64(i)*0.03))
		quiet[i] = int16(120 * math.Sin(float64(i)*0.03))
	}
	fLoud, err := embed(sess, loud)
	if err != nil {
		t.Fatal(err)
	}
	fQuiet, err := embed(sess, quiet)
	if err != nil {
		t.Fatal(err)
	}
	fSilence, err := embed(sess, silence)
	if err != nil {
		t.Fatal(err)
	}

	dLoud := dtwCosineNormalizedDistance(fLoud, fSilence)
	dQuiet := dtwCosineNormalizedDistance(fQuiet, fSilence)
	if math.IsNaN(dLoud) || math.IsNaN(dQuiet) {
		t.Skipf("silence features are degenerate (loud=%.4f quiet=%.4f)", dLoud, dQuiet)
	}
	// The 100x quieter signal must be no farther from silence than the loud one.
	if dQuiet > dLoud {
		t.Errorf("quiet-to-silence distance %.6f exceeds loud-to-silence %.6f: embedding is not amplitude-sensitive", dQuiet, dLoud)
	}
}

// The same input must produce the same features: the detection loop re-embeds
// the rolling buffer on every chunk, so any nondeterminism would show up as
// scoring jitter.
func TestEmbedIsDeterministic(t *testing.T) {
	sess := newTestSession(t)
	pcm := make([]int16, bufferSamples)
	for i := range pcm {
		pcm[i] = int16(math.Sin(float64(i)*0.05) * 8000)
	}
	a, err := embed(sess, pcm)
	if err != nil {
		t.Fatalf("first embed: %v", err)
	}
	b, err := embed(sess, pcm)
	if err != nil {
		t.Fatalf("second embed: %v", err)
	}
	if len(a) != len(b) {
		t.Fatalf("row counts differ: %d vs %d", len(a), len(b))
	}
	for k := range a {
		if len(a[k]) != len(b[k]) {
			t.Fatalf("row %d frame counts differ: %d vs %d", k, len(a[k]), len(b[k]))
		}
		for f := range a[k] {
			if a[k][f] != b[k][f] {
				t.Fatalf("row %d frame %d differs: %v vs %v", k, f, a[k][f], b[k][f])
			}
		}
	}
}

// Silence is a valid model input (the warm-up path uses it), so it must
// embed without error. Its features are near-zero, so scoring it against
// itself must not blow up into a NaN.
func TestEmbedSilenceIsValid(t *testing.T) {
	sess := newTestSession(t)
	features, err := embed(sess, make([]int16, bufferSamples))
	if err != nil {
		t.Fatalf("embed on silence: %v", err)
	}
	if len(features) != 96 {
		t.Errorf("feature rows = %d, want 96", len(features))
	}
	// The rolling buffer is all zeros at startup, so the very first scoring
	// pass runs on exactly this input and must produce a finite distance.
	if d := dtwCosineNormalizedDistance(features, features); math.IsNaN(d) {
		t.Errorf("silence scored against itself gave NaN")
	}
}

// The shipped references must load and embed through the same path the engine
// uses at startup, and each must yield 96 rows of usable features.
func TestLoadSupportSetOnShippedRefs(t *testing.T) {
	dir := firstExisting(
		filepath.Join(sideDir, "refs"),
		"refs",
		"../wakeword-go-port/refs",
	)
	if dir == "" {
		t.Skip("refs/ not found next to the test binary")
	}
	sess := newTestSession(t)

	prev := eng.ortSession
	eng.ortSession = sess
	defer func() { eng.ortSession = prev }()

	support, err := loadSupportSet(dir)
	if err != nil {
		t.Fatalf("loadSupportSet(%s): %v", dir, err)
	}
	if len(support) == 0 {
		t.Fatal("no references loaded")
	}
	for _, r := range support {
		if len(r.features) != 96 {
			t.Errorf("%s: %d feature rows, want 96", r.name, len(r.features))
		}
		if r.name == "" {
			t.Error("reference loaded with an empty name")
		}
	}
}

// An empty refs folder must be a hard error — the engine refuses to run
// without at least one usable reference.
func TestLoadSupportSetEmptyDirFails(t *testing.T) {
	sess := newTestSession(t)
	prev := eng.ortSession
	eng.ortSession = sess
	defer func() { eng.ortSession = prev }()

	if _, err := loadSupportSet(t.TempDir()); err == nil {
		t.Error("an empty refs folder must fail, not silently detect nothing")
	}
	if _, err := loadSupportSet(filepath.Join(t.TempDir(), "does-not-exist")); err == nil {
		t.Error("a missing refs folder must fail")
	}
}

// A folder holding only non-WAV files must fail the same way.
func TestLoadSupportSetIgnoresNonWav(t *testing.T) {
	sess := newTestSession(t)
	prev := eng.ortSession
	eng.ortSession = sess
	defer func() { eng.ortSession = prev }()

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("not audio"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := loadSupportSet(dir); err == nil {
		t.Error("a folder with no .wav files must fail")
	}
}
