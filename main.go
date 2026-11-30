// go-wakeword is a self-contained wake-word detector for Linux.
//
// It captures 16 kHz mono S16 audio in 80 ms blocks, scores a rolling 1 s
// buffer against reference embeddings with a normalized DTW-cosine distance,
// and on wake-word detection records the following utterance with WebRTC VAD
// end-of-speech detection. Recordings are saved as WAV and announced on stdout
// as `DETECTED:<path>`; PAUSE / RESUME / SHUTDOWN arrive on stdin; SIGTERM
// shuts down through the normal exit path.
//
// Detection needs no training and no pretrained wake-word model: drop a few
// recordings of your phrase into refs/ and the engine matches live audio
// against them.
//
// The numerical semantics ported from `local-wake` (lwake, MIT) are:
//
//   - embedding: speech-embedding.onnx, input "samples:0" (float32 raw
//     waveform in [-1,1]), output "default" of shape [1, T, 1, 96];
//     the feature matrix is emb[0, :, 0, :] transposed → (96, T).
//   - cost: scipy cdist(metric='cosine'), i.e. 1 - dot/(|a||b|), NaN when
//     either operand has zero norm.
//   - DP step pattern: [[1,1],[0,1],[1,0]] with weights add=0, mul=1
//     (librosa's hardcoded default_steps).
//   - normalization: total cost / (nFrames1 + nFrames2).
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/gen2brain/malgo"
	"github.com/go-audio/audio"
	"github.com/go-audio/wav"
	"github.com/microsoft/onnxruntime/go/onnxruntime"
	"github.com/rolandhe/go-vad"
)

// ─── Audio constants ────────────────────────────────────────────────────────

const (
	sampleRate = 16000

	bufferSeconds = 1.0
	slideSeconds  = 0.080

	chunkSamples  = int(sampleRate * slideSeconds) // 1280 samples per chunk (80 ms)
	bufferSamples = int(sampleRate * bufferSeconds)

	// webrtcvad requires frames of exactly 10/20/30 ms. We receive 80 ms
	// chunks (1280 samples), accumulate bytes and slice 30 ms frames out of
	// the accumulator one at a time.
	vadFrameMS      = 30
	vadFrameSamples = sampleRate * vadFrameMS / 1000 // 480 samples
	vadFrameBytes   = vadFrameSamples * 2            // 960 bytes (int16)

	// minEmbedSamples is the model's hard floor, measured by probing the Conv
	// node: inputs below 12400 samples are rejected. Our refs run 12736-17344
	// samples and the rolling buffer is 16000, so this only bites on a
	// pathologically short reference.
	minEmbedSamples = 12400
)

// ─── Sound notification paths ───────────────────────────────────────────────

var (
	sideDir   string
	soundWake string
	soundStop string
)

// eng is the single engine instance. main() only parses flags and drives the
// lifecycle; everything runtime lives on it.
var eng engine

// engine holds every runtime piece so the state machine has one home.
type engine struct {
	// config
	refsDir          string
	threshold        float64
	vadMode          vad.Mode
	vadSilence       float64
	preSpeechTimeout float64
	recordingsDir    string

	// inference
	ortSession *onnxruntime.Session
	support    []refFeatures

	// audio
	ctx     *malgo.AllocatedContext
	mic     *malgo.Device
	queue   chan []int16
	monitor *vadState

	// ducking
	duck *pulseDuck

	// lifecycle
	paused bool
	stop   chan struct{}

	// detecting state: rolling 1 s buffer
	wwBuffer []int16
}

func main() {
	// Defaults resolve against the binary's directory so a deployed binary
	// behaves like the Python sidecar did relative to __file__.
	exe, err := os.Executable()
	if err != nil {
		log.Fatalf("cannot resolve executable path: %v", err)
	}
	if r, err := filepath.EvalSymlinks(exe); err == nil {
		sideDir = filepath.Dir(r)
	} else {
		sideDir = filepath.Dir(exe)
	}

	flag.StringVar(&eng.refsDir, "refs", resolveRefs(filepath.Join(sideDir, "refs")),
		"folder of wake-phrase reference .wav recordings (default $WW_REFS, else <dir>/refs)")
	flag.Float64Var(&eng.threshold, "threshold", 0.1,
		"DTW cosine distance threshold (0-1); detection fires when the closest reference scores BELOW it")
	vadMode := flag.Int("vad-mode", 2, "WebRTC VAD aggressiveness 0-3 (2 = default; raise for noisy rooms)")
	flag.Float64Var(&eng.vadSilence, "vad-silence", 1.2,
		"seconds of continuous silence that ends a recording")
	flag.Float64Var(&eng.preSpeechTimeout, "pre-speech-timeout", 5.0,
		"seconds to wait for the first speech after wake; then discard")
	flag.StringVar(&eng.recordingsDir, "recordings-dir", filepath.Join(sideDir, "recordings"),
		"directory where WAV recordings are saved")
	modelFlag := flag.String("model", "", "path to speech-embedding.onnx (default <dir>/models/speech-embedding.onnx)")
	flag.Parse()

	if *vadMode < 0 || *vadMode > 3 {
		log.Fatalf("vad-mode must be 0-3, got %d", *vadMode)
	}
	eng.vadMode = vad.Mode(*vadMode)
	if !(eng.threshold > 0 && eng.threshold < 1) {
		log.Fatalf("threshold must be in (0, 1), got %v", eng.threshold)
	}

	soundWake = filepath.Join(sideDir, "sound_on_short.wav")
	soundStop = filepath.Join(sideDir, "sound_off_short.wav")
	modelPath := *modelFlag
	if modelPath == "" {
		modelPath = firstExisting(
			filepath.Join(sideDir, "models", "speech-embedding.onnx"),
			"models/speech-embedding.onnx")
	}

	if err := run(modelPath); err != nil {
		log.Fatalf("%v", err)
	}
	log.Printf("[INFO] exiting")
}

func resolveRefs(def string) string {
	if v := strings.TrimSpace(os.Getenv("WW_REFS")); v != "" {
		return v
	}
	return def
}

func firstExisting(candidates ...string) string {
	for _, c := range candidates {
		if c == "" {
			continue
		}
		if _, err := os.Stat(c); err == nil {
			return c
		}
	}
	return ""
}

// ─── Logging ─────────────────────────────────────────────────────────────────

func logStatus(kind, msg string) {
	log.Printf("[STATUS] (%s) %s", kind, msg)
}

func logInfof(format string, args ...any) { log.Printf("[INFO] "+format, args...) }
func logWarnf(format string, args ...any) { log.Printf("[WARN] "+format, args...) }
func logDebugf(format string, args ...any) {
	log.Printf("[DEBUG] "+format, args...)
}
func logErrorf(format string, args ...any) { log.Printf("[ERROR] "+format, args...) }

// ─── Lifecycle ───────────────────────────────────────────────────────────────

func run(modelPath string) error {
	// ── ONNX Runtime ───────────────────────────────────────────────────────
	lib := onnxLibraryPath()
	if lib == "" {
		return fmt.Errorf("libonnxruntime.so not found: set WW_ORT_LIB to its path")
	}
	logInfof("using ORT lib %s", lib)
	onnxruntime.SetSharedLibraryPath(lib)
	if err := onnxruntime.Init(); err != nil {
		return fmt.Errorf("onnxruntime init: %w", err)
	}
	defer onnxruntime.Shutdown()

	opts, err := onnxruntime.NewSessionOptions()
	if err != nil {
		return fmt.Errorf("session options: %w", err)
	}
	defer opts.Close()
	// Match lwake's configuration: one intra-op thread keeps inference latency
	// predictable and avoids oversubscribing the machine.
	_ = opts.SetIntraOpNumThreads(1)

	if _, err := os.Stat(modelPath); err != nil {
		return fmt.Errorf("model not found at %s: %w", modelPath, err)
	}
	sess, err := onnxruntime.NewSession(modelPath, opts)
	if err != nil {
		return fmt.Errorf("load model %s: %w", modelPath, err)
	}
	defer sess.Close()
	eng.ortSession = sess

	// ── Reference set ──────────────────────────────────────────────────────
	support, err := loadSupportSet(eng.refsDir)
	if err != nil {
		return err
	}
	eng.support = support
	logStatus("started",
		fmt.Sprintf("engine started  —  %d ref%s loaded  |  threshold=%.2f  |  refs → %s",
			len(support), plural(len(support)), eng.threshold, eng.refsDir))

	// ── Warm-up: pay the allocation cost now and assert the 16000-sample
	//    inference path works (the model has a hard minimum input length).
	warm, err := embed(sess, make([]int16, bufferSamples))
	if err != nil {
		return fmt.Errorf("warm-up inference on %d samples: %w", bufferSamples, err)
	}
	for _, r := range support {
		dtwCosineNormalizedDistance(warm, r.features)
	}

	// ── Audio capture ──────────────────────────────────────────────────────
	ctx, err := malgo.InitContext(nil, malgo.ContextConfig{}, nil)
	if err != nil {
		return fmt.Errorf("malgo context: %w", err)
	}
	defer ctx.Free()
	eng.ctx = ctx

	eng.queue = make(chan []int16, 16)
	eng.monitor = newVadState(eng.vadMode, eng.vadSilence)
	eng.duck = newPulseDuck()
	if err := eng.openMic(); err != nil {
		return err
	}
	defer eng.closeMic()

	eng.wwBuffer = make([]int16, bufferSamples)
	eng.stop = make(chan struct{})
	defer close(eng.stop)

	// ── Signals and stdin ──────────────────────────────────────────────────
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)

	stdinCh := make(chan string)
	go func() {
		defer close(stdinCh)
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 0, 64*1024), 64*1024)
		for sc.Scan() {
			select {
			case stdinCh <- sc.Text():
			case <-eng.stop:
				return
			}
		}
	}()

	state := stateDetecting
	var recChunks [][]int16
	preSpeechCount := 0
	preSpeechLimit := maxInt(1, int(eng.preSpeechTimeout/slideSeconds))

	for {
		select {
		case <-eng.stop:
			return nil
		default:
		}

		// ── Pause handling ───────────────────────────────────────────────────
		if eng.paused {
			// Stop the device BEFORE flushing so no stale chunk survives into
			// the next session (Python does the same, in this order).
			eng.stopMic()
			flush(eng.queue)
			// If we were mid-recording, abandon it cleanly.
			if state == stateRecording {
				logStatus("discarded", "recording discarded  (engine paused)")
				eng.duck.restore()
				playSound(soundStop)
				state = stateDetecting
				recChunks = nil
				eng.monitor.reset()
				preSpeechCount = 0
				resetBuffer(eng.wwBuffer)
			}
			// Park until RESUME / SHUTDOWN / signal.
			select {
			case <-eng.stop:
				return nil
			case <-sigCh:
				logStatus("stopped", "engine stopped  (SIGTERM)")
				return nil
			case cmd := <-stdinCh:
				if cmd == "RESUME" {
					eng.paused = false
					logStatus("resumed", "engine resumed — listening for wake word")
				}
				if cmd == "SHUTDOWN" {
					logStatus("stopped", "engine stopped  (shutdown command)")
					return nil
				}
			case <-time.After(50 * time.Millisecond):
			}
			continue
		}

		if !eng.mic.IsStarted() {
			if err := eng.mic.Start(); err != nil {
				logErrorf("mic start: %v", err)
				time.Sleep(100 * time.Millisecond)
				continue
			}
		}

		// ── Drain one chunk, or handle an IPC / signal event ────────────────
		var chunk []int16
		select {
		case c, ok := <-eng.queue:
			if !ok {
				continue
			}
			chunk = c
		case <-sigCh:
			logStatus("stopped", "engine stopped  (SIGTERM)")
			return nil
		case cmd := <-stdinCh:
			switch cmd {
			case "PAUSE":
				eng.paused = true
				logStatus("paused", "engine paused")
			case "RESUME":
				eng.paused = false
				logStatus("resumed", "engine resumed — listening for wake word")
			case "SHUTDOWN":
				logStatus("stopped", "engine stopped  (shutdown command)")
				return nil
			case "":
			default:
				logWarnf("unknown IPC command: %q", cmd)
			}
			continue
		}

		// ═══════════════════════════════════════════════════════════════════
		//  DETECTING — wakeword inference
		// ═══════════════════════════════════════════════════════════════════
		if state == stateDetecting {
			rollShift(eng.wwBuffer, len(chunk))
			copy(eng.wwBuffer[len(eng.wwBuffer)-len(chunk):], chunk)

			features, err := embed(eng.ortSession, eng.wwBuffer)
			if err != nil {
				logWarnf("empty embedding — skipping chunk: %v", err)
				continue
			}
			name, distance := bestDistance(features, support)
			logDebugf("scored chunk distance=%.4f best=%s threshold=%.2f", distance, name, eng.threshold)

			if distance < eng.threshold {
				logStatus("detected",
					fmt.Sprintf("wake word detected!  dist=%.4f  ref=%s", distance, name))
				eng.duck.mute() // mute media before recording starts
				playSound(soundWake)
				state = stateRecording
				recChunks = nil
				eng.monitor.reset()
				preSpeechCount = 0
				resetBuffer(eng.wwBuffer) // clear so re-trigger is impossible
				logStatus("recording", "recording started — listening for speech")
			}
			continue
		}

		// ═══════════════════════════════════════════════════════════════════
		//  RECORDING — capture audio + VAD
		// ═══════════════════════════════════════════════════════════════════
		recChunks = append(recChunks, cloneChunk(chunk))
		eng.monitor.feed(chunk)

		logDebugf("vad chunk speech_seen=%t silence_expired=%t chunks=%d",
			eng.monitor.speechSeen(), eng.monitor.silenceExpired(), len(recChunks))

		// Pre-speech timeout
		if !eng.monitor.speechSeen() {
			preSpeechCount++
			if preSpeechCount >= preSpeechLimit {
				logStatus("discarded",
					fmt.Sprintf("no speech detected within %.1fs — discarding", eng.preSpeechTimeout))
				eng.duck.restore()
				playSound(soundStop)
				state = stateDetecting
				recChunks = nil
				eng.monitor.reset()
				preSpeechCount = 0
				flush(eng.queue)
				continue
			}
		}

		// End-of-speech
		if eng.monitor.silenceExpired() {
			durS := float64(len(recChunks)) * slideSeconds
			wavPath, saveErr := saveWav(recChunks, eng.recordingsDir)
			if saveErr != nil {
				logErrorf("save wav: %v", saveErr)
			} else {
				eng.duck.restore() // unmute media before announcing
				playSound(soundStop)

				logStatus("saved",
					fmt.Sprintf("recording saved  (%.1fs, ended by silence)  path=%s  dur=%.1fs  reason=silence",
						durS, filepath.Base(wavPath), durS))

				fmt.Printf("DETECTED:%s\n", wavPath)
			}

			state = stateDetecting
			recChunks = nil
			eng.monitor.reset()
			preSpeechCount = 0
			flush(eng.queue)
		}
	}
}

// ─── State machine helpers ───────────────────────────────────────────────────

type stateKind int

const (
	stateDetecting stateKind = iota
	stateRecording
)

func (s stateKind) String() string {
	if s == stateRecording {
		return "recording"
	}
	return "detecting"
}

func plural(n int) string {
	if n == 1 {
		return ""
	}
	return "s"
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// rollShift mirrors numpy.roll(buf, -n): the first n samples are dropped and
// the tail is left zeroed for the caller to overwrite.
func rollShift(buf []int16, n int) {
	if n <= 0 {
		return
	}
	if n >= len(buf) {
		resetBuffer(buf)
		return
	}
	copy(buf, buf[n:])
	for i := len(buf) - n; i < len(buf); i++ {
		buf[i] = 0
	}
}

func resetBuffer(buf []int16) {
	for i := range buf {
		buf[i] = 0
	}
}

func cloneChunk(c []int16) []int16 {
	out := make([]int16, len(c))
	copy(out, c)
	return out
}

func flush(q chan []int16) {
	for {
		select {
		case <-q:
		default:
			return
		}
	}
}

// ─── Audio capture (malgo) ───────────────────────────────────────────────────

// staging is a reusable scratch buffer touched only by the audio thread: the
// callback copies into it and then queues a freshly allocated slice, so the
// queue never aliases a buffer reused by Pause/Resume.
var staging = make([]byte, chunkSamples*2)

func (e *engine) openMic() error {
	cfg := malgo.DeviceConfig{
		DeviceType:         malgo.Capture,
		SampleRate:         sampleRate,
		PeriodSizeInFrames: uint32(chunkSamples),
	}

	callbacks := malgo.DeviceCallbacks{
		// pIn is raw S16 interleaved bytes. Never run inference or pactl here
		// (Python queues instead too), and never block the audio thread: a
		// full queue backpressure on the device thread can wedge capture.
		Data: func(pOut, pIn []byte, frames uint32) {
			n := minInt(len(staging)/2, int(frames))
			if n <= 0 {
				return
			}
			copy(staging, pIn[:n*2])
			chunk := bytesToInt16(staging[:n*2])
			select {
			case e.queue <- chunk:
			default: // drop, the consumer is behind
			}
		},
	}

	dev, err := malgo.InitDevice(e.ctx.Context, cfg, callbacks)
	if err != nil {
		return fmt.Errorf("init capture device: %w", err)
	}
	e.mic = dev
	if err := dev.Start(); err != nil {
		dev.Uninit()
		e.mic = nil
		return fmt.Errorf("start capture device: %w", err)
	}
	return nil
}

func (e *engine) stopMic() {
	if e.mic != nil && e.mic.IsStarted() {
		if err := e.mic.Stop(); err != nil {
			logWarnf("mic stop: %v", err)
		}
	}
}

func (e *engine) closeMic() {
	if e.mic == nil {
		return
	}
	e.stopMic()
	e.mic.Uninit()
	e.mic = nil
}

func bytesToInt16(b []byte) []int16 {
	out := make([]int16, len(b)/2)
	for i := range out {
		out[i] = int16(uint16(b[2*i]) | uint16(b[2*i+1])<<8)
	}
	return out
}

func int16ToBytes(pcm []int16) []byte {
	b := make([]byte, len(pcm)*2)
	for i, s := range pcm {
		b[2*i] = byte(s)
		b[2*i+1] = byte(s >> 8)
	}
	return b
}

// ─── Embedding + DTW ─────────────────────────────────────────────────────────

type refFeatures struct {
	name     string
	features matrix
}

// matrix is features laid out as [dim][frame], i.e. lwake's (96, T) result of
// emb[0, :, 0, :].T.
type matrix [][]float64

// embed runs the speech-embedding model on int16 PCM and returns the (96, T)
// feature matrix, exactly like lwake's extract_embedding_features(y=...).
func embed(sess *onnxruntime.Session, pcm []int16) (matrix, error) {
	if len(pcm) < minEmbedSamples {
		return nil, fmt.Errorf("input %d samples below model minimum %d", len(pcm), minEmbedSamples)
	}
	y := make([]float32, len(pcm))
	for i, s := range pcm {
		y[i] = float32(s) / 32768.0
	}
	in, err := onnxruntime.CreateTensor([]int64{1, int64(len(y))}, y)
	if err != nil {
		return nil, err
	}
	defer in.Close()

	// context.Background() is required: a nil context panics in the bindings.
	// The output name must be listed explicitly too.
	out, err := sess.Run(context.Background(),
		map[string]*onnxruntime.Tensor{"samples:0": in}, []string{"default"})
	if err != nil {
		return nil, err
	}
	t, ok := out["default"]
	if !ok {
		for _, v := range out {
			v.Close()
		}
		return nil, fmt.Errorf("model output %q missing", "default")
	}
	defer t.Close()

	flat, err := onnxruntime.TensorData[float32](t)
	if err != nil {
		return nil, err
	}
	shape := t.Shape()
	// Expected [1, T, 1, 96].
	if len(shape) != 4 {
		return nil, fmt.Errorf("unexpected output shape %v (want [1,T,1,96])", shape)
	}
	tFrames := int(shape[1])
	dim := int(shape[3])
	if tFrames <= 0 || dim <= 0 || len(flat) < tFrames*dim {
		return nil, fmt.Errorf("output %d floats too small for shape %v", len(flat), shape)
	}
	// emb[0, t, 0, k] → features[k][t]
	m := make(matrix, dim)
	for k := range m {
		m[k] = make([]float64, tFrames)
		for t := range tFrames {
			m[k][t] = float64(flat[t*dim+k])
		}
	}
	return m, nil
}

// transpose flips [dim][frame] into [frame][dim], which is what the cosine
// cost and the DP both consume.
func transpose(m matrix) matrix {
	if len(m) == 0 {
		return nil
	}
	t := make(matrix, len(m[0]))
	for f := range t {
		t[f] = make([]float64, len(m))
		for k := range t[f] {
			t[f][k] = m[k][f]
		}
	}
	return t
}

// cosineCost mirrors scipy.spatial.distance.cdist(metric='cosine'):
// 1 - dot/(|a||b|), NaN when either vector has zero norm.
func cosineCost(a, b []float64) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	na = math.Sqrt(na)
	nb = math.Sqrt(nb)
	if na == 0 || nb == 0 {
		return math.NaN()
	}
	return 1.0 - dot/(na*nb)
}

// dtwCosineNormalizedDistance computes librosa.sequence.dtw(metric='cosine')[-1,-1]
// divided by (nFrames1 + nFrames2) — lwake's scorer.
//
// The DP follows librosa's default_steps exactly: diagonal (1,1), vertical
// (1,0) and horizontal (0,1) with add=0 / mul=1 weights, so the recurrence is
// C[i,j] = min(C[i-1,j-1], C[i-1,j], C[i,j-1]) + cost(i,j). Only two rows are
// kept live; the matrix is single-digit frames in practice.
func dtwCosineNormalizedDistance(f1, f2 matrix) float64 {
	xT, yT := transpose(f1), transpose(f2)
	n, m := len(xT), len(yT)
	if n == 0 || m == 0 {
		return math.Inf(1)
	}
	inf := math.Inf(1)

	prev := make([]float64, m+1)
	cur := make([]float64, m+1)
	for j := range m + 1 {
		prev[j] = inf
	}
	prev[0] = 0

	for i := 1; i <= n; i++ {
		for j := range m + 1 {
			cur[j] = inf
		}
		xi := xT[i-1]
		for j := 1; j <= m; j++ {
			best := inf
			if v := prev[j-1]; v < best { // diagonal (1,1)
				best = v
			}
			if v := prev[j]; v < best { // vertical (1,0)
				best = v
			}
			if v := cur[j-1]; v < best { // horizontal (0,1)
				best = v
			}
			// A NaN cost (zero-norm vector) propagates as NaN, exactly as the
			// scipy accumulation does; NaN never wins a min() so it can never
			// be selected as a path.
			cur[j] = best + cosineCost(xi, yT[j-1])
		}
		prev, cur = cur, prev
	}
	if math.IsInf(prev[m], 1) || math.IsNaN(prev[m]) {
		return math.Inf(1)
	}
	return prev[m] / float64(n+m)
}

func bestDistance(features matrix, support []refFeatures) (string, float64) {
	bestName := ""
	best := math.Inf(1)
	for _, r := range support {
		d := dtwCosineNormalizedDistance(features, r.features)
		if d < best {
			best, bestName = d, r.name
		}
	}
	return bestName, best
}

// ─── Reference loading ───────────────────────────────────────────────────────

func loadSupportSet(dir string) ([]refFeatures, error) {
	if _, err := os.Stat(dir); err != nil {
		return nil, fmt.Errorf("reference folder does not exist: %s", dir)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		if strings.EqualFold(filepath.Ext(e.Name()), ".wav") {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)

	var support []refFeatures
	for _, name := range names {
		pcm, rate, err := readWavMonoS16(filepath.Join(dir, name))
		if err != nil {
			logErrorf("failed to load reference %s: %v", name, err)
			continue
		}
		if rate != sampleRate {
			// The Python path (librosa.load) resamples to 16 kHz.
			pcm = resampleTo16k(pcm, rate)
		}
		features, err := embed(eng.ortSession, pcm)
		if err != nil {
			logErrorf("reference %s produced no features: %v", name, err)
			continue
		}
		support = append(support, refFeatures{name: name, features: features})
		logInfof("loaded reference file=%s frames=%d", name, len(features[0]))
	}
	if len(support) == 0 {
		return nil, fmt.Errorf("no usable .wav references in %s — record some with 'make refs' (3-4 samples recommended)", dir)
	}
	return support, nil
}

// readWavMonoS16 decodes a WAV file to mono int16 PCM in the native int16
// range. Multi-channel input is averaged down to mono.
func readWavMonoS16(path string) ([]int16, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()

	dec := wav.NewDecoder(f)
	if !dec.IsValidFile() {
		return nil, 0, fmt.Errorf("%s is not a valid wav file", path)
	}
	buf, err := dec.FullPCMBuffer()
	if err != nil {
		return nil, 0, fmt.Errorf("%s: %w", path, err)
	}
	rate := int(buf.Format.SampleRate)
	chans := int(buf.Format.NumChannels)
	if chans < 1 {
		chans = 1
	}
	// buf.Data holds native-scale sample values (int16 values for 16-bit).
	out := make([]int16, len(buf.Data)/chans)
	for i := range out {
		var sum int64
		for c := range chans {
			sum += int64(buf.Data[i*chans+c])
		}
		out[i] = clampInt16(sum / int64(chans))
	}
	return out, rate, nil
}

func clampInt16(v int64) int16 {
	if v > 32767 {
		return 32767
	}
	if v < -32768 {
		return -32768
	}
	return int16(v)
}

// resampleTo16k is a linear-interpolation resampler, used only when a
// non-16 kHz reference is dropped into refs/ (the Python path resamples too).
func resampleTo16k(pcm []int16, fromRate int) []int16 {
	if fromRate == sampleRate || len(pcm) < 2 {
		return pcm
	}
	outLen := len(pcm) * sampleRate / fromRate
	out := make([]int16, outLen)
	for i := range out {
		pos := float64(i) * float64(len(pcm)) / float64(outLen)
		idx := int(pos)
		if idx >= len(pcm)-1 {
			out[i] = pcm[len(pcm)-1]
			continue
		}
		frac := pos - float64(idx)
		out[i] = int16(math.Round(float64(pcm[idx])*(1-frac) + float64(pcm[idx+1])*frac))
	}
	return out
}

// ─── WAV saving ──────────────────────────────────────────────────────────────

// uniqueWavPath makes path free by appending -1, -2, … before the extension.
// Filenames are second-granular, so a very short -vad-silence (or a machine
// fast enough to finish two utterances inside one second) would otherwise
// silently overwrite the earlier recording.
func uniqueWavPath(path string) string {
	if _, err := os.Stat(path); err != nil {
		return path // does not exist yet — os.Stat returning error means free
	}
	ext := filepath.Ext(path)
	stem := path[:len(path)-len(ext)]
	for i := 1; ; i++ {
		candidate := stem + "-" + strconv.Itoa(i) + ext
		if _, err := os.Stat(candidate); err != nil {
			return candidate
		}
	}
}

func saveWav(chunks [][]int16, dir string) (string, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	path := uniqueWavPath(filepath.Join(dir, time.Now().Format("20060102_150405")+".wav"))

	total := 0
	for _, c := range chunks {
		total += len(c)
	}
	merged := make([]int, total)
	off := 0
	for _, c := range chunks {
		for _, s := range c {
			merged[off] = int(s)
			off++
		}
	}

	f, err := os.Create(path)
	if err != nil {
		return "", err
	}
	defer f.Close()

	// audioFormat 1 = WAVE_FORMAT_PCM.
	enc := wav.NewEncoder(f, sampleRate, 16, 1, 1)
	defer enc.Close()

	buf := &audio.IntBuffer{
		Format: &audio.Format{NumChannels: 1, SampleRate: sampleRate},
		Data:   merged,
	}
	if err := enc.Write(buf); err != nil {
		return "", err
	}
	return path, nil
}

// ─── WebRTC VAD ──────────────────────────────────────────────────────────────

// vadState wraps the WebRTC VAD and handles the frame-length mismatch: we are
// fed 80 ms chunks and the VAD needs exactly 30 ms frames. Bytes accumulate in
// a buffer and 30 ms frames are sliced off one at a time, exactly as the
// Python _VadState did.
type vadState struct {
	vad             *vad.VAD
	mode            vad.Mode
	silenceFrames   int
	minSpeechFrames int
	buf             []byte
	silentCount     int
	speechCount     int // consecutive speech frames
	speechSeenFlag  bool
}

func newVadState(mode vad.Mode, silenceSeconds float64) *vadState {
	v := &vadState{
		mode:            mode,
		silenceFrames:   maxInt(1, int(silenceSeconds*1000/vadFrameMS)),
		minSpeechFrames: 5, // 150 ms at 30 ms/frame — rejects brief hum / periodic noise
	}
	v.vad = vad.New()
	if err := v.vad.SetMode(mode); err != nil {
		logWarnf("vad SetMode(%d): %v", mode, err)
	}
	if err := v.vad.SetSampleRate(vad.SampleRate16k); err != nil {
		logWarnf("vad SetSampleRate: %v", err)
	}
	return v
}

func (v *vadState) reset() {
	v.buf = v.buf[:0]
	v.silentCount = 0
	v.speechCount = 0
	v.speechSeenFlag = false
	v.vad.Reset()
	// Reset() restores the library defaults, which include the 8 kHz sample
	// rate — a leftover from libfvad's initCore(). Re-apply our configuration
	// or the next Process() rejects our 30 ms / 16 kHz frames.
	if err := v.vad.SetMode(v.mode); err != nil {
		logWarnf("vad re-apply mode after reset: %v", err)
	}
	if err := v.vad.SetSampleRate(vad.SampleRate16k); err != nil {
		logWarnf("vad re-apply sample rate after reset: %v", err)
	}
}

func (v *vadState) speechSeen() bool { return v.speechSeenFlag }

func (v *vadState) silenceExpired() bool {
	return v.speechSeenFlag && v.silentCount >= v.silenceFrames
}

func (v *vadState) feed(chunk []int16) {
	v.buf = append(v.buf, int16ToBytes(chunk)...)
	for len(v.buf) >= vadFrameBytes {
		frame := bytesToInt16(v.buf[:vadFrameBytes])
		v.buf = v.buf[vadFrameBytes:]
		v.step(frame)
	}
}

func (v *vadState) step(frame []int16) {
	res, err := v.vad.Process(frame)
	if err != nil {
		// Energy fallback: RMS over the frame.
		var sum float64
		for _, s := range frame {
			f := float64(s) / 32768.0
			sum += f * f
		}
		res = vad.ResultNoVoice
		if math.Sqrt(sum/float64(len(frame))) >= 0.01 {
			res = vad.ResultVoice
		}
	}
	if res == vad.ResultVoice {
		v.speechCount++
		if v.speechCount >= v.minSpeechFrames {
			v.speechSeenFlag = true
		}
		v.silentCount = 0
	} else {
		v.speechCount = 0
		v.silentCount++
	}
}

// ─── PulseAudio ducking ──────────────────────────────────────────────────────

type pulseDuck struct {
	muted []string
}

func newPulseDuck() *pulseDuck { return &pulseDuck{} }

// pactl runs a pactl command with a 2 s timeout, mirroring the Python
// subprocess.run(..., timeout=2). Unavailable pactl is a silent no-op.
func pactl(args ...string) string {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "pactl", args...).Output()
	if err != nil {
		return ""
	}
	return string(out)
}

// listSinkInputs returns the indices of all active sink-inputs.
// short format: index  sink  client  format  channels  rate  ...
func (d *pulseDuck) listSinkInputs() []string {
	var out []string
	for _, line := range strings.Split(pactl("list", "short", "sink-inputs"), "\n") {
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		out = append(out, fields[0])
	}
	return out
}

func (d *pulseDuck) mute() {
	d.muted = nil
	for _, id := range d.listSinkInputs() {
		pactl("set-sink-input-mute", id, "1")
		d.muted = append(d.muted, id)
	}
	if len(d.muted) > 0 {
		logInfof("PulseAudio: muted sink-inputs ids=%v", d.muted)
	}
}

func (d *pulseDuck) restore() {
	for _, id := range d.muted {
		pactl("set-sink-input-mute", id, "0")
	}
	if len(d.muted) > 0 {
		logInfof("PulseAudio: restored sink-inputs ids=%v", d.muted)
	}
	d.muted = nil
}

// ─── Sound notifications ──────────────────────────────────────────────────────

// playSound fires a WAV through paplay (PulseAudio/PipeWire) without blocking.
func playSound(path string) {
	if path == "" {
		return
	}
	if _, err := os.Stat(path); err != nil {
		logDebugf("sound file not found path=%s", path)
		return
	}
	cmd := exec.Command("paplay", path)
	if err := cmd.Start(); err != nil {
		logDebugf("failed to play sound path=%s err=%v", path, err)
		return
	}
	go func() { _ = cmd.Wait() }()
}

// ─── ONNX Runtime library resolution ─────────────────────────────────────────

// onnxLibraryPath finds the libonnxruntime.so to dlopen. The versioned build
// shipped next to the binary in lib/ is preferred; the env override wins.
func onnxLibraryPath() string {
	return firstExisting(
		os.Getenv("WW_ORT_LIB"),
		filepath.Join(sideDir, "lib", "libonnxruntime.so"),
		filepath.Join(sideDir, "lib", "libonnxruntime.so.1.30.0"),
		"lib/libonnxruntime.so",
		"/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.30.0",
		"/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
	)
}
