# go-wakeword

Self-contained wake-word detector for Linux. Drop a few recordings of your
phrase into `refs/`, run the binary, and it prints `DETECTED:<path>` whenever
it hears the phrase — followed by a WAV recording of what you said next.

No training step, no cloud calls, no pretrained wake-word model. The engine
embeds live audio with a small ONNX speech-embedding model and compares a
rolling buffer against your reference recordings with a normalized
DTW-cosine distance. WebRTC VAD decides when the utterance that follows the
wake word is finished.

## Layout

| Path | Contents |
| --- | --- |
| `main.go` | engine: audio capture, DTW scoring, VAD, WAV output |
| `models/speech-embedding.onnx` | speech-embedding model, from `local-wake` (MIT) |
| `lib/libonnxruntime.so.1.30.0` | ONNX Runtime 1.30.0 shared library (Linux x64) |
| `refs/` | wake-phrase reference `.wav` recordings — replace with your own |
| `sound_on_short.wav`, `sound_off_short.wav` | optional notification cues |

## Build

```sh
go build -o wakeword .
```

Requires Go 1.26+, a Linux x64 toolchain with CGO enabled (`gcc`), and
ALSA development headers (`libasound2-dev` on Debian/Kali,
`alsa-lib-devel` on Fedora). Audio capture goes through miniaudio's ALSA
backend; PulseAudio/PipeWire provides device ducking and notification
playback through `pactl`/`paplay`, both optional.

Everything else — model and ONNX Runtime — is vendored under `models/` and
`lib/`, so the build needs no network access and no model download.

## Run

```sh
./wakeword            # reads ./refs, writes ./recordings
```

Defaults resolve against the binary's own directory, so a copy of this
repository next to the binary works out of the box.

### Flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `-refs` | `<dir>/refs` | folder of reference `.wav` recordings |
| `-threshold` | `0.1` | DTW cosine distance threshold (0–1); detection fires when the closest reference scores **below** it |
| `-vad-mode` | `3` | WebRTC VAD aggressiveness, 0–3 (3 = maximum noise rejection) |
| `-vad-silence` | `1.2` | seconds of continuous silence that ends a recording |
| `-pre-speech-timeout` | `5.0` | seconds to wait for speech after the wake word, then discard |
| `-recordings-dir` | `<dir>/recordings` | where WAV recordings are saved |
| `-model` | `<dir>/models/speech-embedding.onnx` | embedding model path |

### Environment

| Variable | Purpose |
| --- | --- |
| `WW_REFS` | overrides `-refs` |
| `WW_ORT_LIB` | path to a `libonnxruntime.so` to load instead of `lib/libonnxruntime.so.1.30.0` |

## Recording references

Aim for 3–4 samples of the exact phrase, 16 kHz mono WAV, one to two seconds
each, recorded on the same microphone you will run detection with:

```sh
arecord -r 16000 -c 1 -f S16_LE -d 1.5 refs/sample-1.wav
```

Adjust `-threshold` if detection is too eager (raise it slightly) or misses
(record more samples, or lower it). Reference files with a sample rate other
than 16 kHz are resampled automatically.

## Protocol

* stdout: `DETECTED:<path-to-wav>` per detected utterance, plus `[STATUS]`,
  `[INFO]`, `[WARN]`, `[ERROR]`, `[DEBUG]` log lines.
* stdin: `PAUSE`, `RESUME`, `SHUTDOWN` — one command per line.
* `SIGTERM` / `SIGINT` shut down through the normal exit path.

## How detection works

1. Audio is captured in 80 ms chunks (1280 samples at 16 kHz) into a rolling
   one-second buffer.
2. The buffer is embedded by `speech-embedding.onnx`, yielding a `(96, T)`
   feature matrix.
3. Each reference is scored with the same DTW/cosine machinery `local-wake`
   uses, and the minimum distance is compared against `-threshold`.
4. On a hit, media sink-inputs are muted, the wake cue plays, and recording
   begins. WebRTC VAD (30 ms frames) ends the recording after 1.2 s of
   continuous silence, or discards it if no speech arrives within 5 s.
5. The recording is saved as a 16 kHz mono WAV, media is unmuted, the stop
   cue plays, and `DETECTED:<path>` is printed.

## Credits

Engine semantics (embedding IO, cosine cost, librosa-style DTW steps, the
normalized scorer) ported from [`local-wake`](https://github.com/st-matskevich/local-wake)
by Stanislau Matskevich — MIT, © 2025. `models/speech-embedding.onnx` and
`lib/libonnxruntime.so.1.30.0` ship under their own licenses; ONNX Runtime
is MIT, © Microsoft.