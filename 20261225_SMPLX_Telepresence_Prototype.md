# 20261225_SMPLX_Telepresence_Prototype

One person, two Python processes, one LAN session. Multi-HMR runs on the sender;
LHM++ reconstructs the identity once and animates incoming motion on the receiver.
Each process selects its own CUDA device; using different GPUs is optional.

## Checklist

- [x] Establish the existing single-process notebook baseline.
- [x] Define the versioned SMPL-X/FLAME100 session and motion layout.
- [x] Implement shared TCP control and UDP motion communication.
- [x] Implement webcam/video sender with fixed identity initialization.
- [x] Implement cached-avatar receiver with desktop/headless rendering.
- [x] Add compatibility checks and a READY handshake.
- [x] Bound capture and receive buffers; reject stale/invalid motion.
- [x] Add rates, timing, bandwidth, sequence gaps, and GPU memory measurements.
- [x] Validate actual GPU inference and localhost transport against the notebook baseline.
- [x] Validate paced video/latest-frame capture and malformed/duplicate packet rejection.
- [x] Add a headless HTML viewer with the avatar above updating statistics.
- [x] Add an optional sender input/debug webpage and aligned SMPL-X/FLAME mesh overlay.
- [x] Add video looping with continuous pacing, timestamps, and frame/packet counters.
- [ ] Validate live preview with a physical webcam and desktop display.
- [ ] Validate streaming across two physical machines.

## Files and execution

- `engine/telepresence.py`: wire layout, JSON framing, and latest-value buffers.
- `scripts/telepresence_sender.py`: capture, Multi-HMR, identity shape, and transmission.
- `scripts/telepresence_receiver.py`: identity reconstruction, motion preparation, neural rendering, and preview.
- `engine/telepresence_viewer.py` and `assets/telepresence.html`: in-memory browser feed and live statistics.

Run from the repository root in the `3davatar` environment. Start the receiver first:

```bash
python -m scripts.telepresence_receiver --device cuda:0
```

Then start the sender, using a webcam index or the existing video:

```bash
python -m scripts.telepresence_sender --input 0 --receiver 127.0.0.1 --device cuda:0
python -m scripts.telepresence_sender --input motion_video/BasketBall_I/BasketBall_I.mp4 --max-frames 120
python -m scripts.telepresence_sender --input motion_video/BasketBall_I/BasketBall_I.mp4 --loop
```

For two machines, use the receiver's LAN IPv4 address instead of `127.0.0.1`.
TCP 5555 and UDP 5556 must be reachable. `--port` changes the TCP port; UDP uses port + 1.
Both machines need matching human-model assets and the same identity reference images.
Only the receiver needs the LHM++ checkpoint. Only the sender loads Multi-HMR.
The sender estimates fixed identity betas from the first local reference image and sends them once.
Reference images remain provisioned locally; live motion does not transmit RGB images or masks.

Open **http://RECEIVER_IP:8080/** to see the avatar on top and live statistics underneath.
The browser page is available before the sender connects and displays loading/tracking/finished status.
It receives rendered JPEG frames from the receiver; the sender still transmits only motion parameters.
Frames stay in memory; the viewer does not save videos or images to disk.
The statistics panel polls `/stats` twice per second. `/stream.mjpg` streams the latest JPEG;
`/frame.jpg` returns a single current frame. Slow clients do not build a frame queue on the server.
The HTTP image feed adds receiver-to-browser bandwidth, separate from sender-to-receiver motion bandwidth.
Capture-to-RGB timing excludes JPEG encoding, HTTP transfer, and browser/display latency.
`--web-port PORT` changes the HTTP port; `--web-port 0` disables the browser viewer.
Allow TCP 8080 to the receiver, or forward it over SSH (`ssh -L 8080:localhost:8080 SERVER`).

Receiver `--headless` disables the desktop window; it is selected automatically without a desktop display.
Press `q` in a desktop preview or Ctrl-C to stop rendering. With the browser viewer enabled, the
last frame and final statistics remain available after the sender finishes; Ctrl-C closes the server.
The receiver handles one sender session per launch. With `--web-port 0`, it exits at stream completion.
`--record-dir DIR` optionally records PNGs/JSONL for comparison; recording is disabled by default.
Sender `--replay-all` processes every video frame without pacing or capture replacement, for validation.
Live mode paces files by their FPS and reads webcams continuously into one latest-frame slot.
The receiver always consumes the newest available motion, including in replay mode.

`--loop` rewinds a video at EOF and continues estimating/transmitting until Ctrl-C or receiver STOP.
It works with both normal paced capture and `--replay-all`; webcam inputs reject this flag.
Packet sequences, capture timestamps, and capture-frame IDs continue across repetitions; the
models, avatar, and session are initialized only once. Motion is re-estimated on every pass.
`--max-frames`, if supplied, limits the total captured/processed frames across all repetitions,
not the length of each repetition. Omit it for an indefinitely looping benchmark.
For a looped file, the original file frame index is `frame_id % source_frame_count`;
the HELLO metadata declares `loop` and `source_frame_count`.

### Sender debug page

Add `--debug_window` to serve the processed input video/webcam and sender statistics at
**http://SENDER_IP:8081/**. It uses the same HTML design as the receiver, with the input
above estimation/send rate, overlay time, bandwidth, RTT, receiver FPS, GPU memory, frame
counters, and source/loop information. `--debug_port PORT` changes this separate HTTP port.

```bash
python -m scripts.telepresence_sender --input motion_video/BasketBall_I/BasketBall_I.mp4 \
  --loop --debug_window --debug_overlay_smplx
```

`--debug_overlay_smplx` also enables the debug page and blends a shaded SMPL-X mesh over
the exact input frame used for that prediction. It uses the estimated per-frame shape/pose
and transmitted 100-value FLAME expression basis, including jaw and eye pose. Camera padding
is removed before projection into original-image pixels. This verifies input alignment;
the receiver's avatar uses its separately fixed reference identity.

The overlay uses CUDA mesh rendering and a lazily initialized SMPL-X/FLAME layer. Multi-HMR
is still run once per processed frame. Debug costs are reported separately from pose-estimation
time and can reduce the total update rate; disable the debug flags for performance comparisons.
Without these flags, no sender HTTP server or overlay model is initialized. Debug frames stay
in memory. A frame without a detected person is shown without an old overlay. The final
debug image/statistics remain available after file EOF until Ctrl-C; Ctrl-C during streaming
stops the sender and its debug server.

Sender debug validation uses the selected video and real GPU endpoints. Before running,
the accepted parameter difference is <= 1e-4 against a fresh flattened-notebook estimate,
and the projected overlay mesh bounding-box IoU must be >= 0.95 against Multi-HMR's input-space
bounding box. The preview must retain the source dimensions and alter foreground pixels.
The tiled GPU overlay is also compared with the original unbinned render at the same frame,
with MAE <= 1.0 (8-bit RGB units) and PSNR >= 40 dB. Each tile can hold the full mesh's
face count to prevent coarse-rasterization overflow.

## Protocol v1

Control uses length-prefixed UTF-8 JSON over TCP: a four-byte big-endian length followed by JSON.
Messages are HELLO, READY, ERROR, PING, PONG, END, and STOP. The JSON limit is 256 KiB.
HELLO declares the session ID, avatar ID, profile, asset SHA-256 hashes, identity betas,
source/padded image dimensions, padding, rotation/translation conventions, and expression basis.
The receiver checks the profile, avatar, conventions, and human assets before sending READY.
Restart the session when the identity, image resolution, or parameter profile changes.

The profile is `lhmpp_multihmr_896_L_flame100_v1`: it preserves `estimate_motion()`'s
axis-angle radians, pelvis translation in meters, and padded-image camera convention.
`expr` is already the 100-value FLAME basis used by LHM++, not raw Multi-HMR expression coefficients.
The receiver keeps its reference identity betas and canonical transform fixed during animation.

The UDP header is 32 bytes, with network byte order (`!4sBBHQIQI`):

| Field | Bytes |
| --- | ---: |
| Magic `GH01` | 4 |
| Version, message type | 1 + 1 |
| Reserved flags (zero) | 2 |
| Session ID | 8 |
| Transmitted sequence number | 4 |
| Sender monotonic capture timestamp, microseconds | 8 |
| Capture frame index, continuous across loops | 4 |

A POSE payload contains 276 little-endian float32 values in this order:

| Field | Shape | Float count |
| --- | --- | ---: |
| root_pose | 3 | 3 |
| body_pose | 21 x 3 | 63 |
| lhand_pose, rhand_pose | 15 x 3 each | 90 |
| jaw_pose, leye_pose, reye_pose | 3 each | 9 |
| trans | 3 | 3 |
| expr | 100 | 100 |
| focal, princpt | 2 each | 4 |
| bbox, original image pixels | xmin, ymin, xmax, ymax | 4 |

Total: 1,136 UDP payload bytes, approximately 91 kbps at 10 updates/s and 273 kbps at 30,
excluding IP/UDP/control overhead. A NO_PERSON message contains only the header.
Every pose is complete; no delta dependency or pose retransmission is used.
The sender caps transmission at 30 updates/s; the selected Multi-HMR currently determines the lower actual rate.
The session ID rejects old-session packets. Sequence numbers count transmitted updates;
source frame indices also expose capture replacement. Restart before a 32-bit counter wraps.

Capture and network workers each keep one pending value. The receiver keeps the last displayed
image during tracking loss/timeouts. A 500 ms motion timeout updates status; a 10 s heartbeat
timeout ends the session. Graceful END drains late UDP packets for 250 ms.
No interpolation, extrapolation, pose quantization, automatic reconnection, audio, or avatar updates
are included. This is a controlled-LAN transport, without authentication, encryption, NAT traversal,
or an Internet congestion controller. Internet motion transport needs a suitable layer such as WebRTC.

## Measurements and validation

Sequence gaps estimate missing/reordered packets; obsolete packets and replaced render poses are
reported separately. The final missing-packet estimate includes trailing losses using END's sent count;
reordered updates discarded as obsolete also count as missing in that estimate.
Render FPS includes the actual receiving/render loop, not just GPU kernels.
The sender reports application-payload kbps, estimation time, capture replacements, and RTT.
PING/PONG uses four monotonic timestamps to estimate clock offset from the lowest-RTT sample.
Capture-to-present timing is an estimate affected by path asymmetry and excludes physical display scanout.
Headless timing ends at CPU RGB readiness. Optional PNG writing is excluded from render-stage time.

Before running regression validation, the acceptance thresholds are: rendered MAE <= 1.0 in
8-bit RGB units and PSNR >= 40 dB; matching motion arrays must differ by at most 1e-4.
Flatten the notebook into a temporary script; use its selected model, identity, video frames,
camera preparation, cached shape, and FP16 decoder settings. Compare matching source frame IDs
actually rendered by the receiver. Remove temporary validation scripts and outputs afterward.
Do not modify the notebook. Do not substitute CPU stand-ins for actual GPU validation.

### Completed local validation, 2026-12-25

Both endpoints ran as independent processes on **the same RTX A5000, cuda:0**, using the
`3davatar` environment, LHMPP-700M checkpoint above, identity `00000_yuliang`, and
`motion_video/BasketBall_I/BasketBall_I.mp4`. This verifies that separate GPUs are optional.
The receiver ran headlessly because this environment has no DISPLAY or `/dev/video*` devices.

1. **Replay all source frames 0–60:** 61 packets sent and received, zero sequence gaps,
   zero malformed packets, 31 frames rendered and 30 pending poses replaced. The final
   rendered frame was 60. Both endpoints exited successfully after END.
2. **Notebook regression:** flattened `test.ipynb` into a temporary Python script, retained
   its model/identity initialization and animation loop, and re-estimated/rendered the matching
   source frames. Initialized evaluation mode consistently in both paths. Historical
   `test_0.png`/`test_60.png` were absent, so these are comparisons with a freshly executed
   notebook baseline, not those older reference files.

   | Source frame | Max parameter difference | RGB MAE (0–255) | PSNR | Result |
   | ---: | ---: | ---: | ---: | --- |
   | 0 | 0 | 0.257677 | 42.2383 dB | Pass |
   | 60 | 0 | 0.342752 | 40.4968 dB | Pass |

   Images are 1024 x 576. Both baseline/candidate pairs were visually inspected. Rendered
   images are within the predeclared tolerance, not bit-identical. Motion packet float32
   encoding/decoding preserves the transmitted arrays exactly.
3. **Normal paced capture, first 120 source frames:** 28 motion packets sent and received,
   92 captured frames replaced, 14 frames rendered, and 14 pending poses replaced.
   The final rendered source frame was 119. The sender finished in 4.64 s including shutdown.
4. **Recovery checks:** injected one truncated and one wrong-session UDP packet plus a duplicate
   into the live GPU session. Receiver reported two invalid packets, one obsolete packet,
   zero missing valid updates, and completed rendering. NO_PERSON decoding and latest-value
   final-buffer preservation passed separately. TCP framing passed with consecutive messages
   split into three-byte writes.

Short-run measurements with both models competing on one GPU, optional PNG/JSONL recording enabled:

- Paced run: approximately 6 motion updates/s and 3.26 rendered frames/s; application-payload
  bandwidth averaged 54.9 kbps. These include startup effects within the streaming loop and
  are not a separate-computer or sustained-performance benchmark.
- Receiver median prepare/render/copy time: 248.5 ms. A final render after sender inference
  stopped took 73.6 ms, illustrating contention during simultaneous use of one GPU.
- Receiver sampled allocated/reserved GPU memory: 5.45/8.10 GB. Sender samples: 1.42/2.80 GB.
  These are per-process PyTorch allocations, not whole-device memory totals.
- Localhost control RTT: about 0.27 ms in the final sample. Estimated capture-to-present
  median: 448 ms in the paced run. This includes estimation, waiting, rendering, and shared-GPU
  contention; it is not network transit latency or physical display latency.

The temporary flattened notebook, launchers, PNGs, JSONL records, and logs were removed after
reporting these results. `test.ipynb` remained unchanged (SHA-256
`b98ae140a74e6516f55fd966649f2ac4bd7028fb72f83b8251084bff40d26e53`).

Physical webcam/window and two-machine LAN checks remain **unvalidated** because no webcam,
desktop display, or second-machine access is available in this session. The code paths and
launch commands are supplied; those checklist items must remain open until actually exercised.

### Headless web viewer validation

The viewer is validated using actual received GPU renders and HTTP requests to the page,
statistics, MJPEG stream, and single-frame route. Raw render regression keeps the thresholds
above. The quality-90 browser JPEG is checked separately against the matching lossless render
with predeclared MAE <= 2.0 (8-bit RGB units) and PSNR >= 32 dB, allowing JPEG compression.

The same-video, same-A5000 run passed: 61/61 motion packets received, 30 avatar frames
rendered, 31 pending poses replaced, and source frame 60 retained at the end. HTTP polling
observed waiting, loading, streaming, and finished states with 30 distinct render counters.
Two different MJPEG frames decoded to 1024 x 576 RGB images. The final JPEG and statistics
remained accessible after sender completion. JPEG encoding took approximately 1.4 ms in the final sample.

| Comparison | MAE (0–255) | PSNR | Result |
| --- | ---: | ---: | --- |
| Raw source frame 0 vs flattened notebook | 0.262320 | 41.1267 dB | Pass |
| Raw source frame 60 vs flattened notebook | 0.331654 | 40.2333 dB | Pass |
| HTTP JPEG vs matching raw frame 60 | 0.144947 | 51.3347 dB | Pass |

Motion parameters matched the baseline exactly. Both raw comparison pairs and the served
JPEG were visually inspected. Temporary validation files were removed and the notebook stayed
unchanged. HTTP behavior and real GPU output were exercised; no browser automation engine
was available to verify JavaScript/layout in a browser. The page uses plain HTML/CSS/JavaScript
with no external dependencies.

### Looped video validation

The default paced sender ran with `--loop --max-frames 696` on the existing 636-frame,
30 FPS basketball video. Both endpoints shared one A5000. All 161 transmitted updates
arrived without gaps, 80 frames were rendered, and the final capture ID was 695 (file frame 59).
Second-pass rendered capture IDs included 639, 648, 657, 666, 671, 680, 689, and 695.
Capture timestamps, frame IDs, and packet sequences remained increasing across EOF.
Logs showed one Multi-HMR initialization and one LHM++ checkpoint load for the whole run.
The finite total-frame limit stopped the sender and receiver successfully.

An actual-video capture check verified the last two frames followed by file frames 0, 1,
and 2 when looping, and normal EOF termination without the flag. Webcam `--loop` rejection passed.
The GPU end-to-end check used paced capture; `--replay-all --loop` was not separately GPU-benchmarked.

The first-pass render of file frame 59 (capture 59) and its second-pass render (capture 695)
were **pixel-identical**, and all estimated parameters matched exactly across those passes.
The loop itself therefore preserved that tested output.

The separate fresh flattened-notebook image comparison is **failed**, under the unchanged
40 dB acceptance threshold: capture 0 passed at 42.0634 dB / MAE 0.263217; capture 695
(file frame 59) scored 39.8247 dB / MAE 0.361581. Parameters matched the notebook exactly.
The same image discrepancy is present on first-pass capture 59 before any loop occurs;
its cause in baseline reconstruction/render reproducibility is unresolved and is not attributed
to the EOF rewind. No tolerance was relaxed. The images were visually inspected, the notebook
was unchanged, and temporary verification artifacts were removed.

### Sender debug viewer validation

The sender and receiver ran together on one RTX A5000 using basketball frames 0–60,
`--replay-all`, and both sender debug flags. Separate HTTP ports 18081 and 18080 were used.
All 61 motion packets arrived, with zero invalid packets or sequence gaps, and all 61 avatar
frames rendered. HTTP checks covered both role-specific pages, changing sender statistics,
two different 1280 x 720 MJPEG images, and the final image retained after EOF.

A fresh temporary flattening of the notebook supplied the Multi-HMR parameter baseline.
The debug mesh projection was compared with the estimated bounding box in original input
coordinates, under the thresholds declared in the sender debug section.

| Source frame | Max parameter difference | Projected box IoU | Max box edge difference | Result |
| ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 0.99320 | 0.830 pixels | Pass |
| 60 | 0 | 0.99671 | 0.940 pixels | Pass |

Overlay images retained the input dimensions and changed foreground pixels. The final
served overlay and corresponding source frame were visually inspected. The overlay model
was initialized lazily and reused across frames. The tiled rasterizer produced no overflow
warnings in the final run; its final frame-60 JPEG was pixel-identical to the unbinned version
(MAE 0, PSNR infinite), passing the predeclared raster comparison thresholds.

The final-frame overlay sample dropped from approximately 633 ms with unbinned rasterization
to 122 ms with tiled rasterization. Estimation and JPEG encoding took approximately 103 ms
and 1.9 ms in that final sample. These shared-GPU debug measurements include contention and
are not a sustained performance benchmark. Debug overlays add work to the sender loop.

HTTP behavior and real GPU images were exercised; browser JavaScript/layout, a physical
webcam, and a remote machine remain unvalidated. No video files were written. Temporary
flattened code, images, records, and logs were removed, and `test.ipynb` remained unchanged.
This check does not resolve the separate frame-59 neural image regression described above.
