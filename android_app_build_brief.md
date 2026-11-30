# Build Brief: Lightweight Offline Car-Damage Detector for LineageOS (Research App)

You are an AI coding assistant. Build the Android app described below. This brief is the specification: follow it, and where it is silent, choose the simplest option and write the assumption in the README.

---

## 0. How to work

1. Read the whole brief before writing code.
2. Work in the phases of Section 13. Finish and self-check each phase before starting the next.
3. **Do not guess library APIs, artifact names, or versions.** Check the current official documentation (LiteRT, CameraX, AndroidX, Android Gradle Plugin) when you have a way to. If you cannot verify something, say so in the README and in your reply instead of presenting it as certain.
4. You cannot run the app on a phone. Never state or imply measured performance or accuracy. The app measures these on a real device; your job is to make the measurements correct and exportable.
5. Do not ask questions unless truly blocked. Assume `arm64-v8a`, `minSdk 26`, and record all assumptions.
6. Keep everything small: few dependencies, few files, no framework you do not need.

---

## 1. Goal and non-goals

**Goal.** A small, fully offline Android app that runs a YOLOv8n car-damage detector on photos, shows detected damage as boxes, and, above all, **records reliable on-device measurements and raw predictions** that a researcher will use in a paper (latency, memory, battery and thermal behavior, conversion parity, and detections for offline accuracy evaluation).

**Intended use.** A research prototype that indicates *where damage may be*, for human review. Non-commercial.

**Non-goals (do not build):**
- Cloud, accounts, analytics, crash reporters, ads, update checks, or any network code.
- Segmentation, masks, damage severity, area percentages, repair-cost estimates, or any claim or insurance decision.
- A history database (Room), PDF reports, dependency injection frameworks, image-loading libraries, navigation libraries.
- Anything that needs Google Play Services (see Section 3).

---

## 2. Model contract (fixed facts)

| Item | Value |
|---|---|
| File | `yolov8n_cardd.tflite`, placed in `app/src/main/assets/` (12,768,791 bytes, FP32) |
| Architecture | Ultralytics YOLOv8n, **detection only** (no masks) |
| Input | shape `[1, 3, 640, 640]`, float32, **channels-first (NCHW)**, RGB, values scaled 0-1 |
| Output | one tensor, shape `[1, 10, 8400]` |
| Output rows | rows 0-3 = `cx, cy, w, h`; rows 4-9 = class scores. **No objectness score.** |
| Classes (id: name) | 0 dent, 1 scratch, 2 crack, 3 glass shatter, 4 lamp broken, 5 tire flat |
| Letterbox | resize keeping aspect ratio, pad with gray value 114/255 to 640x640, centered |
| Default confidence | 0.25 |
| Default NMS IoU | 0.45, class-aware |
| Max detections | 300 |

**Do not hard-code these.** Put them in `assets/model_config.json` (class names, input size, thresholds, expected shapes) and read them at startup.

**Verify at load time, and fail loudly with a clear on-screen message if wrong:**
- Input tensor shape equals `[1,3,640,640]`. If it is `[1,640,640,3]` instead, support NHWC by switching the pixel packing order, and log which layout was used.
- Output tensor shape equals `[1,10,8400]`.
- Print the actual shapes and dtypes to the log and into `device.json`.

**Unknown to confirm at runtime.** Box values may be normalized (0-1) or in pixels (0-640). Auto-detect: if the maximum of all `cx`, `cy`, `w`, `h` values across the 8400 candidates is `<= 1.5`, treat them as normalized and multiply by 640. Log which case occurred.

---

## 3. Environment constraints: LineageOS without Google services

- The target ROM is LineageOS, usually **without Google Play Services**. Never use the Play-services TFLite runtime, ML Kit, Firebase, Google Play libraries, or any `com.google.android.gms` dependency.
- Use the **bundled** LiteRT (formerly TensorFlow Lite) runtime as a normal Gradle dependency. Verify the current artifact name and a pinned version in the official docs. The artifact must be self-contained and must not depend on Play services.
- **Do not declare the `INTERNET` permission.** This is part of the offline evidence.
- The app must work in airplane mode with no accounts.
- Default to **CPU inference with XNNPACK**. GPU delegates and NNAPI are unreliable across custom ROMs and vendor drivers; leave them out of the default build. (Optional stretch only: a separate build flavor with a GPU delegate and automatic CPU fallback.)
- Gracefully guard APIs that do not exist on older versions (for example `SOC_MODEL` needs API 31, thermal status needs API 29). Record `null` rather than crashing.
- Distribute as a sideloaded APK (`adb install`).

---

## 4. Tech stack and dependency rules

- Kotlin, single module, single Activity.
- UI: Jetpack Compose with Material 3, **or** plain Views, whichever you can make smaller and simpler. No navigation library: switch screens with a simple state variable.
- Camera: CameraX only if capture is implemented (Phase 4). Gallery picking uses the system picker with a fallback to `ACTION_OPEN_DOCUMENT`.
- EXIF: `androidx.exifinterface`.
- Concurrency: Kotlin coroutines, one dedicated single-thread dispatcher for inference.
- Allowed dependencies: LiteRT runtime, AndroidX core/activity, Compose (if used), CameraX (if used), ExifInterface, coroutines, and test libraries. Anything else needs a one-line justification in the README.
- Build settings: R8 minification and resource shrinking on in release; `abiFilters` limited to `arm64-v8a` (state in the README how to add `armeabi-v7a` for 32-bit devices); **do not compress `.tflite`** (`noCompress`), and load it by memory-mapping the asset.

---

## 5. Suggested file layout

```
app/src/main/
  assets/  yolov8n_cardd.tflite, model_config.json
  java/.../
    MainActivity.kt          // screen switching only
    detector/DamageDetector.kt    // load model, run inference
    detector/Preprocess.kt        // EXIF, decode, letterbox, NCHW packing
    detector/Postprocess.kt       // decode, filter, NMS, un-letterbox
    detector/ModelConfig.kt
    research/BenchmarkRunner.kt   // warmup, repeats, thread sweep, sustained run
    research/DeviceInfo.kt
    research/Sensors.kt           // battery, thermal, memory samplers
    research/Exporter.kt          // CSV/JSON writers
    research/ParityTest.kt
    ui/ (screens)
tools/   // desktop Python scripts (Section 10)
README.md
```

---

## 6. Inference pipeline (exact steps)

1. **Decode image.** Read EXIF orientation with `ExifInterface` and rotate/flip the bitmap so it is upright. Decode with `inSampleSize` so the longest side is not much larger than 1280 px (avoid loading 12 MP photos into memory). Record the *original* width and height (after orientation) for coordinate mapping.
2. **Letterbox.** `scale = min(640/w, 640/h)`, resize, pad to 640x640 with gray 114, record `scale`, `padX`, `padY`.
3. **Pack to NCHW float32.** Fill a preallocated direct `ByteBuffer` (native byte order) in the order all-R, then all-G, then all-B, each value `/255f`. Reuse buffers; allocate nothing per image on the hot path.
4. **Run the interpreter** (one reused instance, `setNumThreads(n)`, XNNPACK on).
5. **Decode output** without allocating a transposed copy: for candidate `i` in `0 until 8400`, the value of row `r` is `out[r * 8400 + i]`. Take the best class score and its class id; drop candidates below the **confidence floor**. Convert `cx,cy,w,h` to `x1,y1,x2,y2`.
6. **Pre-filter and NMS.** Keep the top-K candidates by score (`pre_nms_top_k` from `model_config.json`, e.g. 3000), then run **class-aware NMS** at the configured IoU. Keep at most 300 detections.
7. **Un-letterbox.** `x = (x_model - padX) / scale`, same for y; clamp to image bounds.
8. Return `Detection(classId, className, confidence, x1, y1, x2, y2)` in **original image pixel coordinates**.

Two thresholds exist:
- **Display threshold** (default 0.25, adjustable by slider): what the user sees.
- **Logging floor** (default 0.01): the lowest confidence kept after NMS and written to the exports, so the researcher can recompute precision, recall, and mAP at any threshold offline. The slider only re-filters stored detections and never re-runs the model.

Timing: measure each stage separately with `System.nanoTime()`: `decode_ms`, `preprocess_ms`, `inference_ms`, `postprocess_ms`, `total_ms`. Time only the stage itself, not logging or UI work.

---

## 7. Screens (keep minimal)

1. **Home.** Buttons: Pick image, Capture (Phase 4), Batch Benchmark, Parity Test, Device and Offline Check, Settings. A permanent one-line notice: "Research prototype. Shows possible damage for human review. Not an assessment."
2. **Result.** The photo with boxes. Each class has a distinct color **and** a text label (never color alone). A list of detections (class, confidence %). A confidence slider. A toggle between original and annotated. Show the stage timings for the last run.
3. **Benchmark.** Choose an image folder, set warmup/repeats/threads, Start, a progress indicator, a result summary, and an Export button.
4. **Parity Test.** Run the reference tensor comparison (Section 8.4) and show pass or fail with numbers.
5. **Device and Offline Check.** Show everything in `device.json` (Section 9) including "Google Play Services installed: yes/no" and "INTERNET permission declared: yes/no".
6. **Settings.** Display threshold, NMS IoU, logging floor, threads, and "save annotated copies" (off by default).

No other screens.

---

## 8. Research instrumentation (the most important part)

All of this exists to produce data for a paper. Correctness and clear labeling matter more than polish.

### 8.1 Run metadata (attach to every export)
Generate a `run_id` (timestamp plus short random suffix). Record: app version, model file name and **SHA-256 of the model**, all settings (thresholds, threads, floor), image-set name, and ISO timestamps.

### 8.2 Latency benchmark (`BenchmarkRunner`)
- Inputs: a folder of images (picked with the system folder picker; also support a default folder in the app's external files directory so `adb push` works).
- Procedure per configuration: load model (record **model load time**), run the **first inference separately and record it as cold start**, then `warmup` iterations (default 10, not counted), then `repeats` iterations (default 100, cycling through the images).
- Record **every** measured iteration to `timings.csv` (no averaging at write time).
- Compute and display: mean, standard deviation, min, median, 95th percentile, max for each stage.
- **Thread sweep:** run the whole procedure for threads in `{1, 2, 4, number of CPU cores}` (deduplicated), one after another, recording `threads` on every row. Pause briefly (for example 30 s, configurable) between configurations and record the battery temperature at the start of each, so thermal carry-over is visible.
- Keep the screen on during runs. Run on the dedicated inference thread only.

### 8.3 Sustained-load and thermal test
- Run inferences continuously for a fixed count (default 300) or duration (default 5 min), whichever is configured.
- Every 10 iterations append a row to `sustained.csv`: elapsed seconds, median latency of the last 10 iterations, battery temperature (°C), battery level (%), charging state, thermal status (if API 29+), and process memory.
- Purpose: show whether latency rises as the phone heats up and throttles.

### 8.4 Conversion parity (`ParityTest`)
Two checks:
1. **Tensor parity.** If `parity/input.bin` and `parity/output_ref.bin` exist (raw little-endian float32; input `1x3x640x640`, output `1x10x8400`; supplied by the researcher), feed the input to the interpreter and compare with the reference output. Report max absolute difference, mean absolute difference, and the number of values differing by more than 1e-3 (pass tolerance: 0.01). This isolates the runtime from preprocessing.
2. **Detection parity.** The exporter writes the app's detections for each image in the same CSV schema as the reference predictions from the original PyTorch `best.pt` (Section 10). The desktop script compares the two. This also tests the app's preprocessing and postprocessing.

### 8.5 Memory, battery, thermal samplers (`Sensors`)
- Memory: `Debug.getNativeHeapAllocatedSize()` and total PSS from `Debug.MemoryInfo` at: before model load, after load, after first inference, and during the sustained run (record the peak).
- Battery: sticky `ACTION_BATTERY_CHANGED` (level, temperature, charging state; no permission needed). If available, also `BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER` (µAh); record `null` when the device does not support it.
- Thermal: `PowerManager.currentThermalStatus` on API 29+, otherwise `null`.
- Remind the user on screen: for battery-drain measurements, unplug the charger and note the screen brightness.

### 8.6 Prediction export for offline accuracy evaluation
For every image processed (single or batch), write all post-NMS detections with confidence at or above the logging floor to `detections.csv`. `image_id` is the file name without extension, so the researcher can join with YOLO label files. This enables, offline, per-class precision, recall, AP, image-level results (damaged cars with at least one correct detection, and false alarms on undamaged cars), without the app doing any evaluation.

### 8.7 Offline and no-Google evidence
In `device.json` record: whether package `com.google.android.gms` is installed, whether the app's own manifest requests `INTERNET` (read via `PackageManager`), and the installed LineageOS build string (`Build.DISPLAY`). Never attempt a network call to check connectivity.

---

## 9. Export format and schemas

Write to the app's external files directory under `runs/<run_id>/` (retrievable with `adb pull /sdcard/Android/data/<package>/files/runs/`). Also add an **Export** button that copies the run folder to a user-chosen location via the system document picker. UTF-8, comma-separated, header row, `.` as decimal separator, no thousands separators, timestamps in ISO 8601.

**`device.json`**: manufacturer, model, device, board, hardware, SoC model (API 31+, else null), ABIs, CPU core count, total RAM (MB), Android release and SDK, LineageOS build string, screen size and density, `gms_installed`, `internet_permission_declared`, model SHA-256, model file size, input and output tensor shapes and dtypes, layout used (NCHW/NHWC), box normalization detected (true/false).

**`run_summary.json`**: run_id, settings, image-set name, number of images, per-thread-count stats (mean, std, min, median, p95, max for each stage), cold-start time, model load time, memory checkpoints, battery start/end, thermal start/end.

**`timings.csv`**: `run_id,image_id,iter,phase,threads,delegate,decode_ms,preprocess_ms,inference_ms,postprocess_ms,total_ms` (`phase` is `cold`, `warmup`, or `measure`; `delegate` is `cpu_xnnpack`).

**`detections.csv`**: `run_id,image_id,img_w,img_h,det_idx,class_id,class_name,confidence,x1,y1,x2,y2,nms_iou,logging_floor` (box coordinates in original-image pixels).

**`sustained.csv`**: `run_id,elapsed_s,iter,median_latency_ms_last10,battery_temp_c,battery_level_pct,charging,thermal_status,pss_mb`.

**`parity.json`**: tensor-parity numbers, pass/fail against a stated tolerance, and the layout/normalization findings.

---

## 10. Desktop tools (`tools/`, Python, minimal dependencies)

Write two short scripts, standard library plus `numpy` and `pandas` only.

1. **`summarize_timings.py`**: read `timings.csv` and print per-thread, per-stage mean, std, median, p95, and max; flag `cold` rows separately; optionally save a latency-versus-time plot from `sustained.csv`.
2. **`evaluate_predictions.py`**: read `detections.csv` and a folder of YOLO-format label `.txt` files (`class cx cy w h`, normalized). Compute, per class and overall, precision, recall, F1, AP50 (all-point interpolation at IoU 0.50) at a chosen confidence threshold and at a sweep of thresholds, and image-level metrics: the share of images with at least one ground-truth object that have at least one correct detection, and the false-alarm rate on images with empty label files. State clearly in the output how matching is done (greedy by descending confidence, one-to-one, class must match).
3. **Optional comparison mode**: given the reference predictions from the original `best.pt` in the same CSV schema, report for each image whether detections agree (same class, IoU at least 0.5) and the overall agreement rate.

Also document, in the README, a short Colab snippet that (a) exports the reference `input.bin`/`output_ref.bin` for one image from the same `.tflite` file, and (b) writes the PyTorch `best.pt` reference predictions at confidence 0.01 in the `detections.csv` schema.

---

## 11. Lightweight budgets and best practices

- **Size:** target a release APK of about 25 MB or less for a single ABI. Report the actual size in the README.
- **Startup:** model loads lazily on a background thread; the UI never blocks.
- **Hot path:** no allocations per frame (reuse buffers); no logging inside the timed section.
- **Threads:** inference only on the dedicated dispatcher; UI on the main thread.
- **Lifecycle:** close the interpreter when the app goes away; handle process death without crashing.
- **Errors:** every file, picker, decode, or model failure shows a short readable message. Never crash on a bad image.
- **Privacy:** images are not copied by default. If "save annotated copies" is on, re-encode without EXIF metadata so GPS and device data are not carried along. Do not log image contents.
- **Accessibility and outdoor use:** large touch targets, high-contrast colors, dark mode, text labels besides colors.
- **Correctness of wording:** always label results as "possible damage". Never write "undamaged", "safe", "approved", or any cost or severity statement.

---

## 12. Testing and acceptance checklist

Unit tests (JVM, no device):
- Letterbox math and the inverse mapping (round-trip within 1 px).
- NCHW packing order (a small synthetic image with known RGB values).
- Output decoding and class-aware NMS on a synthetic output tensor with known answers (include overlapping same-class boxes and overlapping different-class boxes).
- EXIF orientation handling for all 8 orientation values.
- CSV writer: correct header, escaping, and decimal format.

Checks you can do without a device (and must report as done or not done):
- `aapt dump permissions` (or the merged manifest) shows no `INTERNET`.
- Dependency report shows no `gms`, `firebase`, or `mlkit` artifacts.
- Release build succeeds with minification; APK size reported.
- The `.tflite` file is stored uncompressed.

Checks for the researcher on the device (write these as a README checklist):
- Airplane mode on; run a single image, a batch, and the parity test.
- Confirm Device and Offline Check shows no GMS and no INTERNET permission.
- Run the thread sweep and the sustained test; pull `runs/` with `adb pull`.

---

## 13. Phases and deliverables

**Phase 1: skeleton and single-image inference.** Project setup, model and config loading with shape verification, Pick image, letterbox, NCHW packing, decoding, NMS, Result screen with boxes. Unit tests for the math.

**Phase 2: instrumentation.** Stage timers, `DeviceInfo`, samplers, exporters, `device.json`, `detections.csv`, `timings.csv`.

**Phase 3: Batch Benchmark, thread sweep, sustained test, Parity Test, Device and Offline Check screen.** Complete the schemas in Section 9.

**Phase 4: Capture.** CameraX capture feeding the same pipeline (EXIF and rotation handled), with the folder picker and gallery picker fallbacks.

**Phase 5: tools and README.** The two Python scripts, the Colab snippet, and a README containing: what the app is, the model contract, build instructions, `adb install` and `adb pull` commands, how to run each experiment, the data dictionary, the assumptions you made, and a clear list of **what was not tested because you could not run it on a device**.

Final reply: a short summary, the file tree, the APK size, which checks from Section 12 you completed, and the open risks.

---

## 14. Honesty rules for your reply and README

- Say which parts you verified (built, unit-tested) and which you could not (anything that needs a real phone).
- Do not invent benchmark numbers, expected latencies, or accuracy figures.
- If you chose an API from memory, mark it "to verify".
- If any requirement here is impossible or conflicts with another, state the conflict and the choice you made.

---

## 15. Licensing and ethics notes (put these in the README)

- The model was trained with Ultralytics YOLOv8 (AGPL-3.0) on CarDD (non-commercial research and education). The app is a non-commercial research prototype; any distribution must respect those licenses.
- Photos of real vehicles can contain faces, license plates, and location metadata. The researcher must obtain consent, and the app must not retain or transmit images by default.
- The tool supports a human reviewer. It is not for repair-cost, safety, or claim decisions.
