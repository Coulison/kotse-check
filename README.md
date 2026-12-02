# KotseCheck Android Car-Damage Detector (Research App)

An offline Android research app that runs a YOLOv8n car-damage detection model on photos, visualizes possible damage as bounding boxes, and records exportable on-device measurements for academic evaluation. The app supports Android 8.0 (API 26) and later, including Android 10. The reported phone benchmark used a Samsung SM-A750GN.

---

## 1. Permanent Notice & Intended Use

> **Research Prototype Notice**  
> *Research prototype. Shows possible damage for human review. Not an assessment.*

- **Research prototype**: Evaluates on-device image detection on Android phones. It is not limited to a specific Android ROM.
- **Human-in-the-loop**: Identifies *where possible damage may be* for human review. It does **not** estimate repair costs, compute claim decisions, assess structural safety, or output damage severity percentages.

---

## 2. Model Contract & Configuration

All model parameters are externalized into `assets/model_config.json` and verified dynamically at startup:

| Item | Value |
|---|---|
| **Model Asset** | `yolov8n_cardd.tflite` (12,768,791 bytes, FP32, stored uncompressed in APK) |
| **Architecture** | Ultralytics YOLOv8n (detection only, no masks/segmentation) |
| **Input Shape** | `[1, 3, 640, 640]`, float32, channels-first (**NCHW**), RGB scaled to [0, 1] (NHWC `[1, 640, 640, 3]` supported with automatic fallback) |
| **Output Shape** | `[1, 10, 8400]`, float32 |
| **Output Rows** | Rows 0..3 = `cx, cy, w, h`; Rows 4..9 = Class confidence scores (no objectness score) |
| **Classes** | `0: dent`, `1: scratch`, `2: crack`, `3: glass shatter`, `4: lamp broken`, `5: tire flat` |
| **Letterbox** | Resize maintaining aspect ratio, padded with gray 114 to 640x640, centered |
| **Default Thresholds** | Display confidence: 0.25 (slider adjustable); NMS IoU: 0.45 (class-aware); Logging floor: 0.01; Pre-NMS top-K: 3000; Max detections: 300 |
| **Box Normalization** | Auto-detected at runtime: if `max(cx, cy, w, h) <= 1.5`, values are scaled by 640; logged to `device.json` |

---

## 3. Offline Operation

The app performs image inference locally using the bundled LiteRT runtime and does not need an account or network connection for detection. The manifest removes `android.permission.INTERNET` and `android.permission.ACCESS_NETWORK_STATE`; the app does not depend on Google Play Services, Firebase, or ML Kit. The *Device & Offline Check* screen reports the device's Google Play Services status and whether network permissions appear in the app manifest. These properties describe this app build and do not imply that a phone itself has no network access.

---

## 4. Building the APK

### Prerequisites
- Android SDK platform API 37 (the current `compileSdk`)
- JDK 17+ (e.g. JetBrains Runtime from Android Studio)
- Gradle wrapper is included (`./gradlew`)

The app's `minSdk` is 26 (Android 8.0). The target SDK is 36. Android 10 is API 29 and is within the supported range.

### Build Commands
```bash
# Build Release APK (with R8 minification, resource shrinking, debug-signed for sideloading)
./gradlew assembleRelease

# Run JVM Unit Tests
./gradlew test
```

### Generated Artifacts
- **Release APK**: `app/build/outputs/apk/release/app-release.apk`  
  - **APK Size**: **17.4 MB** (18,237,608 bytes) — well within the 25 MB budget.
  - **Model File**: Stored uncompressed (compression type 0) for direct, zero-copy memory mapping (`MappedByteBuffer`).
- **Debug APK**: `app/build/outputs/apk/debug/app-debug.apk` (24.3 MB)

### Supporting 32-bit Devices (armeabi-v7a)
By default, the APK builds exclusively for `arm64-v8a` to minimize APK size. To support legacy 32-bit devices, add `"armeabi-v7a"` to `abiFilters` in `app/build.gradle.kts`:
```kotlin
ndk {
    abiFilters += listOf("arm64-v8a", "armeabi-v7a")
}
```

### Dependencies & Justification
- `com.google.ai.edge.litert:litert:1.4.2`: Bundled LiteRT C++ runtime and JNI bindings with XNNPACK acceleration.
- `androidx.activity:activity:1.13.0`: ComponentActivity and back-press handling.
- `androidx.exifinterface:exifinterface:1.4.2`: Orientation tag decoding for upright photo rotation.
- `org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2`: Asynchronous execution and dedicated single-thread dispatcher for inference.
- `androidx.camera:camera-*`: CameraX 1.6.2 for in-app photo capture.
- `androidx.documentfile:documentfile:1.0.1`: *Justification:* Enables user-directed SAF folder export of benchmark CSV/JSON runs without requiring legacy storage permissions.
- `junit:junit:4.13.2`: Unit testing for letterbox math, NCHW pixel packing, and NMS.

---

## 5. Device Setup & Sideloading (`adb`)

### Install the APK
```bash
adb install -r app/build/outputs/apk/release/app-release.apk
```

### Push Test Dataset (for Batch Benchmarking)
```bash
# Create dataset directory on device
adb shell mkdir -p /sdcard/Android/data/org.research.carddamage/files/dataset/

# Push images
adb push path/to/local/images/*.jpg /sdcard/Android/data/org.research.carddamage/files/dataset/
```

### Push Parity Tensors (for Conversion Parity Test)
```bash
# Create parity directory on device
adb shell mkdir -p /sdcard/Android/data/org.research.carddamage/files/parity/

# Push raw little-endian float32 reference tensors
adb push input.bin /sdcard/Android/data/org.research.carddamage/files/parity/
adb push output_ref.bin /sdcard/Android/data/org.research.carddamage/files/parity/
```

### Pull Benchmark Results to Desktop
```bash
adb pull /sdcard/Android/data/org.research.carddamage/files/runs/ ./research_runs/
```

---

## 6. How to Run Each Experiment

1. **Single Image Detection**:
   - Tap **Pick Image from Gallery** (or **Capture Photo (CameraX)**).
   - View annotated bounding boxes with distinct high-contrast colors and text labels (e.g. `[dent 84%]`).
   - Drag the **Confidence Slider** to re-filter detections dynamically without re-running the model.
   - Toggle between **Boxes ON** and **Original**.
   - Check stage timings breakdown: `Decode | Preprocess | Inference | Postprocess | Total`.
   - Results are automatically recorded to `runs/<run_id>/`.

2. **Batch Latency Sweep**:
   - Tap **Batch Benchmark & Sustained Test**.
   - Select your image dataset folder (via SAF or default `files/dataset/`).
   - Configure Warmup (default 10), Repeats (default 100), and Thread Sweep (e.g. `1, 2, 4, 8`).
   - Tap **Start Latency Sweep**. The screen stays on automatically.
   - Records cold start, warmup, and individual measured iterations with battery temperature carry-over logged to `timings.csv` and `run_summary.json`.

3. **Sustained Load & Thermal Throttling Test**:
   - Tap **Start Sustained Test** (runs continuous inferences for 300 iterations or 5 minutes).
   - Every 10 iterations, logs elapsed time, median latency, battery temperature, battery level, charging status, thermal status (API 29+), and PSS memory to `sustained.csv`.

4. **Conversion Parity Test**:
   - Tap **Conversion Parity Test** -> **Run Parity Comparison**.
   - Compares raw LiteRT output against PyTorch reference `output_ref.bin` with pass tolerance `0.01` (and counts elements exceeding `0.001`).
   - Displays max absolute difference, mean difference, and PASS/FAIL.

5. **Device & Offline Audit**:
   - Tap **Device & Offline Check** to view the full audit JSON confirming GMS absence, zero network permissions, CPU architecture, and SoC model.

---

## 7. Data Dictionary & Export Schemas

All runs are exported under `runs/<run_id>/`:

- **`device.json`**: Hardware, OS, and model audit:
  - `manufacturer`, `model`, `device`, `board`, `hardware`, `soc_model`, `supported_abis`, `cpu_core_count`, `total_ram_mb`, `android_release`, `android_sdk`, `lineageos_build_display`, `screen_width_px`, `screen_height_px`, `screen_density_dpi`, `gms_installed` (boolean), `internet_permission_declared` (boolean), `model_sha256`, `model_size_bytes`, `input_shape`, `output_shape`, `input_dtype`, `output_dtype`, `layout_used`, `box_normalization_detected`.

- **`run_summary.json`**: Run-level metadata and aggregate statistics:
  - `run_id`, `timestamp` (ISO 8601), `image_set_name`, `num_images`, `thread_sweep_results` (mean, std, min, median, p95, max for each stage), `memory_checkpoints` (PSS MB and native heap bytes before load and after run), `battery_start`/`battery_end` (level, temp °C, charging state), `thermal_start`/`thermal_end`.

- **`timings.csv`**: Un-aggregated, per-iteration stage timestamps:
  - `run_id,image_id,iter,phase,threads,delegate,decode_ms,preprocess_ms,inference_ms,postprocess_ms,total_ms`
  - `phase`: `cold` (first run), `warmup`, or `measure`.
  - `delegate`: `cpu_xnnpack`.

- **`detections.csv`**: Predictions for all processed images at confidence $\ge$ `logging_floor`:
  - `run_id,image_id,img_w,img_h,det_idx,class_id,class_name,confidence,x1,y1,x2,y2,nms_iou,logging_floor`
  - Coordinates are in original-image pixel space for direct evaluation.

- **`sustained.csv`**: Telemetry during continuous load:
  - `run_id,elapsed_s,iter,median_latency_ms_last10,battery_temp_c,battery_level_pct,charging,thermal_status,pss_mb`.

- **`parity.json`**:
  - `has_reference_files`, `passed`, `max_abs_diff`, `mean_abs_diff`, `count_diff_above_threshold`, `threshold_used`, `pass_tolerance`, `total_elements`, `layout_used`, `box_normalization_detected`.

---

## 8. Desktop Evaluation Tools (`tools/`)

Lightweight Python scripts (requiring only `numpy` and `pandas`) are provided in `tools/`:

### 1. Timing Summary & Thermal Plotting
```bash
python tools/summarize_timings.py --timings runs/run_xxx/timings.csv --sustained runs/run_xxx/sustained.csv --plot thermal_curve.png
```
- Prints per-thread, per-stage stats (mean, std, min, median, p95 using `method="lower"` to match `Stats.kt`, max), including both `pipeline_ms` (`preprocess_ms + inference_ms + postprocess_ms`) and `total_ms` (`decode_ms + pipeline_ms`).
- Flags cold start separately.
- Plots latency degradation vs battery temperature over time.

### 2. mAP Evaluation (Ultralytics-aligned 101-point AP)
```bash
python tools/evaluate_map.py --detections runs/run_xxx/detections.csv --labels path/to/yolo_labels/ --out map.json
```
- Deduplicates repeated benchmark passes per image (`det_idx == 0` pass tracking), then computes per-class and overall AP50 and mAP@0.5:0.95 with 101-point interpolation.

### 3. Confidence-Threshold & Image-Level Evaluation
```bash
# Evaluate against YOLO format label txt files
python tools/evaluate_predictions.py --detections runs/run_xxx/detections.csv --labels path/to/yolo_labels/ --conf 0.25

# Compare directly against PyTorch best.pt reference predictions
python tools/evaluate_predictions.py --detections runs/run_xxx/detections.csv --reference pytorch_predictions.csv --conf 0.25
```
- Greedy one-to-one matching by descending confidence at IoU $\ge 0.50$.
- Computes Precision, Recall, F1, all-point interpolated AP50 per class and overall mAP50 at a fixed confidence threshold.
- Computes image-level damage recall and false-alarm rates on undamaged vehicles.

---

## 9. Google Colab Reference Export Snippet

Run this snippet in Colab to generate reference binary tensors from `yolov8n_cardd.tflite` and reference predictions from PyTorch `best.pt`:

```python
# ==============================================================
# Google Colab Snippet: Export Reference Tensors & Predictions
# ==============================================================
import numpy as np
import tensorflow as tf
import torch
import cv2
import pandas as pd

# 1. Export reference input.bin and output_ref.bin for one image
img = cv2.imread("test_car.jpg")
h, w, _ = img.shape
scale = min(640 / w, 640 / h)
nw, nh = int(round(w * scale)), int(round(h * scale))
resized = cv2.resize(img, (nw, nh))
padded = np.full((640, 640, 3), 114, dtype=np.uint8)
pad_x = int(round((640 - nw) / 2.0 - 0.1))
pad_y = int(round((640 - nh) / 2.0 - 0.1))
padded[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
nchw_input = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...] # [1, 3, 640, 640]

# Save input.bin (little-endian float32)
nchw_input.astype(np.float32).tofile("input.bin")

# Run TFLite interpreter
interpreter = tf.lite.Interpreter(model_path="yolov8n_cardd.tflite")
interpreter.allocate_tensors()
in_idx = interpreter.get_input_details()[0]['index']
out_idx = interpreter.get_output_details()[0]['index']
interpreter.set_tensor(in_idx, nchw_input)
interpreter.invoke()
tflite_out = interpreter.get_tensor(out_idx) # [1, 10, 8400]

# Save output_ref.bin
tflite_out.astype(np.float32).tofile("output_ref.bin")
print("Saved input.bin and output_ref.bin successfully!")

# 2. Export PyTorch best.pt detections to CSV schema
from ultralytics import YOLO
model = YOLO("best.pt")
results = model("test_car.jpg", conf=0.01, iou=0.45)
records = []
for idx, box in enumerate(results[0].boxes):
    cls_id = int(box.cls[0].item())
    conf = float(box.conf[0].item())
    xyxy = box.xyxy[0].tolist()
    records.append({
        "run_id": "pytorch_ref", "image_id": "test_car",
        "img_w": w, "img_h": h, "det_idx": idx,
        "class_id": cls_id, "class_name": model.names[cls_id],
        "confidence": conf, "x1": xyxy[0], "y1": xyxy[1], "x2": xyxy[2], "y2": xyxy[3],
        "nms_iou": 0.45, "logging_floor": 0.01
    })
pd.DataFrame(records).to_csv("pytorch_predictions.csv", index=False)
print("Saved pytorch_predictions.csv!")
```

---

## 10. Verification & Acceptance Checklist

### Verified in Build Environment
- [x] **Zero Network Permission**: Manifest verified with `tools:node="remove"`, merged release manifest contains no `INTERNET` permission.
- [x] **No Google Play Dependencies**: `releaseRuntimeClasspath` dependency audit confirmed 0 occurrences of `com.google.android.gms`, `firebase`, or `mlkit`.
- [x] **Release APK Build & Minification**: Built with R8 minification and resource shrinking enabled. Release APK size: **17.4 MB** (budget $\le$ 25 MB).
- [x] **Uncompressed Model Asset**: Confirmed via zip inspection that `assets/yolov8n_cardd.tflite` has `compress_type=0` (stored uncompressed) for zero-copy memory mapping.
- [x] **Unit Tests Passed**:
  - `DetectorMathTest.testLetterboxMathAndInverseRoundTrip` (coordinate round-trip within 0.1 px).
  - `DetectorMathTest.testNchwPackingOrder` (exact NCHW channel plane order).
  - `DetectorMathTest.testExifOrientationHandlingAll8` (all 8 EXIF orientation cases).
  - `DetectorMathTest.testPostprocessDecodingAndClassAwareNms` (class-aware NMS suppression and filtering).
  - `ExporterTest.testCsvEscaping` & `testDecimalFormattingAlwaysUsesDot`.
  - `ExporterTest.testStageSummaryStatsMath`.

### Real-Device Scope and Remaining Checks
- **Inference latency**: A release-build benchmark was measured on a Samsung SM-A750GN. The paper reports that run's median and 95th-percentile end-to-end latency. These results describe that device and run configuration.
- **Thermal behavior**: Repeat sustained-load measurements under documented room temperature, charging, and device conditions before drawing broader conclusions about thermal throttling.
- **Device coverage**: CameraX, image decoding, and performance can vary across Android devices. Android 10 compatibility was checked on the Samsung test phone; other devices and Android versions need their own checks.

---

## 11. Licensing, Privacy & Ethics

- **Model & Dataset Licensing**: The YOLOv8 model was trained with Ultralytics YOLOv8 (AGPL-3.0) on the CarDD dataset (intended for non-commercial research and educational use). Any distribution of this application must comply with these licenses.
- **Privacy Compliance**: Photos of vehicles may contain visible faces, license plates, or location data. This app operates 100% offline, transmits zero data, and by default does not retain photos. When "Save annotated copies" is enabled, images are saved as clean PNG files without EXIF metadata to ensure GPS and device tags are discarded.
- **Human Review**: Results represent statistical model inferences of "possible damage" to aid a human reviewer. This system must **not** be used as an automated insurance claim decision maker, repair cost estimator, or vehicle safety arbiter.
