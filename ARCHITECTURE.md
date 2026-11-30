# Architecture Summary: CarDD Offline Damage Detector (YOLOv8n)

This document provides a comprehensive technical overview of the software architecture, subsystem design, data flows, and concurrency model for the offline car-damage detector Android application.

---

## 1. High-Level Architectural Pattern

The application is structured around a **modular, layered architecture** built for embedded edge inference and scientific research on Android / LineageOS ROMs.

```mermaid
graph TD
    subgraph UI ["Presentation Layer (Single-Activity State Machine)"]
        MA[MainActivity]
        SC[Screen State: HOME, RESULT, BENCHMARK, PARITY, DEVICE_INFO, SETTINGS, CAMERA]
        AIV[AnnotatedImageView - Custom Canvas Overlay]
    end

    subgraph Domain ["Inference & Detection Engine (detector/)"]
        DD[DamageDetector]
        PP[Preprocess - Letterbox & NCHW Packing]
        PO[Postprocess - Candidate Decode & NMS]
        GEO[Geometry - Class-Aware IoU]
        MC[ModelConfig - assets/model_config.json]
    end

    subgraph Runtime ["On-Device Runtime & ML Core"]
        LRT[LiteRT Interpreter - XNNPACK CPU Delegate]
        TFL[cardd_damage_detector_best.tflite - MappedByteBuffer]
    end

    subgraph Research ["Instrumentation & Research Suite (research/)"]
        BR[BenchmarkRunner - Sweeps & Sustained Runs]
        RS[RunSession - Session Lifecycle & Manifest]
        SN[Sensors - Battery, Thermal, PSS/Heap Memory]
        EXP[Exporter - CSV & JSON Schema Serializers]
        DI[DeviceInfo - LineageOS & GMS Audits]
        PT[ParityTest - Tensor Diff Verification]
    end

    subgraph Tools ["Desktop Analysis Suite (tools/)"]
        ST[summarize_timings.py]
        EP[evaluate_predictions.py]
    end

    MA --> DD
    MA --> BR
    MA --> PT
    MA --> DI
    MA --> AIV
    DD --> MC
    DD --> PP
    DD --> LRT
    DD --> PO
    PO --> GEO
    LRT --> TFL
    BR --> SN
    BR --> RS
    RS --> EXP
    EXP -.-> ST
    EXP -.-> EP
```

---

## 2. Subsystem Breakdown

### 2.1 Presentation Layer (`org.research.carddamage.ui` & `MainActivity`)
- **Single-Activity Architecture**: The entire application runs inside [`MainActivity`](file:///C:/Users/JusLe/Documents/GitHub/DA-YOLOv8n/app/src/main/java/org/research/carddamage/MainActivity.kt) inheriting from `AppCompatActivity`.
- **Zero-Navigation Dependency**: Screen routing is handled through an `enum class Screen { HOME, RESULT, BENCHMARK, PARITY, DEVICE_INFO, SETTINGS, CAMERA }`. View hierarchies are dynamically inflated into `R.id.mainContainer` with back-stack callbacks intercepted via `OnBackPressedCallback`.
- **Custom Hardware-Accelerated Rendering**: [`AnnotatedImageView`](file:///C:/Users/JusLe/Documents/GitHub/DA-YOLOv8n/app/src/main/java/org/research/carddamage/ui/AnnotatedImageView.kt) extends `View` to render the source photo with fitted aspect ratios and overlays bounding boxes and label chips directly on the Android `Canvas`.
- **Design System**: Strict slate-dark theme implemented in `res/values/themes.xml`, `colors.xml`, and `styles.xml`, utilizing Material Components (`MaterialButton`, cards, monospace code containers).

### 2.2 Model & Inference Pipeline (`org.research.carddamage.detector`)
The inference pipeline isolates image preprocessing, interpreter invocation, and postprocessing:

```mermaid
sequenceDiagram
    autonumber
    participant App as MainActivity / BenchmarkRunner
    participant Prep as Preprocess
    participant TFLite as LiteRT Interpreter (XNNPACK)
    participant Post as Postprocess
    participant Res as PipelineResult

    App->>Prep: Bitmap + Image Details
    Note over Prep: 1. EXIF orientation correction<br/>2. Scale & letterbox (gray 114 pad to 640x640)<br/>3. Channels-First (NCHW) RGB packing into direct ByteBuffer
    Prep-->>App: ByteBuffer inputBuffer + LetterboxInfo
    App->>TFLite: run(inputBuffer, outputBuffer)
    Note over TFLite: CPU inference with XNNPACK<br/>Direct memory mapping (1x10x8400)
    TFLite-->>App: Raw tensor [1, 10, 8400]
    App->>Post: outBuffer + LetterboxInfo + Thresholds
    Note over Post: 1. Strided candidate decode (cx,cy,w,h + class scores)<br/>2. Confidence floor filtering<br/>3. Top-300 score pruning<br/>4. Class-aware NMS (IoU)<br/>5. Un-letterbox coordinates to original image pixels
    Post-->>App: List<Detection>
    App-->>Res: PipelineResult (Timings + Detections + Bitmap)
```

- **Memory-Mapped Model**: The `.tflite` model asset is marked `noCompress` in Gradle, allowing direct zero-copy memory mapping (`MappedByteBuffer`) via `AssetFileDescriptor`.
- **Zero-Allocation Hot Path**: Pre-allocated direct `ByteBuffer` (native byte order) is reused across inferences to avoid GC pauses and allocation churn.
- **Strided Tensor Decoding**: Rather than allocating transposed copies of the `[1, 10, 8400]` output, candidates are decoded directly via strided indexing: `value = out[row * 8400 + candidateIndex]`.
- **Dual Threshold Strategy**:
  - *Display Threshold* (default `0.35`): Configurable at runtime via slider without re-running the model.
  - *Logging Floor* (default `0.01`): Captures all candidate detections for comprehensive offline mAP evaluation.

### 2.3 Research Instrumentation & Telemetry (`org.research.carddamage.research`)
Designed to output rigorous, publishable datasets without network access:

| Component | Responsibility | Generated Output |
|---|---|---|
| [`BenchmarkRunner`](file:///C:/Users/JusLe/Documents/GitHub/DA-YOLOv8n/app/src/main/java/org/research/carddamage/research/BenchmarkRunner.kt) | Runs cold-start, warmup iterations, repeat iterations, and sweeps across CPU thread counts `{1, 2, 4, cores}`. | `timings.csv`, `run_summary.json` |
| [`Sensors`](file:///C:/Users/JusLe/Documents/GitHub/DA-YOLOv8n/app/src/main/java/org/research/carddamage/research/Sensors.kt) | Samples PSS / Native Heap memory, sticky battery broadcasts (temperature, level, charging state), and Android thermal status (`PowerManager`). | `sustained.csv` |
| [`DeviceInfo`](file:///C:/Users/JusLe/Documents/GitHub/DA-YOLOv8n/app/src/main/java/org/research/carddamage/research/DeviceInfo.kt) | Records device fingerprinting, LineageOS build string, model SHA-256, tensor layouts, and audits for absence of GMS and INTERNET permissions. | `device.json` |
| [`ParityTest`](file:///C:/Users/JusLe/Documents/GitHub/DA-YOLOv8n/app/src/main/java/org/research/carddamage/research/ParityTest.kt) | Compares runtime outputs against ground-truth reference tensors (`input.bin`, `output_ref.bin`) exported from the original PyTorch model. | `parity.json` |
| [`Exporter`](file:///C:/Users/JusLe/Documents/GitHub/DA-YOLOv8n/app/src/main/java/org/research/carddamage/research/Exporter.kt) | Writes all metadata and detections to app-specific external files (`runs/<run_id>/`) or user-selected folders via Storage Access Framework (SAF). | `detections.csv`, run bundles |

---

## 3. Concurrency & Threading Model

The app enforces strict separation of execution contexts using Kotlin Coroutines:

```mermaid
graph LR
    subgraph MainThread ["Main Thread (Dispatchers.Main)"]
        UI_Events[UI Interaction & Screen Switching]
        Canvas_Draw[View Invalidation & AnnotatedImageView Rendering]
        Toast_UI[User Notifications & Progress Updates]
    end

    subgraph InferenceThread ["Dedicated Single-Thread Dispatcher (Executors.newSingleThreadExecutor)"]
        TFLite_Warmup[Model Load & Tensor Allocations]
        Preproc[Image Resizing & Letterbox Packing]
        TFLite_Run[Interpreter Inference Execution]
        Postproc[Class-aware NMS & Un-letterboxing]
    end

    subgraph IO_Pool ["I/O Coroutine Pool (Dispatchers.IO)"]
        File_Read[Image File Decoding via ExifInterface]
        CSV_Export[Writing CSV & JSON Datasets to Disk]
        SAF_Copy[SAF DocumentTree File Streaming]
    end

    UI_Events -->|Dispatch Job| InferenceThread
    InferenceThread -->|Yield Result| MainThread
    UI_Events -->|Launch IO| IO_Pool
    IO_Pool -->|Notify Complete| MainThread
```

1. **Inference Thread Isolation**: LiteRT is not thread-safe across concurrent calls. A dedicated single-thread executor (`InferenceThread`) guarantees sequential execution of preprocessing, inference, and NMS without blocking the UI or UI jank.
2. **Nanosecond Timing Accuracy**: Stage timings (`decode_ms`, `preprocess_ms`, `inference_ms`, `postprocess_ms`) use `System.nanoTime()` exclusively around their operational boundaries, excluding thread dispatch overhead and UI updates.
3. **Cancellation Safety**: Long-running benchmarks and sustained stress tests poll for cancellation flags between iterations and properly close resources.

---

## 4. Strict Offline Architecture & Security

1. **Air-Gapped Operation**:
   - Zero network permissions requested. `android.permission.INTERNET` and `android.permission.ACCESS_NETWORK_STATE` are stripped at build time via `tools:node="remove"`.
   - Bundled LiteRT (`com.google.ai.edge.litert:litert`) with embedded C++ XNNPACK runtimes. No Google Play Services, ML Kit, or Firebase dependencies.
2. **Privacy Protection**:
   - Camera and gallery images are analyzed in-memory.
   - When "Save annotated copies" is toggled in Settings, saved images are stripped of all EXIF metadata (GPS location, timestamp, camera make) prior to disk write.
3. **Deterministic Research Compliance**:
   - The app's `device.json` records binary verification attributes (`gms_installed: boolean`, `internet_permission_declared: boolean`) for peer-reviewed reproducibility.
