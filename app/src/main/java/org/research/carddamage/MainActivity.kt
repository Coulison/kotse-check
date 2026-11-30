package org.research.carddamage

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import android.view.LayoutInflater
import android.view.OrientationEventListener
import android.view.Surface
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import android.widget.ToggleButton
import androidx.appcompat.app.AppCompatActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.documentfile.provider.DocumentFile
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.research.carddamage.detector.DamageDetector
import org.research.carddamage.detector.Detection
import org.research.carddamage.detector.ModelConfig
import org.research.carddamage.detector.PipelineResult
import org.research.carddamage.research.BenchmarkConfig
import org.research.carddamage.research.BenchmarkImageItem
import org.research.carddamage.research.BenchmarkRunner
import org.research.carddamage.research.DeviceInfo
import org.research.carddamage.research.ParityResult
import org.research.carddamage.research.ParityTest
import org.research.carddamage.research.RunSession
import org.research.carddamage.research.SustainedConfig
import org.research.carddamage.ui.AnnotatedImageView
import org.research.carddamage.ui.AppPreferences
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

enum class Screen {
    HOME,
    RESULT,
    BENCHMARK,
    PARITY,
    DEVICE_INFO,
    SETTINGS,
    CAMERA
}

class MainActivity : AppCompatActivity() {

    // Dedicated single-thread dispatcher for inference
    private val inferenceExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "InferenceThread")
    }
    private val inferenceDispatcher = inferenceExecutor.asCoroutineDispatcher()
    private val activityScope = CoroutineScope(Dispatchers.Main + Job())

    private lateinit var prefs: AppPreferences
    private var modelConfig: ModelConfig? = null
    private var detector: DamageDetector? = null

    private var currentScreen = Screen.HOME
    private lateinit var container: ViewGroup

    // Cache of last single-image inference result
    private var lastResult: PipelineResult? = null

    // Benchmark state
    private var benchmarkJob: Job? = null
    private var benchmarkCancelled = false
    private var selectedDatasetTreeUri: Uri? = null
    private var lastBenchmarkSession: RunSession? = null

    // CameraX
    private var imageCapture: ImageCapture? = null
    private var orientationListenerActive = false
    private val orientationListener by lazy {
        object : OrientationEventListener(this) {
            override fun onOrientationChanged(orientation: Int) {
                if (orientation == ORIENTATION_UNKNOWN) return
                val rotation = when (orientation) {
                    in 45..134 -> Surface.ROTATION_270
                    in 135..224 -> Surface.ROTATION_180
                    in 225..314 -> Surface.ROTATION_90
                    else -> Surface.ROTATION_0
                }
                imageCapture?.targetRotation = rotation
            }
        }
    }

    // Pick image contract
    private val pickImageLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) {
            processSingleImage(uri)
        }
    }

    // Camera permission contract
    private val cameraPermissionLauncher = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) {
            showScreen(Screen.CAMERA)
        } else {
            Toast.makeText(this, "Camera permission required for capture", Toast.LENGTH_SHORT).show()
        }
    }

    // Select dataset folder contract
    private val selectDatasetFolderLauncher = registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        if (uri != null) {
            contentResolver.takePersistableUriPermission(
                uri,
                Intent.FLAG_GRANT_READ_URI_PERMISSION
            )
            selectedDatasetTreeUri = uri
            updateBenchmarkFolderText()
        }
    }

    // Export run contract
    private val exportRunLauncher = registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        if (uri != null) {
            val session = lastBenchmarkSession
            if (session != null) {
                activityScope.launch(Dispatchers.IO) {
                    try {
                        val count = session.exportToDocumentTree(uri)
                        withContext(Dispatchers.Main) {
                            Toast.makeText(this@MainActivity, "Exported $count files to target folder", Toast.LENGTH_LONG).show()
                        }
                    } catch (e: Exception) {
                        withContext(Dispatchers.Main) {
                            Toast.makeText(this@MainActivity, "Export failed: ${e.message}", Toast.LENGTH_LONG).show()
                        }
                    }
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Force dark mode for the whole app (fallback if Application class not applied)
        androidx.appcompat.app.AppCompatDelegate.setDefaultNightMode(androidx.appcompat.app.AppCompatDelegate.MODE_NIGHT_YES)
        setContentView(R.layout.activity_main)
        container = findViewById(R.id.mainContainer)
        prefs = AppPreferences(this)

        // Handle back button
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (currentScreen != Screen.HOME) {
                    if (currentScreen == Screen.BENCHMARK && benchmarkJob?.isActive == true) {
                        benchmarkCancelled = true
                        benchmarkJob?.cancel()
                    }
                    showScreen(Screen.HOME)
                } else {
                    finish()
                }
            }
        })

        loadModelConfigAsync()
        showScreen(Screen.HOME)
    }

    override fun onResume() {
        super.onResume()
        if (currentScreen == Screen.CAMERA && imageCapture != null) {
            enableOrientationListener()
        }
    }

    override fun onPause() {
        disableOrientationListener()
        super.onPause()
    }

    override fun onDestroy() {
        super.onDestroy()
        disableOrientationListener()
        benchmarkJob?.cancel()
        detector?.close()
        inferenceExecutor.shutdown()
    }

    private fun enableOrientationListener() {
        if (!orientationListenerActive && orientationListener.canDetectOrientation()) {
            orientationListener.enable()
            orientationListenerActive = true
        }
    }

    private fun disableOrientationListener() {
        if (orientationListenerActive) {
            orientationListener.disable()
            orientationListenerActive = false
        }
    }

    private fun loadModelConfigAsync() {
        activityScope.launch(Dispatchers.IO) {
            try {
                val json = assets.open(ModelConfig.ASSET_NAME).bufferedReader().use { it.readText() }
                val cfg = ModelConfig.parse(json)
                modelConfig = cfg
                val det = DamageDetector(applicationContext, cfg)
                detector = det
                withContext(Dispatchers.Main) {
                    findViewById<TextView>(R.id.tvHomeModelStatus)?.text = "Model: ${cfg.modelFile}"
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    Toast.makeText(this@MainActivity, "Model config error: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun showScreen(screen: Screen) {
        if (currentScreen == Screen.CAMERA && screen != Screen.CAMERA) {
            disableOrientationListener()
        }
        currentScreen = screen
        container.removeAllViews()
        val inflater = LayoutInflater.from(this)

        when (screen) {
            Screen.HOME -> renderHomeScreen(inflater)
            Screen.RESULT -> renderResultScreen(inflater)
            Screen.BENCHMARK -> renderBenchmarkScreen(inflater)
            Screen.PARITY -> renderParityScreen(inflater)
            Screen.DEVICE_INFO -> renderDeviceInfoScreen(inflater)
            Screen.SETTINGS -> renderSettingsScreen(inflater)
            Screen.CAMERA -> renderCameraScreen(inflater)
        }
    }

    // -------------------------------------------------------------
    // Screen 1: Home
    // -------------------------------------------------------------
    private fun renderHomeScreen(inflater: LayoutInflater) {
        val view = inflater.inflate(R.layout.screen_home, container, false)
        container.addView(view)

        view.findViewById<Button>(R.id.btnPickImage).setOnClickListener {
            pickImageLauncher.launch("image/*")
        }

        view.findViewById<Button>(R.id.btnCapturePhoto).setOnClickListener {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                showScreen(Screen.CAMERA)
            } else {
                cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
            }
        }

        view.findViewById<Button>(R.id.btnBenchmark).setOnClickListener {
            showScreen(Screen.BENCHMARK)
        }

        view.findViewById<Button>(R.id.btnParityTest).setOnClickListener {
            showScreen(Screen.PARITY)
        }

        view.findViewById<Button>(R.id.btnDeviceInfo).setOnClickListener {
            showScreen(Screen.DEVICE_INFO)
        }

        view.findViewById<Button>(R.id.btnSettings).setOnClickListener {
            showScreen(Screen.SETTINGS)
        }

        val tvStatus = view.findViewById<TextView>(R.id.tvHomeModelStatus)
        val cfg = modelConfig
        if (cfg != null && tvStatus != null) {
            tvStatus.text = "Model: ${cfg.modelFile}"
        }
    }

    // -------------------------------------------------------------
    // Single image pipeline invocation
    // -------------------------------------------------------------
    private fun processSingleImage(uri: Uri) {
        val det = detector
        if (det == null) {
            Toast.makeText(this, "Model initializing, please retry", Toast.LENGTH_SHORT).show()
            return
        }

        val imageId = queryDisplayName(uri)
        val session = RunSession(this, RunSession.createRunId(), "single_image")

        activityScope.launch {
            try {
                val result = withContext(inferenceDispatcher) {
                    det.ensureLoaded(prefs.threads)
                    val r = det.runPipeline(
                        contentResolver,
                        uri,
                        imageId,
                        keepBitmap = true,
                        loggingFloor = prefs.loggingFloor,
                        nmsIou = prefs.nmsIou
                    )
                    // Record in single-image session
                    session.writeDeviceJson(det)
                    session.appendTiming(imageId, 1, "measure", prefs.threads, DamageDetector.DELEGATE, r.timings)
                    session.appendDetections(imageId, r.origW, r.origH, r.detections, prefs.nmsIou, prefs.loggingFloor)
                    r
                }

                lastResult = result

                // Optional: Save annotated copy (stripped of EXIF) if requested
                if (prefs.saveAnnotatedCopies && result.bitmap != null) {
                    saveAnnotatedCopyAsync(result)
                }

                showScreen(Screen.RESULT)
            } catch (e: Exception) {
                Toast.makeText(this@MainActivity, "Inference error: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun queryDisplayName(uri: Uri): String {
        var name = "img_${System.currentTimeMillis()}"
        try {
            contentResolver.query(uri, null, null, null, null)?.use { cursor ->
                val nameIndex = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (nameIndex != -1 && cursor.moveToFirst()) {
                    val s = cursor.getString(nameIndex)
                    if (!s.isNullOrBlank()) name = s
                }
            }
        } catch (e: Exception) {
            // fallback
        }
        return name.substringBeforeLast('.')
    }

    private fun saveAnnotatedCopyAsync(res: PipelineResult) {
        activityScope.launch(Dispatchers.IO) {
            try {
                val bmp = res.bitmap ?: return@launch
                val annotated = bmp.copy(Bitmap.Config.ARGB_8888, true)
                val canvas = Canvas(annotated)
                val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.RED
                    style = Paint.Style.STROKE
                    strokeWidth = 3f
                }
                for (d in res.detections) {
                    if (d.confidence >= prefs.displayConfidence) {
                        val sx = bmp.width.toFloat() / res.origW
                        val sy = bmp.height.toFloat() / res.origH
                        canvas.drawRect(d.x1 * sx, d.y1 * sy, d.x2 * sx, d.y2 * sy, paint)
                    }
                }
                val dir = File(getExternalFilesDir(null), "annotated")
                dir.mkdirs()
                val outFile = File(dir, "${res.imageId}_annotated.png")
                FileOutputStream(outFile).use { fos ->
                    // PNG does not store EXIF metadata -> privacy compliant
                    annotated.compress(Bitmap.CompressFormat.PNG, 100, fos)
                }
                annotated.recycle()
            } catch (e: Exception) {
                // Ignore silent save failure
            }
        }
    }

    // -------------------------------------------------------------
    // Screen 2: Result
    // -------------------------------------------------------------
    private fun renderResultScreen(inflater: LayoutInflater) {
        val view = inflater.inflate(R.layout.screen_result, container, false)
        container.addView(view)

        val res = lastResult ?: run {
            showScreen(Screen.HOME)
            return
        }

        val imageView = view.findViewById<AnnotatedImageView>(R.id.annotatedImageView)
        val tvTimings = view.findViewById<TextView>(R.id.tvTimings)
        val tvDetectionsList = view.findViewById<TextView>(R.id.tvDetectionsList)
        val tvSliderLabel = view.findViewById<TextView>(R.id.tvSliderLabel)
        val sbConfidence = view.findViewById<SeekBar>(R.id.sbConfidence)
        val toggleAnnotations = view.findViewById<ToggleButton>(R.id.toggleAnnotations)

        view.findViewById<Button>(R.id.btnResultBack).setOnClickListener {
            showScreen(Screen.HOME)
        }

        imageView.bitmap = res.bitmap
        imageView.detections = res.detections
        imageView.origW = res.origW
        imageView.origH = res.origH
        imageView.displayConfidenceThreshold = prefs.displayConfidence

        val initialProgress = (prefs.displayConfidence * 100).toInt()
        sbConfidence.progress = initialProgress
        tvSliderLabel.text = "Confidence: $initialProgress%"

        fun updateDetectionsList(threshold: Float) {
            val visible = res.detections.filter { it.confidence >= threshold }
            if (visible.isEmpty()) {
                tvDetectionsList.text = "No damage detected above ${(threshold * 100).toInt()}% confidence."
            } else {
                val sb = StringBuilder()
                for ((idx, d) in visible.withIndex()) {
                    sb.append("${idx + 1}. [${d.className}] ${(d.confidence * 100).toInt()}%  ")
                    sb.append("box: (${d.x1.toInt()}, ${d.y1.toInt()}) to (${d.x2.toInt()}, ${d.y2.toInt()})\n")
                }
                tvDetectionsList.text = sb.toString().trimEnd()
            }
        }

        updateDetectionsList(prefs.displayConfidence)

        sbConfidence.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                val conf = (progress.coerceAtLeast(1)) / 100f
                tvSliderLabel.text = "Confidence: $progress%"
                imageView.displayConfidenceThreshold = conf
                updateDetectionsList(conf)
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {
                prefs.displayConfidence = (sbConfidence.progress.coerceAtLeast(1)) / 100f
            }
        })

        toggleAnnotations.setOnCheckedChangeListener { _, isChecked ->
            imageView.showAnnotations = isChecked
        }

        val t = res.timings
        tvTimings.text = String.format(
            Locale.US,
            "Timings: Decode %.1fms | Pre %.1fms | Infer %.1fms | Post %.1fms | Total %.1fms",
            t.decodeMs, t.preprocessMs, t.inferenceMs, t.postprocessMs, t.totalMs
        )
    }

    // -------------------------------------------------------------
    // Screen 3: Benchmark & Sustained Test
    // -------------------------------------------------------------
    private fun renderBenchmarkScreen(inflater: LayoutInflater) {
        val view = inflater.inflate(R.layout.screen_benchmark, container, false)
        container.addView(view)

        view.findViewById<Button>(R.id.btnBenchmarkBack).setOnClickListener {
            if (benchmarkJob?.isActive == true) {
                benchmarkCancelled = true
                benchmarkJob?.cancel()
            }
            showScreen(Screen.HOME)
        }

        val btnSelectFolder = view.findViewById<Button>(R.id.btnSelectFolder)
        val btnUseDefault = view.findViewById<Button>(R.id.btnUseDefaultFolder)
        val btnStartBenchmark = view.findViewById<Button>(R.id.btnStartBenchmark)
        val btnStartSustained = view.findViewById<Button>(R.id.btnStartSustained)
        val btnCancel = view.findViewById<Button>(R.id.btnCancelRun)
        val btnExportRun = view.findViewById<Button>(R.id.btnExportRun)
        val pbBenchmark = view.findViewById<ProgressBar>(R.id.pbBenchmark)
        val tvStatus = view.findViewById<TextView>(R.id.tvBenchmarkStatus)
        val tvOutput = view.findViewById<TextView>(R.id.tvBenchmarkOutput)

        updateBenchmarkFolderText()

        btnSelectFolder.setOnClickListener {
            selectDatasetFolderLauncher.launch(null)
        }

        btnUseDefault.setOnClickListener {
            selectedDatasetTreeUri = null
            updateBenchmarkFolderText()
        }

        btnExportRun.setOnClickListener {
            exportRunLauncher.launch(null)
        }

        btnCancel.setOnClickListener {
            benchmarkCancelled = true
            benchmarkJob?.cancel()
            tvStatus.text = "Benchmark cancelled by user."
            pbBenchmark.visibility = View.GONE
            btnCancel.visibility = View.GONE
            btnStartBenchmark.isEnabled = true
            btnStartSustained.isEnabled = true
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }

        btnStartBenchmark.setOnClickListener {
            val warmup = view.findViewById<EditText>(R.id.etWarmup).text.toString().toIntOrNull() ?: 10
            val repeats = view.findViewById<EditText>(R.id.etRepeats).text.toString().toIntOrNull() ?: 100
            val threadsRaw = view.findViewById<EditText>(R.id.etThreadSweep).text.toString()
            val threads = threadsRaw.split(",")
                .mapNotNull { it.trim().toIntOrNull() }
                .distinct().filter { it in 1..32 }
                .ifEmpty { listOf(1, 2, 4) }

            startLatencySweep(
                warmup = warmup,
                repeats = repeats,
                threads = threads,
                tvStatus = tvStatus,
                tvOutput = tvOutput,
                pb = pbBenchmark,
                btnStart = btnStartBenchmark,
                btnSustained = btnStartSustained,
                btnCancel = btnCancel,
                btnExport = btnExportRun
            )
        }

        btnStartSustained.setOnClickListener {
            startSustainedTest(
                tvStatus = tvStatus,
                tvOutput = tvOutput,
                pb = pbBenchmark,
                btnStart = btnStartBenchmark,
                btnSustained = btnStartSustained,
                btnCancel = btnCancel,
                btnExport = btnExportRun
            )
        }
    }

    private fun updateBenchmarkFolderText() {
        val tv = findViewById<TextView>(R.id.tvSelectedFolder) ?: return
        val uri = selectedDatasetTreeUri
        if (uri != null) {
            tv.text = "Folder: $uri"
        } else {
            val defDir = File(getExternalFilesDir(null), "dataset")
            tv.text = "Folder: Default external files dir (${defDir.absolutePath})"
        }
    }

    private fun loadImagesForBenchmark(): List<BenchmarkImageItem> {
        val list = mutableListOf<BenchmarkImageItem>()
        val treeUri = selectedDatasetTreeUri

        if (treeUri != null) {
            val doc = DocumentFile.fromTreeUri(this, treeUri)
            if (doc != null && doc.isDirectory) {
                for (f in doc.listFiles()) {
                    if (f.isFile && (f.type?.startsWith("image/") == true ||
                                f.name?.endsWith(".jpg", true) == true ||
                                f.name?.endsWith(".jpeg", true) == true ||
                                f.name?.endsWith(".png", true) == true)) {
                        val name = f.name?.substringBeforeLast('.') ?: "img"
                        list.add(BenchmarkImageItem(f.uri, name))
                    }
                }
            }
        } else {
            // Default folder: files/dataset/
            val defDir = File(getExternalFilesDir(null), "dataset")
            if (defDir.exists() && defDir.isDirectory) {
                val files = defDir.listFiles { _, name ->
                    val lower = name.lowercase()
                    lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".png")
                } ?: emptyArray()
                for (f in files) {
                    list.add(BenchmarkImageItem(Uri.fromFile(f), f.nameWithoutExtension))
                }
            }
        }
        return list
    }

    private fun startLatencySweep(
        warmup: Int,
        repeats: Int,
        threads: List<Int>,
        tvStatus: TextView,
        tvOutput: TextView,
        pb: ProgressBar,
        btnStart: Button,
        btnSustained: Button,
        btnCancel: Button,
        btnExport: Button
    ) {
        val det = detector ?: run {
            Toast.makeText(this, "Model not ready", Toast.LENGTH_SHORT).show()
            return
        }

        val images = loadImagesForBenchmark()
        if (images.isEmpty()) {
            Toast.makeText(this, "No images found in selected folder! Push images or pick folder.", Toast.LENGTH_LONG).show()
            return
        }

        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        btnStart.isEnabled = false
        btnSustained.isEnabled = false
        btnCancel.visibility = View.VISIBLE
        pb.visibility = View.VISIBLE
        pb.isIndeterminate = false
        pb.max = repeats * threads.size
        pb.progress = 0
        benchmarkCancelled = false

        val session = RunSession(this, RunSession.createRunId(), "benchmark_sweep")
        lastBenchmarkSession = session

        val runner = BenchmarkRunner(this, det)
        val config = BenchmarkConfig(
            imageSetName = "dataset",
            threadSweep = threads,
            warmupCount = warmup,
            repeatsCount = repeats,
            pauseBetweenConfigsMs = 15000L, // 15s between thread sweeps
            loggingFloor = prefs.loggingFloor,
            nmsIou = prefs.nmsIou
        )

        benchmarkJob = activityScope.launch {
            try {
                val results = withContext(inferenceDispatcher) {
                    runner.runLatencySweep(
                        images = images,
                        config = config,
                        session = session,
                        onProgress = { status, thread, iter, totalIters ->
                            activityScope.launch(Dispatchers.Main) {
                                tvStatus.text = status
                                if (iter in 1..totalIters) {
                                    val threadIndex = threads.indexOf(thread).coerceAtLeast(0)
                                    pb.progress = threadIndex * totalIters + iter
                                }
                            }
                        },
                        isCancelled = { benchmarkCancelled }
                    )
                }

                tvStatus.text = "Benchmark completed! Run ID: ${session.runId}"
                btnExport.visibility = View.VISIBLE

                val sb = StringBuilder()
                sb.append("=== BENCHMARK RESULTS (Run: ${session.runId}) ===\n")
                sb.append("Images: ${images.size} | Warmup: $warmup | Repeats: $repeats\n\n")

                for (st in results) {
                    sb.append("--- Threads: ${st.threads} ---\n")
                    sb.append(String.format(Locale.US, "Model load: %.1fms | Cold start: %.1fms\n", st.modelLoadMs, st.coldStartMs))
                    sb.append(String.format(Locale.US, "Inference: mean=%.1fms, median=%.1fms, p95=%.1fms (min=%.1f, max=%.1f)\n",
                        st.inferenceStats.mean, st.inferenceStats.median, st.inferenceStats.p95, st.inferenceStats.min, st.inferenceStats.max))
                    sb.append(String.format(Locale.US, "Total:     mean=%.1fms, median=%.1fms, p95=%.1fms\n\n",
                        st.totalStats.mean, st.totalStats.median, st.totalStats.p95))
                }
                sb.append("Export files written to: ${session.runDir.absolutePath}\n")
                tvOutput.text = sb.toString()

            } catch (e: Exception) {
                tvStatus.text = "Error: ${e.message}"
            } finally {
                pb.visibility = View.GONE
                btnCancel.visibility = View.GONE
                btnStart.isEnabled = true
                btnSustained.isEnabled = true
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            }
        }
    }

    private fun startSustainedTest(
        tvStatus: TextView,
        tvOutput: TextView,
        pb: ProgressBar,
        btnStart: Button,
        btnSustained: Button,
        btnCancel: Button,
        btnExport: Button
    ) {
        val det = detector ?: return
        val images = loadImagesForBenchmark()
        if (images.isEmpty()) {
            Toast.makeText(this, "No images found in selected folder", Toast.LENGTH_LONG).show()
            return
        }

        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        btnStart.isEnabled = false
        btnSustained.isEnabled = false
        btnCancel.visibility = View.VISIBLE
        pb.visibility = View.VISIBLE
        pb.isIndeterminate = false
        pb.max = 300
        pb.progress = 0
        benchmarkCancelled = false

        val session = RunSession(this, RunSession.createRunId(), "sustained_test")
        lastBenchmarkSession = session

        val runner = BenchmarkRunner(this, det)
        val config = SustainedConfig(
            threads = prefs.threads,
            maxCount = 300,
            maxDurationSeconds = 300,
            loggingFloor = prefs.loggingFloor,
            nmsIou = prefs.nmsIou
        )

        benchmarkJob = activityScope.launch {
            try {
                withContext(inferenceDispatcher) {
                    runner.runSustainedLoad(
                        images = images,
                        config = config,
                        session = session,
                        onProgress = { iter, maxIter, medianMs, tempC ->
                            activityScope.launch(Dispatchers.Main) {
                                pb.progress = iter
                                tvStatus.text = String.format(Locale.US, "Sustained iter %d/%d | Median: %.1fms | Temp: %.1f°C",
                                    iter, maxIter, medianMs, tempC)
                            }
                        },
                        isCancelled = { benchmarkCancelled }
                    )
                }

                tvStatus.text = "Sustained test completed! Run ID: ${session.runId}"
                btnExport.visibility = View.VISIBLE
                tvOutput.text = "Sustained log written to:\n${session.runDir.absolutePath}/sustained.csv\n\nRun 'python tools/summarize_timings.py' on desktop to analyze thermal throttling."

            } catch (e: Exception) {
                tvStatus.text = "Error: ${e.message}"
            } finally {
                pb.visibility = View.GONE
                btnCancel.visibility = View.GONE
                btnStart.isEnabled = true
                btnSustained.isEnabled = true
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            }
        }
    }

    // -------------------------------------------------------------
    // Screen 4: Parity Test
    // -------------------------------------------------------------
    private fun renderParityScreen(inflater: LayoutInflater) {
        val view = inflater.inflate(R.layout.screen_parity, container, false)
        container.addView(view)

        view.findViewById<Button>(R.id.btnParityBack).setOnClickListener {
            showScreen(Screen.HOME)
        }

        val btnRun = view.findViewById<Button>(R.id.btnRunParity)
        val tvStatus = view.findViewById<TextView>(R.id.tvParityStatus)
        val tvDetails = view.findViewById<TextView>(R.id.tvParityDetails)

        btnRun.setOnClickListener {
            val det = detector ?: return@setOnClickListener
            btnRun.isEnabled = false
            tvStatus.text = "Running parity comparison on inference thread..."

            activityScope.launch {
                val parity = withContext(inferenceDispatcher) {
                    ParityTest.run(this@MainActivity, det, prefs.threads)
                }
                btnRun.isEnabled = true

                if (!parity.hasReferenceFiles) {
                    tvStatus.text = "Status: Reference Files Missing"
                    tvStatus.setTextColor(Color.parseColor("#FF9800"))
                    tvDetails.text = parity.message
                } else if (parity.passed) {
                    tvStatus.text = "Status: PASSED"
                    tvStatus.setTextColor(Color.parseColor("#4CAF50"))
                    tvDetails.text = parity.toJson().toString(2)
                } else {
                    tvStatus.text = "Status: FAILED"
                    tvStatus.setTextColor(Color.parseColor("#F44336"))
                    tvDetails.text = parity.toJson().toString(2)
                }

                // Write parity.json to current run
                val session = RunSession(this@MainActivity, RunSession.createRunId(), "parity_test")
                session.writeParityJson(parity.toJson())
            }
        }
    }

    // -------------------------------------------------------------
    // Screen 5: Device & Offline Check
    // -------------------------------------------------------------
    private fun renderDeviceInfoScreen(inflater: LayoutInflater) {
        val view = inflater.inflate(R.layout.screen_device_info, container, false)
        container.addView(view)

        view.findViewById<Button>(R.id.btnDeviceInfoBack).setOnClickListener {
            showScreen(Screen.HOME)
        }

        val tvContent = view.findViewById<TextView>(R.id.tvDeviceJsonContent)

        activityScope.launch {
            val det = detector
            val json = withContext(Dispatchers.IO) {
                DeviceInfo.collect(this@MainActivity, det).toString(2)
            }
            tvContent.text = json
        }
    }

    // -------------------------------------------------------------
    // Screen 6: Settings
    // -------------------------------------------------------------
    private fun renderSettingsScreen(inflater: LayoutInflater) {
        val view = inflater.inflate(R.layout.screen_settings, container, false)
        container.addView(view)

        view.findViewById<Button>(R.id.btnSettingsBack).setOnClickListener {
            showScreen(Screen.HOME)
        }

        val etDisplayConf = view.findViewById<EditText>(R.id.etSettingDisplayConf)
        val etNmsIou = view.findViewById<EditText>(R.id.etSettingNmsIou)
        val etFloor = view.findViewById<EditText>(R.id.etSettingLoggingFloor)
        val etThreads = view.findViewById<EditText>(R.id.etSettingThreads)
        val cbSaveAnnotated = view.findViewById<CheckBox>(R.id.cbSaveAnnotated)
        val btnSave = view.findViewById<Button>(R.id.btnSaveSettings)

        etDisplayConf.setText(prefs.displayConfidence.toString())
        etNmsIou.setText(prefs.nmsIou.toString())
        etFloor.setText(prefs.loggingFloor.toString())
        etThreads.setText(prefs.threads.toString())
        cbSaveAnnotated.isChecked = prefs.saveAnnotatedCopies

        btnSave.setOnClickListener {
            val conf = etDisplayConf.text.toString().toFloatOrNull() ?: 0.25f
            val iou = etNmsIou.text.toString().toFloatOrNull() ?: 0.45f
            val floor = etFloor.text.toString().toFloatOrNull() ?: 0.01f
            val th = etThreads.text.toString().toIntOrNull() ?: 4

            prefs.displayConfidence = conf.coerceIn(0.01f, 1.0f)
            prefs.nmsIou = iou.coerceIn(0.1f, 0.95f)
            prefs.loggingFloor = floor.coerceIn(0.001f, 0.5f)
            prefs.threads = th.coerceIn(1, 32)
            prefs.saveAnnotatedCopies = cbSaveAnnotated.isChecked

            Toast.makeText(this, "Settings saved", Toast.LENGTH_SHORT).show()
            showScreen(Screen.HOME)
        }
    }

    // -------------------------------------------------------------
    // Screen 7: CameraX Capture (Phase 4)
    // -------------------------------------------------------------
    private fun renderCameraScreen(inflater: LayoutInflater) {
        val view = inflater.inflate(R.layout.screen_camera, container, false)
        container.addView(view)

        view.findViewById<Button>(R.id.btnCameraBack).setOnClickListener {
            showScreen(Screen.HOME)
        }

        val previewView = view.findViewById<PreviewView>(R.id.cameraPreview)
        val btnShutter = view.findViewById<Button>(R.id.btnShutter)

        startCameraX(previewView)

        btnShutter.setOnClickListener {
            takePhoto()
        }
    }

    private fun startCameraX(previewView: PreviewView) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            if (currentScreen != Screen.CAMERA) return@addListener
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }

            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()

            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    cameraSelector,
                    preview,
                    imageCapture
                )
                enableOrientationListener()
            } catch (e: Exception) {
                Toast.makeText(this, "Failed to bind camera: ${e.message}", Toast.LENGTH_SHORT).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun takePhoto() {
        val capture = imageCapture ?: return
        val cacheDir = File(cacheDir, "captures").apply { mkdirs() }
        val photoFile = File(cacheDir, "capture_${System.currentTimeMillis()}.jpg")
        val outputOptions = ImageCapture.OutputFileOptions.Builder(photoFile).build()

        capture.takePicture(
            outputOptions,
            ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                    val uri = Uri.fromFile(photoFile)
                    processSingleImage(uri)
                }

                override fun onError(exception: ImageCaptureException) {
                    Toast.makeText(this@MainActivity, "Capture failed: ${exception.message}", Toast.LENGTH_SHORT).show()
                }
            }
        )
    }
}
