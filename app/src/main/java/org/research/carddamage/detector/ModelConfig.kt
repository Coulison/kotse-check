package org.research.carddamage.detector

import org.json.JSONArray
import org.json.JSONObject

/**
 * Model contract, read from assets/model_config.json at startup (brief Section 2).
 * Nothing about the model is hard-coded in Kotlin; everything comes from this file.
 */
class ModelConfig(
    val modelFile: String,
    val inputSize: Int,
    val numCandidates: Int,
    val classNames: List<String>,
    val defaultConfidence: Float,
    val defaultNmsIou: Float,
    val defaultLoggingFloor: Float,
    val maxDetections: Int,
    val preNmsTopK: Int,
    val padValue: Int,
    val expectedInputShape: IntArray,
    val expectedOutputShape: IntArray,
    val boxNormalizedMaxThreshold: Float,
    val decodeTargetLongSide: Int,
    val parityDiffThreshold: Float,
    val parityPassMaxAbsDiff: Float,
) {
    val numClasses: Int get() = classNames.size

    fun validate() {
        require(numClasses > 0) { "model_config.json: class_names is empty" }
        require(expectedInputShape.size == 4 && expectedInputShape[0] == 1 &&
                expectedInputShape[1] == 3 && expectedInputShape[2] == inputSize &&
                expectedInputShape[3] == inputSize) {
            "model_config.json: expected_input_shape ${expectedInputShape.contentToString()} " +
                    "is not [1,3,$inputSize,$inputSize]"
        }
        require(expectedOutputShape.size == 3 && expectedOutputShape[0] == 1 &&
                expectedOutputShape[1] == 4 + numClasses && expectedOutputShape[2] == numCandidates) {
            "model_config.json: expected_output_shape ${expectedOutputShape.contentToString()} " +
                    "inconsistent with $numClasses classes and $numCandidates candidates"
        }
        require(preNmsTopK in 1..numCandidates && maxDetections >= 1) {
            "model_config.json: invalid pre_nms_top_k / max_detections"
        }
    }

    fun toJson(): JSONObject = JSONObject().apply {
        put("model_file", modelFile)
        put("input_size", inputSize)
        put("num_candidates", numCandidates)
        put("class_names", JSONArray(classNames))
        put("default_confidence", defaultConfidence.toDouble())
        put("default_nms_iou", defaultNmsIou.toDouble())
        put("default_logging_floor", defaultLoggingFloor.toDouble())
        put("max_detections", maxDetections)
        put("pre_nms_top_k", preNmsTopK)
        put("letterbox_pad_value", padValue)
        put("expected_input_shape", JSONArray(expectedInputShape.toList()))
        put("expected_output_shape", JSONArray(expectedOutputShape.toList()))
        put("box_normalized_max_threshold", boxNormalizedMaxThreshold.toDouble())
        put("decode_target_long_side", decodeTargetLongSide)
    }

    companion object {
        const val ASSET_NAME = "model_config.json"

        fun parse(text: String): ModelConfig {
            val o = JSONObject(text)
            fun ints(key: String): IntArray {
                val a = o.getJSONArray(key)
                return IntArray(a.length()) { a.getInt(it) }
            }
            fun f(key: String) = o.getDouble(key).toFloat()
            val namesArr = o.getJSONArray("class_names")
            val cfg = ModelConfig(
                modelFile = o.getString("model_file"),
                inputSize = o.getInt("input_size"),
                numCandidates = o.getInt("num_candidates"),
                classNames = List(namesArr.length()) { namesArr.getString(it) },
                defaultConfidence = f("default_confidence"),
                defaultNmsIou = f("default_nms_iou"),
                defaultLoggingFloor = f("default_logging_floor"),
                maxDetections = o.getInt("max_detections"),
                preNmsTopK = o.getInt("pre_nms_top_k"),
                padValue = o.getInt("letterbox_pad_value"),
                expectedInputShape = ints("expected_input_shape"),
                expectedOutputShape = ints("expected_output_shape"),
                boxNormalizedMaxThreshold = f("box_normalized_max_threshold"),
                decodeTargetLongSide = o.getInt("decode_target_long_side"),
                parityDiffThreshold = f("parity_diff_threshold"),
                parityPassMaxAbsDiff = f("parity_pass_max_abs_diff"),
            )
            cfg.validate()
            return cfg
        }
    }
}
