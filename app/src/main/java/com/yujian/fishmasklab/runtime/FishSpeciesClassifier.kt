package com.yujian.fishmasklab.runtime

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import com.yujian.fishmasklab.domain.ImageCoordinateMapper
import com.yujian.fishmasklab.domain.PixelBox
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter

class FishSpeciesClassifier(
  private val context: Context,
) {
  private val initializationMutex = Mutex()
  private val inferenceMutex = Mutex()
  private val closeRequested = AtomicBoolean(false)

  @Volatile
  var runtimeState: FishClassifierRuntimeState = FishClassifierRuntimeState.NOT_STARTED
    private set

  @Volatile
  var lastError: String? = null
    private set

  @Volatile
  var modelInfo: FishClassifierModelInfo? = null
    private set

  @Volatile
  var sessionCreateCount: Int = 0
    private set

  @Volatile
  var warmupDurationMs: Double? = null
    private set

  private var interpreter: Interpreter? = null

  fun isReady(): Boolean =
    runtimeState == FishClassifierRuntimeState.READY && interpreter != null && !closeRequested.get()

  suspend fun ensureReady(): FishClassifierModelInfo = withContext(Dispatchers.IO) {
    check(!closeRequested.get()) { "FishSpeciesClassifier is closing or closed" }
    if (isReady()) return@withContext requireNotNull(modelInfo)
    initializationMutex.withLock {
      check(!closeRequested.get()) { "FishSpeciesClassifier is closing or closed" }
      if (isReady()) return@withLock requireNotNull(modelInfo)
      var unpublished: Interpreter? = null
      try {
        runtimeState = FishClassifierRuntimeState.ASSET_VERIFYING
        lastError = null
        val audit = FishClassifierAssetAudit.verify(context)
        modelInfo = audit.modelInfo
        runtimeState = FishClassifierRuntimeState.SESSION_LOADING

        val modelBuffer = ByteBuffer.allocateDirect(audit.modelBytes.size)
          .order(ByteOrder.nativeOrder())
        modelBuffer.put(audit.modelBytes)
        modelBuffer.rewind()
        unpublished = Interpreter(modelBuffer, Interpreter.Options().apply { setNumThreads(1) })
        sessionCreateCount += 1
        runtimeState = FishClassifierRuntimeState.SESSION_READY

        validateActualTensors(unpublished, audit.modelInfo)
        runtimeState = FishClassifierRuntimeState.WARMING_UP
        val warmupStartNs = SystemClock.elapsedRealtimeNanos()
        val smokeInput = ByteBuffer.allocateDirect(1 * 3 * 224 * 224 * Float.SIZE_BYTES)
          .order(ByteOrder.nativeOrder())
        val smokeOutput = ByteBuffer.allocateDirect(1 * 15 * Float.SIZE_BYTES)
          .order(ByteOrder.nativeOrder())
        unpublished.run(smokeInput, smokeOutput)
        smokeOutput.rewind()
        val smokeValues = FloatArray(15) { smokeOutput.float }
        check(smokeValues.size == 15 && smokeValues.all { it.isFinite() }) {
          "TFLite zero-input shape smoke test returned invalid output"
        }
        warmupDurationMs =
          (SystemClock.elapsedRealtimeNanos() - warmupStartNs).coerceAtLeast(0L) / 1_000_000.0
        inferenceMutex.withLock {
          check(!closeRequested.get()) { "FishSpeciesClassifier closed during initialization" }
          interpreter = unpublished
          unpublished = null
        }
        runtimeState = FishClassifierRuntimeState.READY
        Log.i(
          TAG,
          "FISH_CLASSIFIER_MODEL_READY model=${audit.modelInfo.modelId} " +
            "sha256=${audit.modelInfo.modelSha256} threads=1 " +
            "input=${audit.modelInfo.inputShape} output=${audit.modelInfo.outputShape} smoke=PASS",
        )
        audit.modelInfo
      } catch (cancelled: CancellationException) {
        unpublished?.close()
        runtimeState = FishClassifierRuntimeState.ERROR
        lastError = "INITIALIZATION_CANCELLED"
        throw cancelled
      } catch (failure: Throwable) {
        unpublished?.close()
        runtimeState = FishClassifierRuntimeState.ERROR
        lastError = failure.message ?: failure.javaClass.simpleName
        Log.e(TAG, "Classifier initialization failed", failure)
        throw failure
      }
    }
  }

  suspend fun classify(
    displayBitmap: Bitmap,
    detectionBox: PixelBox,
    mapper: ImageCoordinateMapper,
    onInferenceStart: (Long) -> Unit = {},
  ): FishClassifierResult = withContext(Dispatchers.Default) {
    val info = ensureReady()
    require(!displayBitmap.isRecycled) { "displayBitmap was recycled before classifier inference" }
    val cropStartNs = SystemClock.elapsedRealtimeNanos()
    val (cropBitmap, cropRect) =
      FishClassifierPreprocessor.createCrop(displayBitmap, detectionBox, mapper)
    val cropCompleteNs = SystemClock.elapsedRealtimeNanos().coerceAtLeast(cropStartNs)
    try {
      val preprocessStartNs = cropCompleteNs
      val prepared = FishClassifierPreprocessor.prepare(cropBitmap)
      val preprocessCompleteNs = SystemClock.elapsedRealtimeNanos().coerceAtLeast(preprocessStartNs)
      val output = Array(1) { FloatArray(15) }
      var inferenceStartNs = 0L
      try {
        inferenceMutex.withLock {
          check(!closeRequested.get()) { "FishSpeciesClassifier is closing or closed" }
          val activeInterpreter = interpreter ?: error("Classifier Interpreter is unavailable")
          validateActualTensors(activeInterpreter, info)
          inferenceStartNs = SystemClock.elapsedRealtimeNanos()
          runCatching { onInferenceStart(inferenceStartNs) }
          activeInterpreter.run(prepared.buffer, output)
        }
      } catch (cancelled: CancellationException) {
        throw cancelled
      }
      val inferenceEndNs = SystemClock.elapsedRealtimeNanos().coerceAtLeast(inferenceStartNs)
      val logits = output[0]
      check(logits.size == 15 && logits.all { it.isFinite() }) { "Classifier returned invalid logits" }
      val probabilities = softmax(logits)
      check(probabilities.all { it.isFinite() && it in 0f..1f })
      check(kotlin.math.abs(probabilities.sum() - 1f) <= 1e-5f) {
        "Classifier softmax does not sum to one"
      }
      val top3 = info.classes.map { label ->
        FishSpeciesCandidate(
          classIndex = label.classIndex,
          speciesKey = label.speciesKey,
          displayNameZh = label.displayNameZh,
          score = probabilities[label.classIndex],
        )
      }.sortedByDescending { it.score }.take(3)
      val first = top3.first()
      val second = top3[1]
      val status = when {
        first.score < SUCCESS_THRESHOLD -> FishClassificationStatus.UNKNOWN
        first.score - second.score < CONFIRM_MARGIN -> FishClassificationStatus.CONFIRM
        else -> FishClassificationStatus.SUCCESS
      }
      FishClassifierResult(
        status = status,
        modelVersion = info.modelId,
        modelSha256 = info.modelSha256,
        cropRect = cropRect,
        top1 = first,
        top3 = top3,
        logits = logits.toList(),
        probabilities = probabilities.toList(),
        latencyMs = (inferenceEndNs - inferenceStartNs) / 1_000_000L,
        cropStartNs = cropStartNs,
        cropCompleteNs = cropCompleteNs,
        preprocessCompleteNs = preprocessCompleteNs,
        inferenceStartNs = inferenceStartNs,
        inferenceEndNs = inferenceEndNs,
        preprocess = prepared.summary,
      ).also { result ->
        Log.i(
          TAG,
          "FISH_CLASSIFIER_INFERENCE_COMPLETE status=${result.status} " +
            "crop=${cropRect.left},${cropRect.top},${cropRect.right},${cropRect.bottom} " +
            "top1=${first.speciesKey}:${first.score} " +
            "top3=${top3.joinToString { it.speciesKey + ':' + it.score }} latencyMs=${result.latencyMs}",
        )
      }
    } finally {
      if (cropBitmap !== displayBitmap && !cropBitmap.isRecycled) cropBitmap.recycle()
    }
  }

  suspend fun closeAndAwait() = withContext(Dispatchers.IO) {
    if (closeRequested.compareAndSet(false, true)) {
      runtimeState = FishClassifierRuntimeState.CLOSING
    }
    initializationMutex.withLock {
      inferenceMutex.withLock {
        interpreter?.close()
        interpreter = null
        runtimeState = FishClassifierRuntimeState.CLOSED
      }
    }
  }

  private fun validateActualTensors(activeInterpreter: Interpreter, info: FishClassifierModelInfo) {
    check(activeInterpreter.inputTensorCount == 1 && activeInterpreter.outputTensorCount == 1) {
      "Classifier must expose exactly one input and one output"
    }
    val input = activeInterpreter.getInputTensor(0)
    val output = activeInterpreter.getOutputTensor(0)
    check(input.dataType() == DataType.FLOAT32 && input.shape().contentEquals(info.inputShape.toIntArray())) {
      "TFLite actual input mismatch: dtype=${input.dataType()} shape=${input.shape().contentToString()}"
    }
    check(output.dataType() == DataType.FLOAT32 && output.shape().contentEquals(info.outputShape.toIntArray())) {
      "TFLite actual output mismatch: dtype=${output.dataType()} shape=${output.shape().contentToString()}"
    }
  }

  private fun softmax(logits: FloatArray): FloatArray {
    val maxLogit = logits.maxOrNull() ?: error("Classifier returned no logits")
    val exps = DoubleArray(logits.size) { kotlin.math.exp((logits[it] - maxLogit).toDouble()) }
    val total = exps.sum()
    check(total.isFinite() && total > 0.0)
    return FloatArray(logits.size) { (exps[it] / total).toFloat() }
  }

  companion object {
    private const val TAG = "FishSpeciesClassifier"
    const val SUCCESS_THRESHOLD = 0.45f
    const val CONFIRM_MARGIN = 0.12f
  }
}
