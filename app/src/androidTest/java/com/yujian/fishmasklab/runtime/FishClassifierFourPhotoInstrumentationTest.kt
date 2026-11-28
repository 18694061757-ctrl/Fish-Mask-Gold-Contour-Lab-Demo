package com.yujian.fishmasklab.runtime

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.yujian.fishmasklab.app.LoadedFishPhoto
import com.yujian.fishmasklab.app.ExifPhotoLoader
import com.yujian.fishmasklab.domain.PipelineState
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Real Android ONNX YOLOX detection followed by official native TFLite inference. */
@RunWith(AndroidJUnit4::class)
class FishClassifierFourPhotoInstrumentationTest {
  private data class Fixture(val id: String, val filename: String, val sha256: String)

  @Test
  fun allFourFrozenPhotosRunRealYoloxAndOfficialTfliteClassifier() = runBlocking {
    val instrumentation = InstrumentationRegistry.getInstrumentation()
    val targetContext: Context = instrumentation.targetContext
    val fixtureContext = instrumentation.context
    val fixtures = listOf(
      Fixture("preset_fish", "preset_fish.jpg", "4f0bda4d423239352ccc6f453ec7c02349203929e9ffde15cb547c6572bb7933"),
      Fixture("preset_catfish", "preset_catfish.jpg", "386bb6ac75cade6043c7b2a3cb965d779c7ca96efe703db9d1120a097d8ed763"),
      Fixture("preset_snakehead", "preset_snakehead.jpg", "b24ab3a0841ed437369b5c893d1e08dab7d05fa3ca1f56333367a60ff99d2269"),
      Fixture("fish_crop", "fish_crop.jpg", "fb4470a4ec1e330c312adc7c13220b75e80a1891ce612dc424df553ad635cf6a"),
    )
    val results = JSONArray()
    var detectedCount = 0
    var classifiedCount = 0
    val reportFile = File(targetContext.filesDir, "fish_classifier_regression/four_photo_results.json")
    reportFile.parentFile?.mkdirs()
    val detector = YoloxFishDetector(targetContext)
    val classifier = FishSpeciesClassifier(targetContext)

    try {
      assertTrue("Real YOLOX session must load", detector.ensureLoaded())
      val modelInfos = coroutineScope {
        List(4) { async(Dispatchers.Default) { classifier.ensureReady() } }.awaitAll()
      }
      val modelInfo = modelInfos.first()
      assertTrue(modelInfos.all { it.modelSha256 == FishClassifierAssetAudit.MODEL_SHA256 })
      assertEquals(1, classifier.sessionCreateCount)
      assertEquals(15, modelInfo.classes.size)
      assertEquals(listOf(1, 3, 224, 224), modelInfo.inputShape)
      assertEquals(listOf(1, 15), modelInfo.outputShape)

      for (fixture in fixtures) {
        val record = JSONObject().put("fixtureId", fixture.id).put("filename", fixture.filename)
        var photo: LoadedFishPhoto? = null
        try {
          val fixtureBytes = fixtureContext.assets.open(fixture.filename).use { it.readBytes() }
          val fixtureSha = sha256(fixtureBytes)
          record.put("fixtureSha256", fixtureSha)
          check(fixtureSha == fixture.sha256) { "Frozen fixture SHA mismatch: ${fixture.id}=$fixtureSha" }
          val photoFile = File.createTempFile("fish_classifier_${fixture.id}_", ".jpg", targetContext.cacheDir)
          photoFile.writeBytes(fixtureBytes)
          val loadStartNs = SystemClock.elapsedRealtimeNanos()
          val loaded = ExifPhotoLoader.loadFromFileAndDeleteTemp(photoFile, loadStartNs)
          photo = loaded
          record.put("displayWidth", loaded.displayBitmap.width).put("displayHeight", loaded.displayBitmap.height)

          val detection = detector.detectDetailed(loaded.displayBitmap, loaded.mapper)
          record.put("yoloxDurationMs", detection.totalDurationMs)
          record.put("rawCandidateCount", detection.rawCandidateCount)
          record.put("postNmsCandidateCount", detection.postNmsCandidateCount)
          val fish = detection.detection
          if (fish == null) {
            record.put("status", "NO_DETECTION")
            results.put(record)
            Log.e(TAG, "FISH_CLASSIFIER_FIXTURE_RESULT ${record}")
            continue
          }
          detectedCount++
          record.put("detectionConfidence", fish.confidence)
            .put("detectionBox", JSONArray().put(fish.box.x1).put(fish.box.y1).put(fish.box.x2).put(fish.box.y2))

          val classifyStartNs = SystemClock.elapsedRealtimeNanos()
          val classified = classifier.classify(loaded.displayBitmap, fish.box, loaded.mapper)
          val elapsedMs = (SystemClock.elapsedRealtimeNanos() - classifyStartNs).coerceAtLeast(0L) / 1_000_000L
          assertEquals(FishClassifierAssetAudit.MODEL_SHA256, classified.modelSha256)
          assertEquals(15, classified.logits.size)
          assertEquals(15, classified.probabilities.size)
          assertEquals(3, classified.top3.size)
          assertTrue(classified.logits.all(Float::isFinite))
          assertTrue(classified.probabilities.all { it.isFinite() && it in 0f..1f })
          assertEquals(1f, classified.probabilities.sum(), 1e-5f)
          assertNotNull(classified.top1)
          assertTrue(classified.top3.all { it.displayNameZh.isNotBlank() })
          classifiedCount++
          record.put("status", classified.status.name)
            .put("crop", JSONArray().put(classified.cropRect.left).put(classified.cropRect.top)
              .put(classified.cropRect.right).put(classified.cropRect.bottom))
            .put("classifierDurationMs", classified.latencyMs)
            .put("endToEndClassifierMs", elapsedMs)
            .put("top1", candidateJson(classified.top3[0]))
            .put("top2", candidateJson(classified.top3[1]))
            .put("top3", candidateJson(classified.top3[2]))
            .put("logits", floatArrayJson(classified.logits))
            .put("probabilities", floatArrayJson(classified.probabilities))
            .put("displayBitmapAliveAfterInference", !loaded.displayBitmap.isRecycled)
          results.put(record)
          Log.i(TAG, "FISH_CLASSIFIER_FIXTURE_RESULT ${record}")
        } catch (failure: Throwable) {
          record.put("status", "ERROR")
            .put("error", failure.message ?: failure.javaClass.simpleName)
          results.put(record)
          Log.e(TAG, "FISH_CLASSIFIER_FIXTURE_RESULT ${record}", failure)
        } finally {
          photo?.let { loadedPhoto ->
            if (!loadedPhoto.displayBitmap.isRecycled) loadedPhoto.displayBitmap.recycle()
            if (loadedPhoto.workBitmap !== loadedPhoto.displayBitmap && !loadedPhoto.workBitmap.isRecycled) {
              loadedPhoto.workBitmap.recycle()
            }
          }
        }
      }
    } finally {
      reportFile.writeText(
        JSONObject().put("modelSha256", FishClassifierAssetAudit.MODEL_SHA256)
          .put("expectedFixtureCount", fixtures.size)
          .put("detectedCount", detectedCount)
          .put("classifiedCount", classifiedCount)
          .put("results", results)
          .toString(2),
      )
      runCatching { classifier.closeAndAwait() }
      detector.close()
    }

    assertEquals("Every frozen real photo must yield a real YOLOX box", fixtures.size, detectedCount)
    assertEquals("Every real YOLOX detection must be classified by TFLite", fixtures.size, classifiedCount)
  }

  @Test
  fun classifierInferenceStartsFromDetectionReadyBeforeSlimSamPreprocessing() = runBlocking {
    val instrumentation = InstrumentationRegistry.getInstrumentation()
    val targetContext = instrumentation.targetContext
    val fixtureBytes = instrumentation.context.assets.open("preset_fish.jpg").use { it.readBytes() }
    val expectedSha = "4f0bda4d423239352ccc6f453ec7c02349203929e9ffde15cb547c6572bb7933"
    assertEquals(expectedSha, sha256(fixtureBytes))
    val photoFile = File.createTempFile("fish_classifier_parallel_", ".jpg", targetContext.cacheDir)
    photoFile.writeBytes(fixtureBytes)
    val loaded: LoadedFishPhoto = ExifPhotoLoader.loadFromFileAndDeleteTemp(photoFile)
    val detector = YoloxFishDetector(targetContext)
    val segmenter = SlimSamSegmenter(targetContext)
    val coordinator = RecognitionPipelineCoordinator(detector, segmenter)
    val classifier = FishSpeciesClassifier(targetContext)
    val generationId = 77_021L
    val detectionCallbackNs = AtomicLong(0L)
    val samPreprocessNs = CompletableDeferred<Long>()
    val classifierResult = CompletableDeferred<FishClassifierResult>()
    val classifierScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    var classifierJob: Job? = null
    val eventCollector = launch {
      coordinator.events.collect { event ->
        if (event is PipelineProgressEvent.StateChanged &&
          event.photoGenerationId == generationId &&
          event.state == PipelineState.SAM_PREPROCESSING &&
          !samPreprocessNs.isCompleted
        ) {
          samPreprocessNs.complete(SystemClock.elapsedRealtimeNanos())
        }
      }
    }

    try {
      assertTrue(detector.ensureLoaded())
      classifier.ensureReady()
      val taskId = coordinator.startRecognition(
        photoGenerationId = generationId,
        workBitmap = loaded.workBitmap,
        samBitmap = loaded.displayBitmap,
        mapper = loaded.mapper,
        onDetectionReady = { _, _, detection ->
          detectionCallbackNs.set(SystemClock.elapsedRealtimeNanos())
          classifierJob = classifierScope.launch {
            runCatching {
              classifier.classify(loaded.displayBitmap, detection.box, loaded.mapper)
            }.onSuccess { classifierResult.complete(it) }
              .onFailure { classifierResult.completeExceptionally(it) }
          }
        },
      )
      assertTrue("Recognition task should be accepted", taskId > 0L)
      val realClassifierResult = withTimeout(45_000L) { classifierResult.await() }
      val realSamPreprocessNs = withTimeout(90_000L) { samPreprocessNs.await() }
      assertTrue("Detection Ready callback must run before SlimSAM preprocess", detectionCallbackNs.get() in 1L until realSamPreprocessNs)
      assertTrue(
        "TFLite inference must begin before SlimSAM preprocessing starts",
        realClassifierResult.inferenceStartNs < realSamPreprocessNs,
      )
      assertEquals(15, realClassifierResult.logits.size)
      Log.i(
        TAG,
        "FISH_CLASSIFIER_PARALLEL_TIMELINE callbackNs=${detectionCallbackNs.get()} " +
          "classifierInferenceStartNs=${realClassifierResult.inferenceStartNs} " +
          "classifierInferenceEndNs=${realClassifierResult.inferenceEndNs} " +
          "slimSamPreprocessNs=$realSamPreprocessNs",
      )
    } finally {
      eventCollector.cancel()
      classifierJob?.cancelAndJoin()
      classifierScope.coroutineContext[Job]?.cancel()
      runCatching { coordinator.shutdown() }
      runCatching { classifier.closeAndAwait() }
      if (!loaded.displayBitmap.isRecycled) loaded.displayBitmap.recycle()
      if (loaded.workBitmap !== loaded.displayBitmap && !loaded.workBitmap.isRecycled) loaded.workBitmap.recycle()
    }
  }

  private fun candidateJson(candidate: FishSpeciesCandidate) = JSONObject()
    .put("classIndex", candidate.classIndex)
    .put("speciesKey", candidate.speciesKey)
    .put("displayNameZh", candidate.displayNameZh)
    .put("score", candidate.score)

  private fun floatArrayJson(values: List<Float>) = JSONArray().apply {
    values.forEach { put(it.toDouble()) }
  }

  private fun sha256(bytes: ByteArray): String = MessageDigest.getInstance("SHA-256")
    .digest(bytes)
    .joinToString("") { "%02x".format(it) }

  companion object {
    private const val TAG = "FishClassifierFourPhoto"
  }
}
