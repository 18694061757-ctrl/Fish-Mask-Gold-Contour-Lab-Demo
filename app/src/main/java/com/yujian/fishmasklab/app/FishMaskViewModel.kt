package com.yujian.fishmasklab.app

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import android.os.SystemClock
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.yujian.fishmasklab.domain.ContourData
import com.yujian.fishmasklab.domain.ContourPoint
import com.yujian.fishmasklab.domain.FishDetection
import com.yujian.fishmasklab.domain.FrozenContourConfig
import com.yujian.fishmasklab.domain.FrozenEffect02Config
import com.yujian.fishmasklab.domain.ImageCoordinateMapper
import com.yujian.fishmasklab.domain.MaskQualityGate
import com.yujian.fishmasklab.domain.PipelineState
import com.yujian.fishmasklab.domain.RecognitionErrorReason
import com.yujian.fishmasklab.runtime.PipelineProgressEvent
import com.yujian.fishmasklab.runtime.FishClassifierAssetAudit
import com.yujian.fishmasklab.runtime.FishClassifierCacheIdentity
import com.yujian.fishmasklab.runtime.FishClassifierPreprocessor
import com.yujian.fishmasklab.runtime.FishClassifierResult
import com.yujian.fishmasklab.runtime.FishClassifierTrace
import com.yujian.fishmasklab.runtime.FishClassificationStatus
import com.yujian.fishmasklab.runtime.FishSpeciesClassifier
import com.yujian.fishmasklab.runtime.StageOutcome
import com.yujian.fishmasklab.runtime.RecognitionPipelineCoordinator
import com.yujian.fishmasklab.runtime.RecognitionPerformanceRecorder
import com.yujian.fishmasklab.runtime.RuntimeDiagnosticsStore
import com.yujian.fishmasklab.runtime.RuntimeStageSpan
import com.yujian.fishmasklab.runtime.RuntimeTelemetry
import com.yujian.fishmasklab.runtime.ShutdownPhase
import com.yujian.fishmasklab.runtime.SlimSamSegmenter
import com.yujian.fishmasklab.runtime.YoloxFishDetector
import com.yujian.fishmasklab.integration.orb.task.DisplayBitmapLeaseRegistry
import com.yujian.fishmasklab.integration.orb.task.DisplayBitmapUploadLease
import com.yujian.fishmasklab.integration.orb.task.PhotoTextureUploadReceipt
import com.yujian.fishmasklab.integration.orb.task.PhotoTextureUploadRequest
import java.io.File
import java.util.Collections
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

data class FishMaskUiState(
  val pipelineState: PipelineState = PipelineState.EMPTY,
  val photoGenerationId: Long = 0L,
  val displayBitmap: Bitmap? = null,
  val uploadedPhotoGenerationId: Long? = null,
  val coordinateMapper: ImageCoordinateMapper? = null,
  val contourData: ContourData? = null,
  val errorReason: RecognitionErrorReason? = null,
  val diagnosticDetail: String? = null,
  val replayToken: Int = 0,
  val isCameraOpen: Boolean = false,
  val isSourceSheetVisible: Boolean = false,
  val cameraPermissionDenied: Boolean = false,
  val contourConfig: FrozenContourConfig = FrozenContourConfig(),
  val effect02Config: FrozenEffect02Config = FrozenEffect02Config(),
  val diagnosticExportMessage: String? = null,
  val classifierStatus: FishClassificationStatus = FishClassificationStatus.IDLE,
  val classifierResult: FishClassifierResult? = null,
  val contourIdentity: String? = null,
  val contourStableRevealKey: String? = null,
  val fishBranchArrivalIdentity: String? = null,
) {
  val isProcessing: Boolean
    get() = pipelineState == PipelineState.PHOTO_SELECTED ||
      pipelineState == PipelineState.MODEL_LOADING ||
      pipelineState == PipelineState.DETECTING ||
      pipelineState == PipelineState.YOLOX_RESULT_VALIDATION ||
      pipelineState == PipelineState.SAM_PREPROCESSING ||
      pipelineState == PipelineState.SAM_ENCODER ||
      pipelineState == PipelineState.PROMPT_BUILDING ||
      pipelineState == PipelineState.SAM_DECODER ||
      pipelineState == PipelineState.MASK_POSTPROCESSING ||
      pipelineState == PipelineState.MASK_CANDIDATE_RANKING ||
      pipelineState == PipelineState.MASK_QUALITY_GATE ||
      pipelineState == PipelineState.BUILDING_CONTOUR

  val isResultVisible: Boolean
    get() = pipelineState == PipelineState.PLAYING || pipelineState == PipelineState.RESULT
}

class FishMaskViewModel internal constructor(
  application: Application,
  internal val yoloxDetector: YoloxFishDetector,
  internal val slimSamSegmenter: SlimSamSegmenter,
  internal val coordinator: RecognitionPipelineCoordinator = RecognitionPipelineCoordinator(
    yoloxDetector,
    slimSamSegmenter,
    performanceRecorder = RecognitionPerformanceRecorder(
      application,
      RuntimeDiagnosticsStore(application.applicationContext),
    ),
  ),
  internal val speciesClassifier: FishSpeciesClassifier = FishSpeciesClassifier(application.applicationContext),
) : AndroidViewModel(application) {

  constructor(application: Application) : this(
    application = application,
    yoloxDetector = YoloxFishDetector(application.applicationContext),
    slimSamSegmenter = SlimSamSegmenter(application.applicationContext),
  )

  private val _uiState = MutableStateFlow(FishMaskUiState())
  val uiState: StateFlow<FishMaskUiState> = _uiState.asStateFlow()

  private val cleanupScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private val pendingCleanupJobs = Collections.synchronizedList(mutableListOf<Job>())
  private val shutdownLock = Any()
  private val firstFramePresented = AtomicBoolean(false)
  private val processObservationNs = SystemClock.elapsedRealtimeNanos()
  private var shutdownJob: Job? = null

  private val photoGenerationCounter = AtomicLong(0L)
  private val displayBitmapLeases = DisplayBitmapLeaseRegistry()
  private var workBitmap: Bitmap? = null
  @Volatile
  private var currentDetection: FishDetection? = null
  private var activeTaskId: Long = 0L
  private var loadJob: Job? = null
  @Volatile
  private var classifierJob: Job? = null
  @Volatile
  private var classifierWarmupJob: Job? = null
  @Volatile
  private var currentClassifierIdentity: FishClassifierCacheIdentity? = null
  @Volatile
  private var cachedClassifierIdentity: FishClassifierCacheIdentity? = null
  @Volatile
  private var cachedClassifierResult: FishClassifierResult? = null
  @Volatile
  private var cachedClassifierStatus: FishClassificationStatus? = null
  private val classifierTrace = FishClassifierTrace()
  private val speciesRevealRecordedKeys = Collections.synchronizedSet(mutableSetOf<String>())
  private var latestShaderFps: Float? = null

  internal val performanceRecorder: RecognitionPerformanceRecorder?
    get() = coordinator.performanceRecorder

  private val diagnosticsStore: RuntimeDiagnosticsStore by lazy {
    performanceRecorder?.store ?: RuntimeDiagnosticsStore(getApplication<Application>().applicationContext)
  }

  init {
    performanceRecorder?.recordWarmupStageDuration(
      "APP_PROCESS_START",
      processObservationNs,
      processObservationNs,
      metrics = mapOf("capturePoint" to "viewmodel_initialized"),
    )

    viewModelScope.launch {
      coordinator.events.collect { event ->
        if (
          event is PipelineProgressEvent.StateChanged &&
          event.taskId == activeTaskId &&
          event.photoGenerationId == _uiState.value.photoGenerationId
        ) {
          if (event.detection != null) {
            currentDetection = event.detection
          }
          _uiState.update { curr ->
            val contourIdentity = when {
              event.state == PipelineState.ERROR -> null
              event.contourData != null -> "${event.photoGenerationId}:${event.taskId}"
              else -> curr.contourIdentity
            }
            curr.copy(
              pipelineState = event.state,
              contourData = if (event.state == PipelineState.ERROR) null else event.contourData ?: curr.contourData,
              contourIdentity = contourIdentity,
              fishBranchArrivalIdentity = if (
                event.state == PipelineState.ERROR ||
                (event.contourData != null && contourIdentity != curr.contourIdentity)
              ) null else curr.fishBranchArrivalIdentity,
              contourStableRevealKey = if (
                event.state == PipelineState.ERROR ||
                (event.contourData != null && contourIdentity != curr.contourIdentity)
              ) null else curr.contourStableRevealKey,
              errorReason = event.errorReason,
              diagnosticDetail = event.diagnosticMessage,
            )
          }
        }
      }
    }
  }

  /** Called after Compose has presented the first home frame. */
  fun onFirstFramePresented() {
    if (!firstFramePresented.compareAndSet(false, true)) return
    val firstFrameNs = SystemClock.elapsedRealtimeNanos()
    performanceRecorder?.recordWarmupStageDuration(
      "FIRST_FRAME_PRESENTED",
      processObservationNs,
      firstFrameNs,
      metrics = mapOf("durationBasis" to "from_viewmodel_initialization_observation"),
    )
    performanceRecorder?.captureResourceSample("first_frame_presented", 0L, 0L)
    coordinator.warmupInBackground()
    classifierTrace.record(
      name = "FISH_CLASSIFIER_MODEL_AUDIT_START",
      status = speciesClassifier.runtimeState.name,
    )
    classifierWarmupJob = viewModelScope.launch(Dispatchers.IO) {
      val startedNs = SystemClock.elapsedRealtimeNanos()
      try {
        val info = speciesClassifier.ensureReady()
        val readyNs = SystemClock.elapsedRealtimeNanos().coerceAtLeast(startedNs)
        classifierTrace.record(
          name = "FISH_CLASSIFIER_MODEL_AUDIT_PASS",
          timestampMonoNs = readyNs,
          status = "PASS",
          metrics = mapOf(
            "releaseId" to info.releaseId,
            "classCount" to info.classes.size,
            "inputShape" to info.inputShape.toString(),
            "outputShape" to info.outputShape.toString(),
            "inputDtype" to info.inputDtype,
          ),
        )
        classifierTrace.record(
          name = "FISH_CLASSIFIER_MODEL_READY",
          timestampMonoNs = readyNs,
          status = speciesClassifier.runtimeState.name,
          metrics = mapOf(
            "sessionCreateCount" to speciesClassifier.sessionCreateCount,
            "threads" to 1,
            "smokeTest" to "PASS",
            "warmupMs" to (speciesClassifier.warmupDurationMs ?: 0.0),
          ),
        )
      } catch (cancelled: CancellationException) {
        throw cancelled
      } catch (error: Throwable) {
        classifierTrace.record(
          name = "FISH_CLASSIFIER_ERROR",
          timestampMonoNs = SystemClock.elapsedRealtimeNanos(),
          status = speciesClassifier.runtimeState.name,
          metrics = mapOf("stage" to "STARTUP_WARMUP", "reason" to (error.message ?: error.javaClass.simpleName)),
        )
      }
    }
  }

  fun openSourceSheet() {
    _uiState.update { it.copy(isSourceSheetVisible = true) }
  }

  fun dismissSourceSheet() {
    _uiState.update { it.copy(isSourceSheetVisible = false) }
  }

  fun openCamera() {
    _uiState.update {
      it.copy(
        isCameraOpen = true,
        isSourceSheetVisible = false,
        cameraPermissionDenied = false,
      )
    }
  }

  fun closeCamera() {
    _uiState.update { it.copy(isCameraOpen = false) }
  }

  fun onCameraPermissionDenied() {
    _uiState.update { it.copy(cameraPermissionDenied = true, isCameraOpen = false) }
  }

  fun dismissPermissionNotice() {
    _uiState.update { it.copy(cameraPermissionDenied = false) }
  }

  fun onPhotoPicked(uri: Uri) {
    val pickerReturnNs = SystemClock.elapsedRealtimeNanos()
    loadAndRecognize(pickerReturnNs) {
      ExifPhotoLoader.loadFromUri(getApplication(), uri, pickerReturnNs = pickerReturnNs)
    }
  }

  fun onPhotoCaptured(file: File) {
    _uiState.update { it.copy(isCameraOpen = false) }
    val captureReturnNs = SystemClock.elapsedRealtimeNanos()
    loadAndRecognize(captureReturnNs) {
      ExifPhotoLoader.loadFromFileAndDeleteTemp(file, captureReturnNs = captureReturnNs)
    }
  }

  internal fun loadPhotoWithLoaderForTest(loader: suspend () -> LoadedFishPhoto) {
    loadAndRecognize(SystemClock.elapsedRealtimeNanos(), loader)
  }

  private fun loadAndRecognize(
    photoPickStartNs: Long,
    loader: suspend () -> LoadedFishPhoto,
  ) {
    if (coordinator.isShutdownRequested()) return
    coordinator.recordAnimationCompletion(activeTaskId, latestShaderFps)
    val generationId = photoGenerationCounter.incrementAndGet()
    val prevJob = coordinator.cancelCurrentTask()
    val prevLoadJob = loadJob
    prevLoadJob?.cancel()
    val prevClassifierJob = classifierJob
    prevClassifierJob?.cancel()
    classifierJob = null
    currentClassifierIdentity = null
    cachedClassifierIdentity = null
    cachedClassifierResult = null
    cachedClassifierStatus = null
    speciesRevealRecordedKeys.clear()
    currentDetection = null

    val oldGenerationId = _uiState.value.photoGenerationId
    val oldWork = workBitmap
    workBitmap = null

    _uiState.update {
      it.copy(
        pipelineState = PipelineState.PHOTO_SELECTED,
        photoGenerationId = generationId,
        displayBitmap = null,
        uploadedPhotoGenerationId = null,
        coordinateMapper = null,
        contourData = null,
        contourIdentity = null,
        contourStableRevealKey = null,
        fishBranchArrivalIdentity = null,
        classifierStatus = FishClassificationStatus.IDLE,
        classifierResult = null,
        errorReason = null,
        diagnosticDetail = null,
        isSourceSheetVisible = false,
        cameraPermissionDenied = false,
      )
    }

    loadJob = viewModelScope.launch {
      // Wait for any cancelled load or native ORT job to finish before releasing cached embeddings & Bitmaps
      runCatching { prevLoadJob?.join() }
      runCatching { prevClassifierJob?.join() }
      runCatching { prevJob?.join() }
      slimSamSegmenter.clearPhotoEmbeddingCache()
      displayBitmapLeases.requestOwnerRelease(oldGenerationId)
      recycleSafely(oldWork)

      ensureActive()
      if (photoGenerationCounter.get() != generationId || coordinator.isShutdownRequested()) {
        return@launch
      }

      try {
        val loaded = loader()
        if (!isActive || photoGenerationCounter.get() != generationId || coordinator.isShutdownRequested()) {
          recycleSafely(loaded.displayBitmap, loaded.workBitmap)
          return@launch
        }
        displayBitmapLeases.registerOwner(generationId, loaded.displayBitmap)
        workBitmap = loaded.workBitmap
        _uiState.update {
          it.copy(
            pipelineState = PipelineState.PHOTO_SELECTED,
            photoGenerationId = generationId,
            displayBitmap = loaded.displayBitmap,
            uploadedPhotoGenerationId = null,
            coordinateMapper = loaded.mapper,
            contourData = null,
            errorReason = null,
            diagnosticDetail = null,
            replayToken = it.replayToken + 1,
          )
        }
        val startedTaskId = coordinator.startRecognition(
          photoGenerationId = generationId,
          workBitmap = loaded.workBitmap,
          samBitmap = loaded.displayBitmap,
          mapper = loaded.mapper,
          tapPoint = null,
          existingDetection = null,
          photoPickStartNs = photoPickStartNs,
          photoLoadStageSpans = loaded.telemetry?.stages.orEmpty().map { stage ->
            RuntimeStageSpan(
              stageName = stage.stageName,
              startNs = stage.startNs,
              endNs = stage.endNs,
              metrics = mapOf("durationMs" to stage.durationMs),
            )
          },
          onDetectionReady = { callbackTaskId, callbackGenerationId, detection ->
            scheduleSpeciesClassification(callbackTaskId, callbackGenerationId, detection)
          },
        )
        if (startedTaskId < 0L) {
          workBitmap = null
          displayBitmapLeases.requestOwnerRelease(generationId)
          _uiState.update { curr -> curr.copy(displayBitmap = null, coordinateMapper = null, uploadedPhotoGenerationId = null) }
          recycleSafely(loaded.workBitmap)
          return@launch
        }
        activeTaskId = startedTaskId
      } catch (e: Exception) {
        recycleSafely(workBitmap)
        workBitmap = null
        if (isActive && photoGenerationCounter.get() == generationId && !coordinator.isShutdownRequested()) {
          _uiState.update {
            it.copy(
              pipelineState = PipelineState.ERROR,
              errorReason = RecognitionErrorReason.RECOGNITION_INCOMPLETE,
              diagnosticDetail = e.message,
            )
          }
        }
      }
    }
  }

  /** Acquires the current EXIF-corrected display Bitmap for one GL upload attempt. */
  fun createPhotoTextureUploadRequest(
    photoGenerationId: Long,
    layoutRevision: Long,
  ): PhotoTextureUploadRequest? {
    val current = _uiState.value
    if (current.photoGenerationId != photoGenerationId) return null
    val mapper = current.coordinateMapper ?: return null
    val bitmap = current.displayBitmap ?: return null
    val lease: DisplayBitmapUploadLease = displayBitmapLeases.acquire(photoGenerationId) ?: return null
    if (lease.bitmap !== bitmap || bitmap.isRecycled) {
      lease.close()
      return null
    }
    return PhotoTextureUploadRequest(
      photoGenerationId = photoGenerationId,
      lease = lease,
      coordinateMapper = mapper,
      originalWidth = mapper.origWidth,
      originalHeight = mapper.origHeight,
      layoutRevision = layoutRevision,
      requestTimestampNs = SystemClock.elapsedRealtimeNanos(),
    )
  }

  fun currentPhotoGenerationId(): Long = _uiState.value.photoGenerationId

  fun onPhotoTextureUploadReceipt(receipt: PhotoTextureUploadReceipt) {
    _uiState.update { current ->
      if (current.photoGenerationId != receipt.photoGenerationId) current
      else current.copy(uploadedPhotoGenerationId = receipt.photoGenerationId.takeIf { receipt.success })
    }
  }

  fun onFishEnergyArrived(photoGenerationId: Long, contourIdentity: String, timestampNs: Long) {
    if (timestampNs <= 0L || contourIdentity.isBlank()) return
    _uiState.update { current ->
      if (current.photoGenerationId != photoGenerationId || current.contourIdentity != contourIdentity || current.contourData == null) {
        current
      } else {
        current.copy(fishBranchArrivalIdentity = contourIdentity)
      }
    }
  }

  private fun scheduleSpeciesClassification(
    taskId: Long,
    photoGenerationId: Long,
    detection: FishDetection,
  ) {
    currentDetection = detection
    val state = _uiState.value
    if (state.photoGenerationId != photoGenerationId) return
    val displayBitmap = state.displayBitmap ?: return
    val mapper = state.coordinateMapper ?: return
    if (displayBitmap.isRecycled ||
      displayBitmap.width != mapper.origWidth ||
      displayBitmap.height != mapper.origHeight
    ) {
      markClassifierError(
        taskId,
        photoGenerationId,
        null,
        "displayBitmap dimensions do not match detector coordinate mapper",
      )
      return
    }

    val cropRect = runCatching {
      FishClassifierPreprocessor.cropRect(detection.box, displayBitmap.width, displayBitmap.height)
    }.getOrElse { failure ->
      markClassifierError(taskId, photoGenerationId, null, failure.message ?: "invalid detection crop")
      return
    }
    val identity = FishClassifierCacheIdentity(
      photoGenerationId = photoGenerationId,
      cropRect = cropRect,
      displayBitmapWidth = displayBitmap.width,
      displayBitmapHeight = displayBitmap.height,
      modelVersion = FishClassifierAssetAudit.MODEL_ID,
      modelSha256 = FishClassifierAssetAudit.MODEL_SHA256,
    )

    classifierTrace.record(
      name = "FISH_CLASSIFIER_DETECTION_READY",
      taskId = taskId,
      photoGenerationId = photoGenerationId,
      cropIdentity = identity.stableKey,
      status = "READY",
      metrics = mapOf(
        "classifierDetectionReadyHandlerNs" to SystemClock.elapsedRealtimeNanos(),
        "cropLeft" to cropRect.left,
        "cropTop" to cropRect.top,
        "cropRight" to cropRect.right,
        "cropBottom" to cropRect.bottom,
        "cropWidth" to cropRect.width,
        "cropHeight" to cropRect.height,
      ),
    )

    if (cachedClassifierIdentity == identity && cachedClassifierStatus != null) {
      _uiState.update { current ->
        if (current.photoGenerationId == photoGenerationId) {
          current.copy(
            classifierStatus = cachedClassifierStatus ?: FishClassificationStatus.ERROR,
            classifierResult = cachedClassifierResult,
          )
        } else current
      }
      recordSpeciesRevealIfReady()
      classifierTrace.record(
        name = "FISH_CLASSIFIER_RESULT_CACHED",
        taskId = taskId,
        photoGenerationId = photoGenerationId,
        cropIdentity = identity.stableKey,
        status = cachedClassifierStatus?.name ?: "ERROR",
        metrics = mapOf("cacheHit" to true),
      )
      return
    }
    if (currentClassifierIdentity == identity && classifierJob?.isActive == true) return

    classifierJob?.cancel()
    currentClassifierIdentity = identity
    val scheduledNs = SystemClock.elapsedRealtimeNanos()
    _uiState.update { current ->
      if (current.photoGenerationId == photoGenerationId) {
        current.copy(
          classifierStatus = FishClassificationStatus.WAITING_MODEL,
          classifierResult = null,
        )
      } else current
    }
    classifierTrace.record(
      name = "FISH_CLASSIFIER_JOB_SCHEDULED",
      taskId = taskId,
      photoGenerationId = photoGenerationId,
      cropIdentity = identity.stableKey,
      status = "WAITING_MODEL",
      timestampMonoNs = scheduledNs,
      metrics = mapOf(
        "classifierJobScheduledNs" to scheduledNs,
        "displayBitmapWidth" to displayBitmap.width,
        "displayBitmapHeight" to displayBitmap.height,
      ),
    )
    coordinator.recordClassifierStageSpan(
      taskId,
      "classifier_job_scheduled",
      scheduledNs,
      scheduledNs,
      metrics = mapOf("cropIdentity" to identity.stableKey, "status" to "WAITING_MODEL"),
    )

    classifierJob = viewModelScope.launch(Dispatchers.Default) {
      val waitStartNs = SystemClock.elapsedRealtimeNanos()
      classifierTrace.record(
        name = "FISH_CLASSIFIER_MODEL_WAIT_START",
        taskId = taskId,
        photoGenerationId = photoGenerationId,
        cropIdentity = identity.stableKey,
        status = speciesClassifier.runtimeState.name,
        timestampMonoNs = waitStartNs,
      )
      try {
        val info = speciesClassifier.ensureReady()
        val waitEndNs = SystemClock.elapsedRealtimeNanos().coerceAtLeast(waitStartNs)
        coordinator.recordClassifierStageSpan(
          taskId,
          "classifier_model_wait",
          waitStartNs,
          waitEndNs,
          metrics = mapOf("ready" to true, "modelVersion" to info.modelId, "modelSha256" to info.modelSha256),
        )
        ensureActive()
        if (!isClassifierIdentityCurrent(identity, displayBitmap)) return@launch
        _uiState.update { current ->
          if (current.photoGenerationId == photoGenerationId) {
            current.copy(classifierStatus = FishClassificationStatus.CLASSIFYING)
          } else current
        }
        recordSpeciesRevealIfReady()
        classifierTrace.record(
          name = "FISH_CLASSIFIER_MODEL_WAIT_COMPLETE",
          taskId = taskId,
          photoGenerationId = photoGenerationId,
          cropIdentity = identity.stableKey,
          status = speciesClassifier.runtimeState.name,
          timestampMonoNs = waitEndNs,
          metrics = mapOf("modelWaitMs" to (waitEndNs - waitStartNs) / 1_000_000.0),
        )
        val classifyStartNs = SystemClock.elapsedRealtimeNanos()
        classifierTrace.record(
          name = "FISH_CLASSIFIER_CROP_START",
          taskId = taskId,
          photoGenerationId = photoGenerationId,
          cropIdentity = identity.stableKey,
          status = "STARTED",
          timestampMonoNs = classifyStartNs,
          metrics = mapOf(
            "cropLeft" to cropRect.left,
            "cropTop" to cropRect.top,
            "cropRight" to cropRect.right,
            "cropBottom" to cropRect.bottom,
          ),
        )
        val result = speciesClassifier.classify(
          displayBitmap = displayBitmap,
          detectionBox = detection.box,
          mapper = mapper,
          onInferenceStart = { inferenceStartNs ->
            classifierTrace.record(
              name = "FISH_CLASSIFIER_INFERENCE_START",
              taskId = taskId,
              photoGenerationId = photoGenerationId,
              cropIdentity = identity.stableKey,
              status = "STARTED",
              timestampMonoNs = inferenceStartNs,
              metrics = mapOf("threads" to 1, "inputShape" to "[1,3,224,224]"),
            )
          },
        )
        ensureActive()
        if (!isClassifierIdentityCurrent(identity, displayBitmap)) return@launch

        coordinator.recordClassifierStageSpan(
          taskId,
          "classifier_crop",
          result.cropStartNs,
          result.cropCompleteNs,
          metrics = mapOf(
            "left" to result.cropRect.left,
            "top" to result.cropRect.top,
            "right" to result.cropRect.right,
            "bottom" to result.cropRect.bottom,
            "width" to result.cropRect.width,
            "height" to result.cropRect.height,
          ),
        )
        coordinator.recordClassifierStageSpan(
          taskId,
          "classifier_preprocess",
          result.cropCompleteNs,
          result.preprocessCompleteNs,
          metrics = mapOf(
            "scale" to result.preprocess.scale,
            "drawWidth" to result.preprocess.drawWidth,
            "drawHeight" to result.preprocess.drawHeight,
            "padLeft" to result.preprocess.padLeft,
            "padTop" to result.preprocess.padTop,
            "inputShape" to result.preprocess.inputShape.toString(),
            "tensorLayout" to result.preprocess.tensorLayout,
            "tensorElements" to (224 * 224 * 3),
          ),
        )
        coordinator.recordClassifierStageSpan(
          taskId,
          "classifier_inference",
          result.inferenceStartNs,
          result.inferenceEndNs,
          metrics = mapOf(
            "latencyMs" to result.latencyMs,
            "top1" to (result.top1?.speciesKey ?: "NONE"),
            "top1Score" to (result.top1?.score ?: 0f),
            "top2" to (result.top3.getOrNull(1)?.speciesKey ?: "NONE"),
            "top3" to result.top3.joinToString { it.speciesKey + ":" + it.score },
            "status" to result.status.name,
          ),
        )

        cachedClassifierIdentity = identity
        cachedClassifierResult = result
        cachedClassifierStatus = result.status
        _uiState.update { current ->
          if (current.photoGenerationId == photoGenerationId) {
            current.copy(
              classifierStatus = result.status,
              classifierResult = result,
            )
          } else current
        }
        recordSpeciesRevealIfReady()
        classifierTrace.record(
          name = "FISH_CLASSIFIER_CROP_COMPLETE",
          taskId = taskId,
          photoGenerationId = photoGenerationId,
          cropIdentity = identity.stableKey,
          status = "PASS",
          timestampMonoNs = result.cropCompleteNs,
          metrics = mapOf("cropWidth" to cropRect.width, "cropHeight" to cropRect.height),
        )
        classifierTrace.record(
          name = "FISH_CLASSIFIER_PREPROCESS_COMPLETE",
          taskId = taskId,
          photoGenerationId = photoGenerationId,
          cropIdentity = identity.stableKey,
          status = result.preprocess.tensorLayout,
          timestampMonoNs = result.preprocessCompleteNs,
          metrics = mapOf(
            "scale" to result.preprocess.scale,
            "drawWidth" to result.preprocess.drawWidth,
            "drawHeight" to result.preprocess.drawHeight,
            "padLeft" to result.preprocess.padLeft,
            "padTop" to result.preprocess.padTop,
            "inputShape" to result.preprocess.inputShape.toString(),
          ),
        )
        classifierTrace.record(
          name = "FISH_CLASSIFIER_INFERENCE_COMPLETE",
          taskId = taskId,
          photoGenerationId = photoGenerationId,
          cropIdentity = identity.stableKey,
          status = result.status.name,
          timestampMonoNs = result.inferenceEndNs,
          metrics = mapOf(
            "inferenceStartNs" to result.inferenceStartNs,
            "inferenceEndNs" to result.inferenceEndNs,
            "classifierLatencyMs" to result.latencyMs,
            "top1" to (result.top1?.speciesKey ?: "NONE"),
            "top2" to (result.top3.getOrNull(1)?.speciesKey ?: "NONE"),
            "top3" to result.top3.joinToString { it.speciesKey + ":" + it.score },
          ),
        )
        classifierTrace.record(
          name = "FISH_CLASSIFIER_RESULT_CACHED",
          taskId = taskId,
          photoGenerationId = photoGenerationId,
          cropIdentity = identity.stableKey,
          status = result.status.name,
          metrics = mapOf("cacheHit" to false),
        )
      } catch (cancelled: CancellationException) {
        classifierTrace.record(
          name = "FISH_CLASSIFIER_CANCELLED",
          taskId = taskId,
          photoGenerationId = photoGenerationId,
          cropIdentity = identity.stableKey,
          status = "CANCELLED",
        )
        throw cancelled
      } catch (failure: Throwable) {
        if (isClassifierIdentityCurrent(identity, displayBitmap)) {
          cachedClassifierIdentity = identity
          cachedClassifierResult = null
          cachedClassifierStatus = FishClassificationStatus.ERROR
          _uiState.update { current ->
            if (current.photoGenerationId == photoGenerationId) {
              current.copy(classifierStatus = FishClassificationStatus.ERROR, classifierResult = null)
            } else current
          }
          recordSpeciesRevealIfReady()
        }
        val failedNs = SystemClock.elapsedRealtimeNanos()
        classifierTrace.record(
          name = "FISH_CLASSIFIER_ERROR",
          taskId = taskId,
          photoGenerationId = photoGenerationId,
          cropIdentity = identity.stableKey,
          status = "ERROR",
          timestampMonoNs = failedNs,
          metrics = mapOf("reason" to (failure.message ?: failure.javaClass.simpleName)),
        )
        coordinator.recordClassifierStageSpan(
          taskId,
          "classifier_inference",
          waitStartNs,
          failedNs,
          status = StageOutcome.FAILED,
          errorCode = failure.message ?: failure.javaClass.simpleName,
        )
      }
    }
  }

  private fun isClassifierIdentityCurrent(
    identity: FishClassifierCacheIdentity,
    displayBitmap: Bitmap,
  ): Boolean {
    val current = _uiState.value
    return currentClassifierIdentity == identity &&
      current.photoGenerationId == identity.photoGenerationId &&
      current.displayBitmap === displayBitmap &&
      !displayBitmap.isRecycled
  }

  private fun markClassifierError(
    taskId: Long,
    photoGenerationId: Long,
    cropIdentity: String?,
    detail: String,
  ) {
    if (_uiState.value.photoGenerationId == photoGenerationId) {
      _uiState.update {
        if (it.photoGenerationId == photoGenerationId) {
          it.copy(classifierStatus = FishClassificationStatus.ERROR, classifierResult = null)
        } else it
      }
    }
    classifierTrace.record(
      name = "FISH_CLASSIFIER_ERROR",
      taskId = taskId,
      photoGenerationId = photoGenerationId,
      cropIdentity = cropIdentity,
      status = "ERROR",
      metrics = mapOf("reason" to detail),
    )
  }

  /**
   * Handles user tap on the photo in RESULT/PLAYING state.
   * Ignores taps outside the fitted photo rect (blank margins) or outside the fish focus region,
   * and reuses the cached Encoder embedding + current FishDetection without re-running YOLOX/Encoder.
   */
  fun onTapViewport(tapX: Float, tapY: Float, viewportWidth: Float, viewportHeight: Float) {
    if (coordinator.isShutdownRequested()) return
    val state = _uiState.value
    if (!state.isResultVisible) return
    val mapper = state.coordinateMapper ?: return
    val display = state.displayBitmap ?: return
    val work = workBitmap ?: return
    if (display.isRecycled || work.isRecycled) return

    val origPoint: ContourPoint =
      mapper.viewportTapToOriginalPixel(tapX, tapY, viewportWidth, viewportHeight) ?: return

    val detection = currentDetection
    if (!MaskQualityGate.isTapWithinFishFocusRegion(origPoint, detection, mapper.origWidth, mapper.origHeight)) {
      return
    }

    val generationId = state.photoGenerationId
    coordinator.recordAnimationCompletion(activeTaskId, latestShaderFps)
    val startedTaskId = coordinator.startRecognition(
      photoGenerationId = generationId,
      workBitmap = work,
      samBitmap = display,
      mapper = mapper,
      tapPoint = origPoint,
      existingDetection = detection,
      onDetectionReady = { callbackTaskId, callbackGenerationId, readyDetection ->
        scheduleSpeciesClassification(callbackTaskId, callbackGenerationId, readyDetection)
      },
    )
    if (startedTaskId < 0L) return
    activeTaskId = startedTaskId
    _uiState.update {
      it.copy(
        pipelineState = PipelineState.PROMPT_BUILDING,
        contourData = null,
        contourIdentity = null,
        contourStableRevealKey = null,
        errorReason = null,
        diagnosticDetail = null,
        replayToken = it.replayToken + 1,
      )
    }
  }

  /**
   * Replays only the 0-2600ms+ visual animation timeline without re-running models or contour math.
   */
  fun onReplayClicked() {
    val state = _uiState.value
    if (!state.isResultVisible || state.contourData == null) return
    val wasAlreadyRevealed = state.contourIdentity != null &&
      state.contourStableRevealKey == state.contourIdentity &&
      state.classifierStatus in setOf(
        FishClassificationStatus.SUCCESS,
        FishClassificationStatus.CONFIRM,
        FishClassificationStatus.UNKNOWN,
        FishClassificationStatus.ERROR,
      )
    _uiState.update {
      it.copy(
        pipelineState = PipelineState.PLAYING,
        fishBranchArrivalIdentity = null,
        contourStableRevealKey = if (wasAlreadyRevealed) it.contourStableRevealKey else null,
        replayToken = it.replayToken + 1,
      )
    }
  }

  fun onContourFullyDrawn(
    revealIdentity: String,
    drawIdentity: String,
    frameTimestampNs: Long,
  ) {
    val state = _uiState.value
    if (state.contourIdentity != revealIdentity || !state.isResultVisible) return
    classifierTrace.record(
      name = "FISH_CONTOUR_FULLY_DRAWN",
      taskId = activeTaskId,
      photoGenerationId = state.photoGenerationId,
      cropIdentity = currentClassifierIdentity?.stableKey,
      contourIdentity = revealIdentity,
      status = "PASS",
      timestampMonoNs = frameTimestampNs,
      metrics = mapOf("drawIdentity" to drawIdentity, "frameTimestampNs" to frameTimestampNs),
    )
    classifierTrace.record(
      name = "FISH_CONTOUR_STABLE_START",
      taskId = activeTaskId,
      photoGenerationId = state.photoGenerationId,
      cropIdentity = currentClassifierIdentity?.stableKey,
      contourIdentity = revealIdentity,
      status = "STARTED",
      timestampMonoNs = frameTimestampNs,
    )
  }

  fun onContourStable(
    revealIdentity: String,
    stableStartNs: Long,
    stableEndNs: Long,
  ) {
    val state = _uiState.value
    if (state.contourIdentity != revealIdentity || !state.isResultVisible) return
    _uiState.update { current ->
      if (current.contourIdentity == revealIdentity && current.isResultVisible) {
        current.copy(contourStableRevealKey = revealIdentity)
      } else current
    }
    val currentState = _uiState.value
    classifierTrace.record(
      name = "FISH_CONTOUR_STABLE_COMPLETE",
      taskId = activeTaskId,
      photoGenerationId = currentState.photoGenerationId,
      cropIdentity = currentClassifierIdentity?.stableKey,
      contourIdentity = revealIdentity,
      status = "PASS",
      timestampMonoNs = stableEndNs,
      metrics = mapOf(
        "stableStartNs" to stableStartNs,
        "stableEndNs" to stableEndNs,
        "stableDurationNs" to (stableEndNs - stableStartNs).coerceAtLeast(0L),
      ),
    )
    coordinator.recordClassifierStageSpan(
      activeTaskId,
      "contour_stable_1000ms",
      stableStartNs,
      stableEndNs,
      metrics = mapOf("contourIdentity" to revealIdentity),
    )
    recordSpeciesRevealIfReady()
  }

  private fun recordSpeciesRevealIfReady() {
    val current = _uiState.value
    val revealKey = current.contourIdentity ?: return
    if (current.contourStableRevealKey != revealKey) return
    if (current.classifierStatus !in setOf(
        FishClassificationStatus.SUCCESS,
        FishClassificationStatus.CONFIRM,
        FishClassificationStatus.UNKNOWN,
        FishClassificationStatus.ERROR,
      )
    ) return
    if (!speciesRevealRecordedKeys.add(revealKey)) return
    val result = current.classifierResult
    val revealedNs = SystemClock.elapsedRealtimeNanos()
    classifierTrace.record(
      name = "FISH_SPECIES_REVEAL",
      taskId = activeTaskId,
      photoGenerationId = current.photoGenerationId,
      cropIdentity = currentClassifierIdentity?.stableKey,
      contourIdentity = revealKey,
      status = current.classifierStatus.name,
      timestampMonoNs = revealedNs,
      metrics = mapOf(
        "top1" to (result?.top1?.speciesKey ?: "NONE"),
        "top1Score" to (result?.top1?.score ?: 0f),
        "revealedNs" to revealedNs,
      ),
    )
    coordinator.recordClassifierStageSpan(
      activeTaskId,
      "fish_species_reveal",
      revealedNs,
      revealedNs,
      metrics = mapOf(
        "contourIdentity" to revealKey,
        "classificationStatus" to current.classifierStatus.name,
        "species" to (result?.top1?.speciesKey ?: "NONE"),
      ),
    )
  }

  fun onTimelineInitialWindowCompleted() {
    coordinator.recordAnimationCompletion(activeTaskId, latestShaderFps)
    _uiState.update { curr ->
      if (curr.pipelineState == PipelineState.PLAYING) {
        curr.copy(pipelineState = PipelineState.RESULT)
      } else {
        curr
      }
    }
  }

  fun onFpsSampled(fps: Float) {
    latestShaderFps = fps
    RuntimeTelemetry.capture(taskId = activeTaskId, shaderFps = fps)
  }

  fun exportDiagnosticLogs(uri: Uri) {
    viewModelScope.launch(Dispatchers.IO) {
      val message = runCatching {
        val output = getApplication<Application>().contentResolver.openOutputStream(uri, "w")
          ?: error("系统文件选择器未能打开目标文件")
        val result = output.use {
          diagnosticsStore.exportDiagnosticZip(
            outputStream = it,
            currentWarmup = performanceRecorder?.currentWarmupRecord(),
            auditReport = coordinator.auditReport.value,
            resourceSamples = performanceRecorder?.resourceSamplesSnapshot().orEmpty(),
            extraEntries = mapOf(
              "fish_classifier_trace.json" to classifierTrace.toJson().toByteArray(Charsets.UTF_8),
            ),
          )
        }
        "诊断 ZIP 已导出：${result.fileCount} 个文件，${result.totalBytes} bytes，SHA-256 ${result.zipSha256}"
      }.getOrElse { error ->
        "诊断 ZIP 导出失败：${error.message ?: error.javaClass.simpleName}"
      }
      _uiState.update { it.copy(diagnosticExportMessage = message) }
    }
  }

  fun onDiagnosticExportMessageShown() {
    _uiState.update { it.copy(diagnosticExportMessage = null) }
  }

  fun cancelAndResetToEmpty() {
    photoGenerationCounter.incrementAndGet()
    coordinator.recordAnimationCompletion(activeTaskId, latestShaderFps)
    val prevJob = coordinator.cancelCurrentTask()
    val prevLoadJob = loadJob
    prevLoadJob?.cancel()
    loadJob = null
    val prevClassifierJob = classifierJob
    prevClassifierJob?.cancel()
    classifierJob = null
    currentClassifierIdentity = null
    cachedClassifierIdentity = null
    cachedClassifierResult = null
    cachedClassifierStatus = null
    currentDetection = null
    val oldGenerationId = _uiState.value.photoGenerationId
    val oldWork = workBitmap
    workBitmap = null

    _uiState.update {
      FishMaskUiState(
        contourConfig = it.contourConfig,
        effect02Config = it.effect02Config,
      )
    }

    if (coordinator.isShutdownRequested()) {
      return
    }

    val job = cleanupScope.launch {
      runCatching { prevLoadJob?.join() }
      runCatching { prevClassifierJob?.join() }
      runCatching { prevJob?.join() }
      slimSamSegmenter.clearPhotoEmbeddingCache()
      displayBitmapLeases.requestOwnerRelease(oldGenerationId)
      recycleSafely(oldWork)
    }
    pendingCleanupJobs.add(job)
    job.invokeOnCompletion { pendingCleanupJobs.remove(job) }
  }

  private val bitmapRecycleLock = Any()

  private fun recycleSafely(vararg bitmaps: Bitmap?) {
    synchronized(bitmapRecycleLock) {
      for (bmp in bitmaps) {
        if (bmp != null && !bmp.isRecycled) {
          bmp.recycle()
        }
      }
    }
  }

  internal fun shutdownAsync(): Job {
    synchronized(shutdownLock) {
      shutdownJob?.let { return it }
      photoGenerationCounter.incrementAndGet()
      coordinator.recordAnimationCompletion(activeTaskId, latestShaderFps)
      coordinator.beginShutdown()
      val pendingLoadJob = loadJob
      pendingLoadJob?.cancel()
      loadJob = null
      val pendingClassifierWarmup = classifierWarmupJob
      pendingClassifierWarmup?.cancel()
      classifierWarmupJob = null
      val pendingClassifierJob = classifierJob
      pendingClassifierJob?.cancel()
      classifierJob = null
      currentClassifierIdentity = null
      currentDetection = null
      val oldGenerationId = _uiState.value.photoGenerationId
      val oldWork = workBitmap
      workBitmap = null
      _uiState.update {
        it.copy(
          displayBitmap = null,
          coordinateMapper = null,
          contourData = null,
        )
      }

      val job = cleanupScope.launch {
        try {
          coordinator.awaitAllNativeOperations()
          val resetCleanups = synchronized(pendingCleanupJobs) {
            pendingCleanupJobs.toList().also { pendingCleanupJobs.clear() }
          }
          resetCleanups.forEach { runCatching { it.join() } }
          runCatching { pendingLoadJob?.join() }
          runCatching { pendingClassifierWarmup?.join() }
          runCatching { pendingClassifierJob?.join() }
          runCatching { speciesClassifier.closeAndAwait() }
          coordinator.recordPhase(ShutdownPhase.WAIT_VIEWMODEL_LOAD_JOB)
          coordinator.closeNativeResources(
            recycleBitmaps = {
              displayBitmapLeases.requestOwnerRelease(oldGenerationId)
              coordinator.recordPhase(ShutdownPhase.RECYCLE_DISPLAY_BITMAP)
              recycleSafely(oldWork)
              coordinator.recordPhase(ShutdownPhase.RECYCLE_WORK_BITMAP)
            },
          )
        } finally {
          cleanupScope.cancel()
        }
      }
      shutdownJob = job
      return job
    }
  }

  internal suspend fun clearForTestAndAwait() {
    onCleared()
    shutdownAsync().join()
  }

  override fun onCleared() {
    super.onCleared()
    shutdownAsync()
  }
}
