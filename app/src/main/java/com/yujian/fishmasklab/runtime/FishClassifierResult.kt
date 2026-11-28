package com.yujian.fishmasklab.runtime

import com.yujian.fishmasklab.domain.PixelBox

enum class FishClassifierRuntimeState {
  NOT_STARTED,
  ASSET_VERIFYING,
  SESSION_LOADING,
  SESSION_READY,
  WARMING_UP,
  READY,
  ERROR,
  CLOSING,
  CLOSED,
}

enum class FishClassificationStatus {
  IDLE,
  WAITING_MODEL,
  CLASSIFYING,
  SUCCESS,
  CONFIRM,
  UNKNOWN,
  ERROR,
  CANCELLED,
}

data class FishSpeciesClass(
  val classIndex: Int,
  val speciesKey: String,
  val displayNameZh: String,
)

data class FishSpeciesCandidate(
  val classIndex: Int,
  val speciesKey: String,
  val displayNameZh: String,
  val score: Float,
)

data class FishCropPixelRect(
  val left: Int,
  val top: Int,
  val right: Int,
  val bottom: Int,
) {
  val width: Int get() = right - left
  val height: Int get() = bottom - top
  val asPixelBox: PixelBox get() = PixelBox(left, top, right, bottom)
}

data class FishClassifierCacheIdentity(
  val photoGenerationId: Long,
  val cropRect: FishCropPixelRect,
  val displayBitmapWidth: Int,
  val displayBitmapHeight: Int,
  val modelVersion: String,
  val modelSha256: String,
) {
  val stableKey: String
    get() = listOf(
      photoGenerationId,
      cropRect.left,
      cropRect.top,
      cropRect.right,
      cropRect.bottom,
      displayBitmapWidth,
      displayBitmapHeight,
      modelVersion,
      modelSha256,
    ).joinToString(":")
}

data class FishClassifierPreprocessSummary(
  val scale: Float,
  val drawWidth: Float,
  val drawHeight: Float,
  val padLeft: Float,
  val padTop: Float,
  val inputShape: List<Int> = listOf(1, 3, 224, 224),
  val tensorLayout: String = "NCHW",
)

data class FishClassifierResult(
  val status: FishClassificationStatus,
  val modelVersion: String,
  val modelSha256: String,
  val cropRect: FishCropPixelRect,
  val top1: FishSpeciesCandidate?,
  val top3: List<FishSpeciesCandidate>,
  val logits: List<Float>,
  val probabilities: List<Float>,
  val latencyMs: Long,
  val cropStartNs: Long,
  val cropCompleteNs: Long,
  val preprocessCompleteNs: Long,
  val inferenceStartNs: Long,
  val inferenceEndNs: Long,
  val preprocess: FishClassifierPreprocessSummary,
) {
  val isTerminal: Boolean
    get() = status in setOf(
      FishClassificationStatus.SUCCESS,
      FishClassificationStatus.CONFIRM,
      FishClassificationStatus.UNKNOWN,
      FishClassificationStatus.ERROR,
      FishClassificationStatus.CANCELLED,
    )
}

object FishSpeciesRevealPolicy {
  fun canReveal(classificationStatus: FishClassificationStatus, contourStable: Boolean): Boolean =
    contourStable && classificationStatus in setOf(
      FishClassificationStatus.WAITING_MODEL,
      FishClassificationStatus.CLASSIFYING,
      FishClassificationStatus.SUCCESS,
      FishClassificationStatus.CONFIRM,
      FishClassificationStatus.UNKNOWN,
      FishClassificationStatus.ERROR,
    )
}
