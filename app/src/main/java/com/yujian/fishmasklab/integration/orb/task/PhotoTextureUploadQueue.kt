package com.yujian.fishmasklab.integration.orb.task

import com.yujian.fishmasklab.domain.ImageCoordinateMapper

data class PhotoTextureUploadRequest(
  val photoGenerationId: Long,
  val lease: DisplayBitmapUploadLease,
  val coordinateMapper: ImageCoordinateMapper,
  val originalWidth: Int,
  val originalHeight: Int,
  val layoutRevision: Long,
  val requestTimestampNs: Long,
)

data class PhotoTextureUploadReceipt(
  val photoGenerationId: Long,
  val textureId: Int,
  val width: Int,
  val height: Int,
  val uploadStartNs: Long,
  val uploadCompleteNs: Long,
  val success: Boolean,
  val failureReason: String? = null,
)

/** Single pending slot: newest generation wins; every discarded request releases its Bitmap lease. */
class PhotoTextureUploadQueue {
  private val lock = Any()
  private var latestGeneration = 0L
  private var pending: PhotoTextureUploadRequest? = null

  fun offer(request: PhotoTextureUploadRequest): Boolean {
    if (request.photoGenerationId <= 0L || request.lease.photoGenerationId != request.photoGenerationId) {
      request.lease.close()
      return false
    }
    var replaced: PhotoTextureUploadRequest? = null
    val accepted = synchronized(lock) {
      if (request.photoGenerationId < latestGeneration) {
        false
      } else {
        latestGeneration = request.photoGenerationId
        replaced = pending
        pending = request
        true
      }
    }
    if (!accepted) request.lease.close()
    if (replaced !== request) replaced?.lease?.close()
    return accepted
  }

  fun takeFor(photoGenerationId: Long): PhotoTextureUploadRequest? {
    val (request, isCurrent) = synchronized(lock) {
      val value = pending
      pending = null
      value to (value != null && value.photoGenerationId == photoGenerationId && latestGeneration == photoGenerationId)
    }
    if (!isCurrent) {
      request?.lease?.close()
      return null
    }
    return request
  }

  fun clear() {
    val request = synchronized(lock) {
      pending.also { pending = null }
    }
    request?.lease?.close()
  }
}
