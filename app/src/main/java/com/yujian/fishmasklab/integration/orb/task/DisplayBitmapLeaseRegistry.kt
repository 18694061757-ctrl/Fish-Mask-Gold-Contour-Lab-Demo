package com.yujian.fishmasklab.integration.orb.task

import android.graphics.Bitmap
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Tracks the ViewModel-owned display Bitmap and short-lived readers such as Compose and GL.
 * The final reader close is the only point at which an owner-released Bitmap is recycled.
 */
class DisplayBitmapLeaseRegistry {
  private data class Entry(
    val generationId: Long,
    val bitmap: Bitmap,
    var readerCount: Int = 0,
    var ownerReleased: Boolean = false,
  )

  private val lock = Any()
  private val entries = mutableMapOf<Long, Entry>()

  fun registerOwner(photoGenerationId: Long, bitmap: Bitmap) {
    require(photoGenerationId > 0L) { "photoGenerationId must be positive" }
    require(!bitmap.isRecycled && bitmap.width > 0 && bitmap.height > 0) { "Cannot register invalid Bitmap" }
    synchronized(lock) {
      check(photoGenerationId !in entries) { "Bitmap generation already registered: $photoGenerationId" }
      entries[photoGenerationId] = Entry(photoGenerationId, bitmap)
    }
  }

  fun acquire(photoGenerationId: Long): DisplayBitmapUploadLease? = synchronized(lock) {
    val entry = entries[photoGenerationId] ?: return@synchronized null
    if (entry.ownerReleased || entry.bitmap.isRecycled) return@synchronized null
    entry.readerCount += 1
    Lease(entry, this)
  }

  /** Prevents new readers immediately and recycles after all existing readers close. */
  fun requestOwnerRelease(photoGenerationId: Long) {
    val toRecycle = synchronized(lock) {
      val entry = entries[photoGenerationId] ?: return
      entry.ownerReleased = true
      if (entry.readerCount == 0) {
        entries.remove(photoGenerationId)
        entry.bitmap
      } else {
        null
      }
    }
    recycle(toRecycle)
  }

  fun activeLeaseCount(photoGenerationId: Long): Int = synchronized(lock) {
    entries[photoGenerationId]?.readerCount ?: 0
  }

  private fun release(entry: Entry) {
    val toRecycle = synchronized(lock) {
      val current = entries[entry.generationId]
      if (current !== entry) return
      check(entry.readerCount > 0) { "Bitmap lease count underflow for ${entry.generationId}" }
      entry.readerCount -= 1
      if (entry.ownerReleased && entry.readerCount == 0) {
        entries.remove(entry.generationId)
        entry.bitmap
      } else {
        null
      }
    }
    recycle(toRecycle)
  }

  private fun recycle(bitmap: Bitmap?) {
    if (bitmap != null && !bitmap.isRecycled) bitmap.recycle()
  }

  private class Lease(
    private val entry: Entry,
    private val registry: DisplayBitmapLeaseRegistry,
  ) : DisplayBitmapUploadLease {
    private val closed = AtomicBoolean(false)
    override val photoGenerationId: Long get() = entry.generationId
    override val bitmap: Bitmap get() = entry.bitmap
    override fun close() {
      if (closed.compareAndSet(false, true)) registry.release(entry)
    }
  }
}

interface DisplayBitmapUploadLease : AutoCloseable {
  val photoGenerationId: Long
  val bitmap: Bitmap
}
