package com.yujian.fishmasklab.integration

import android.graphics.Bitmap
import com.yujian.fishmasklab.domain.ImageCoordinateMapper
import com.yujian.fishmasklab.integration.orb.task.DisplayBitmapLeaseRegistry
import com.yujian.fishmasklab.integration.orb.task.PhotoTextureUploadQueue
import com.yujian.fishmasklab.integration.orb.task.PhotoTextureUploadRequest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class DisplayBitmapLeaseAndUploadQueueTest {
  @Test
  fun `owner release waits for active GL bitmap upload lease`() {
    val registry = DisplayBitmapLeaseRegistry()
    val bitmap = Bitmap.createBitmap(8, 8, Bitmap.Config.ARGB_8888)
    registry.registerOwner(1L, bitmap)
    val lease = registry.acquire(1L)
    assertNotNull(lease)
    assertEquals(1, registry.activeLeaseCount(1L))

    registry.requestOwnerRelease(1L)
    assertFalse(bitmap.isRecycled)
    assertNull(registry.acquire(1L))

    lease!!.close()
    assertTrue(bitmap.isRecycled)
    assertEquals(0, registry.activeLeaseCount(1L))
  }

  @Test
  fun `upload queue replaces older generation and closes every discarded lease`() {
    val registry = DisplayBitmapLeaseRegistry()
    val bitmap1 = Bitmap.createBitmap(8, 8, Bitmap.Config.ARGB_8888)
    val bitmap2 = Bitmap.createBitmap(8, 8, Bitmap.Config.ARGB_8888)
    registry.registerOwner(1L, bitmap1)
    registry.registerOwner(2L, bitmap2)
    val mapper = ImageCoordinateMapper.create(8, 8)
    val queue = PhotoTextureUploadQueue()

    assertTrue(queue.offer(request(1L, registry, mapper)))
    assertTrue(queue.offer(request(2L, registry, mapper)))
    assertEquals(0, registry.activeLeaseCount(1L))
    assertFalse(bitmap1.isRecycled) // ViewModel owner still holds it.
    assertNull(queue.takeFor(1L))
    val newest = queue.takeFor(2L)
    assertNotNull(newest)
    assertEquals(2L, newest!!.photoGenerationId)

    newest.lease.close()
    assertFalse(queue.offer(request(1L, registry, mapper))) // stale request is rejected and released
    registry.requestOwnerRelease(1L)
    registry.requestOwnerRelease(2L)
    assertTrue(bitmap1.isRecycled)
    assertTrue(bitmap2.isRecycled)
  }

  private fun request(
    generation: Long,
    registry: DisplayBitmapLeaseRegistry,
    mapper: ImageCoordinateMapper,
  ) = PhotoTextureUploadRequest(
    photoGenerationId = generation,
    lease = requireNotNull(registry.acquire(generation)),
    coordinateMapper = mapper,
    originalWidth = mapper.origWidth,
    originalHeight = mapper.origHeight,
    layoutRevision = 0L,
    requestTimestampNs = 1L,
  )
}
