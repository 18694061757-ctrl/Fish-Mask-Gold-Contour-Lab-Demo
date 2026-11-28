package com.yujian.fishmasklab.renderer

import com.yujian.fishmasklab.domain.ImageCoordinateMapper
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ContourStabilityTrackerTest {
  private val rect = ImageCoordinateMapper.DisplayPhotoRect(
    left = 0f,
    top = 20f,
    width = 400f,
    height = 300f,
    scale = 1f,
  )

  @Test
  fun `completion requires one second of successive actual draw receipts and fires once`() {
    val tracker = ContourStabilityTracker()
    val start = 10_000_000_000L
    assertTrue(tracker.update("draw-a", receipt("draw-a", start), start).justStarted)

    var t = start + 50_000_000L
    while (t < start + 999_000_000L) {
      assertNull(tracker.update("draw-a", receipt("draw-a", t), t).completedAtNs)
      t += 50_000_000L
    }
    val at999ms = start + 999_000_000L
    assertNull(tracker.update("draw-a", receipt("draw-a", at999ms), at999ms).completedAtNs)

    val at1000ms = start + 1_000_000_000L
    assertEquals(at1000ms, tracker.update("draw-a", receipt("draw-a", at1000ms), at1000ms).completedAtNs)
    assertNull(tracker.update("draw-a", receipt("draw-a", at1000ms + 50_000_000L), at1000ms + 50_000_000L).completedAtNs)
  }

  @Test
  fun `missing stale replaced or geometrically changed draw resets the stability window`() {
    val tracker = ContourStabilityTracker()
    val start = 20_000_000_000L
    tracker.update("draw-a", receipt("draw-a", start), start)
    val staleFrame = start + 200_000_000L
    assertNull(tracker.update("draw-a", receipt("draw-a", start), staleFrame).stableStartNs)

    val replacementStart = start + 300_000_000L
    assertTrue(tracker.update("draw-b", receipt("draw-b", replacementStart), replacementStart).justStarted)
    val changedRect = rect.copy(left = rect.left + 1f)
    val geometryChangeNs = replacementStart + 50_000_000L
    val progress = tracker.update(
      "draw-b",
      ContourDrawReceiptRecord("draw-b", geometryChangeNs, changedRect),
      geometryChangeNs,
    )
    assertTrue(progress.justStarted)
    assertEquals(geometryChangeNs, progress.stableStartNs)
  }

  private fun receipt(identity: String, timestampNs: Long) =
    ContourDrawReceiptRecord(identity, timestampNs, rect)
}
