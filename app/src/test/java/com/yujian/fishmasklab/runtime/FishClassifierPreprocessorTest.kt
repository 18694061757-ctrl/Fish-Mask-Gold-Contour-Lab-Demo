package com.yujian.fishmasklab.runtime

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import androidx.test.core.app.ApplicationProvider
import com.yujian.fishmasklab.domain.ImageCoordinateMapper
import com.yujian.fishmasklab.domain.PixelBox
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class FishClassifierPreprocessorTest {
  @Test
  fun `crop expands normalized detector box by fifteen percent and rounds outward`() {
    val crop = FishClassifierPreprocessor.cropRect(
      box = PixelBox(20, 16, 60, 64),
      imageWidth = 100,
      imageHeight = 80,
    )

    assertEquals(FishCropPixelRect(14, 8, 66, 72), crop)
  }

  @Test
  fun `preprocessor produces finite NCHW float input with ImageNet normalized RGB and exact padding`() {
    val solid = Bitmap.createBitmap(40, 20, Bitmap.Config.ARGB_8888).apply {
      eraseColor(Color.rgb(255, 0, 0))
    }
    try {
      val input = FishClassifierPreprocessor.prepare(solid)
      val planeSize = 224 * 224
      val center = 112 * 224 + 112
      assertEquals(listOf(1, 3, 224, 224), input.summary.inputShape)
      assertEquals("NCHW", input.summary.tensorLayout)
      assertEquals(3 * planeSize, input.values.size)
      assertTrue(input.values.all(Float::isFinite))
      assertClose((1f - 0.485f) / 0.229f, input.values[center])
      assertClose((0f - 0.456f) / 0.224f, input.values[planeSize + center])
      assertClose((0f - 0.406f) / 0.225f, input.values[2 * planeSize + center])

      // A 2:1 crop letterboxes to 224x112, so the first row is the frozen RGB pad color 124/116/104.
      assertClose((124f / 255f - 0.485f) / 0.229f, input.values[0])
      assertClose((116f / 255f - 0.456f) / 0.224f, input.values[planeSize])
      assertClose((104f / 255f - 0.406f) / 0.225f, input.values[2 * planeSize])
      assertEquals(112f, input.summary.drawHeight, 1e-5f)
      assertEquals(56f, input.summary.padTop, 1e-5f)
    } finally {
      solid.recycle()
    }
  }

  @Test
  fun `official model snapshot audit verifies release assets class order and tensor contract`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val audit = FishClassifierAssetAudit.verify(context)

    assertEquals(FishClassifierAssetAudit.RELEASE_ID, audit.modelInfo.releaseId)
    assertEquals(FishClassifierAssetAudit.MODEL_SHA256, audit.modelInfo.modelSha256)
    assertEquals(15, audit.modelInfo.classes.size)
    assertEquals(listOf(1, 3, 224, 224), audit.modelInfo.inputShape)
    assertEquals(listOf(1, 15), audit.modelInfo.outputShape)
    assertEquals(8, audit.verifiedAssetHashes.size)
  }

  @Test
  fun `species result only becomes visible when the real contour stability gate is complete`() {
    assertTrue(FishSpeciesRevealPolicy.canReveal(FishClassificationStatus.CLASSIFYING, contourStable = true))
    assertTrue(FishSpeciesRevealPolicy.canReveal(FishClassificationStatus.SUCCESS, contourStable = true))
    assertTrue(FishSpeciesRevealPolicy.canReveal(FishClassificationStatus.ERROR, contourStable = true))
    assertTrue(!FishSpeciesRevealPolicy.canReveal(FishClassificationStatus.SUCCESS, contourStable = false))
    assertTrue(!FishSpeciesRevealPolicy.canReveal(FishClassificationStatus.IDLE, contourStable = true))
  }

  private fun assertClose(expected: Float, actual: Float) {
    assertTrue("expected=$expected actual=$actual", abs(expected - actual) <= 1e-5f)
  }
}
