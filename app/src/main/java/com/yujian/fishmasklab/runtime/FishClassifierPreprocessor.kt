package com.yujian.fishmasklab.runtime

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import com.yujian.fishmasklab.domain.ImageCoordinateMapper
import com.yujian.fishmasklab.domain.PixelBox
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.min

data class PreparedFishClassifierInput(
  val values: FloatArray,
  val buffer: ByteBuffer,
  val summary: FishClassifierPreprocessSummary,
)

object FishClassifierPreprocessor {
  const val INPUT_WIDTH = 224
  const val INPUT_HEIGHT = 224
  const val CROP_EXPAND_RATIO = 0.15f
  private const val PADDING_R = 124
  private const val PADDING_G = 116
  private const val PADDING_B = 104
  private val IMAGENET_MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
  private val IMAGENET_STD = floatArrayOf(0.229f, 0.224f, 0.225f)

  /**
   * Mirrors source NormalizedFishBox.expand(0.15f), then floor/ceil and image-bound clamping.
   */
  fun cropRect(box: PixelBox, imageWidth: Int, imageHeight: Int): FishCropPixelRect {
    require(imageWidth > 0 && imageHeight > 0) { "Image dimensions must be positive" }
    val x1 = min(box.x1, box.x2).coerceIn(0, imageWidth)
    val y1 = min(box.y1, box.y2).coerceIn(0, imageHeight)
    val x2 = maxOf(box.x1, box.x2).coerceIn(0, imageWidth)
    val y2 = maxOf(box.y1, box.y2).coerceIn(0, imageHeight)
    require(x2 > x1 && y2 > y1) { "YOLOX detection box must have positive area" }

    val nx1 = x1.toFloat() / imageWidth
    val ny1 = y1.toFloat() / imageHeight
    val nx2 = x2.toFloat() / imageWidth
    val ny2 = y2.toFloat() / imageHeight
    val dx = (nx2 - nx1) * CROP_EXPAND_RATIO
    val dy = (ny2 - ny1) * CROP_EXPAND_RATIO
    val left = floor(((nx1 - dx).coerceIn(0f, 1f)) * imageWidth)
      .toInt().coerceIn(0, imageWidth - 1)
    val top = floor(((ny1 - dy).coerceIn(0f, 1f)) * imageHeight)
      .toInt().coerceIn(0, imageHeight - 1)
    val right = ceil(((nx2 + dx).coerceIn(0f, 1f)) * imageWidth)
      .toInt().coerceIn(left + 1, imageWidth)
    val bottom = ceil(((ny2 + dy).coerceIn(0f, 1f)) * imageHeight)
      .toInt().coerceIn(top + 1, imageHeight)
    return FishCropPixelRect(left, top, right, bottom)
  }

  fun createCrop(
    displayBitmap: Bitmap,
    box: PixelBox,
    mapper: ImageCoordinateMapper,
  ): Pair<Bitmap, FishCropPixelRect> {
    require(!displayBitmap.isRecycled) { "displayBitmap was recycled before classifier crop" }
    require(displayBitmap.width == mapper.origWidth && displayBitmap.height == mapper.origHeight) {
      "Classifier displayBitmap ${displayBitmap.width}x${displayBitmap.height} must match mapper " +
        "${mapper.origWidth}x${mapper.origHeight}"
    }
    val rect = cropRect(box, displayBitmap.width, displayBitmap.height)
    return Bitmap.createBitmap(displayBitmap, rect.left, rect.top, rect.width, rect.height) to rect
  }

  fun prepare(cropBitmap: Bitmap): PreparedFishClassifierInput {
    require(!cropBitmap.isRecycled && cropBitmap.width > 0 && cropBitmap.height > 0) {
      "Classifier crop must be a valid bitmap"
    }
    val scale = min(
      INPUT_WIDTH.toFloat() / cropBitmap.width,
      INPUT_HEIGHT.toFloat() / cropBitmap.height,
    )
    val drawWidth = cropBitmap.width * scale
    val drawHeight = cropBitmap.height * scale
    val padLeft = (INPUT_WIDTH - drawWidth) / 2f
    val padTop = (INPUT_HEIGHT - drawHeight) / 2f
    val letterboxed = Bitmap.createBitmap(INPUT_WIDTH, INPUT_HEIGHT, Bitmap.Config.ARGB_8888)
    val pixels = try {
      val canvas = Canvas(letterboxed)
      canvas.drawColor(Color.rgb(PADDING_R, PADDING_G, PADDING_B))
      val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
      canvas.drawBitmap(
        cropBitmap,
        null,
        RectF(padLeft, padTop, padLeft + drawWidth, padTop + drawHeight),
        paint,
      )
      IntArray(INPUT_WIDTH * INPUT_HEIGHT).also {
        letterboxed.getPixels(it, 0, INPUT_WIDTH, 0, 0, INPUT_WIDTH, INPUT_HEIGHT)
      }
    } finally {
      if (!letterboxed.isRecycled) letterboxed.recycle()
    }

    val pixelCount = INPUT_WIDTH * INPUT_HEIGHT
    val values = FloatArray(pixelCount * 3)
    pixels.forEachIndexed { index, argb ->
      values[index] = normalize(Color.red(argb), 0)
      values[pixelCount + index] = normalize(Color.green(argb), 1)
      values[pixelCount * 2 + index] = normalize(Color.blue(argb), 2)
    }
    require(values.size == 1 * 3 * INPUT_HEIGHT * INPUT_WIDTH)
    require(values.all(Float::isFinite)) { "Classifier NCHW tensor contains NaN or Infinity" }
    val buffer = ByteBuffer.allocateDirect(values.size * Float.SIZE_BYTES)
      .order(ByteOrder.nativeOrder())
    buffer.asFloatBuffer().put(values)
    buffer.rewind()
    return PreparedFishClassifierInput(
      values = values,
      buffer = buffer,
      summary = FishClassifierPreprocessSummary(
        scale = scale,
        drawWidth = drawWidth,
        drawHeight = drawHeight,
        padLeft = padLeft,
        padTop = padTop,
      ),
    )
  }

  private fun normalize(channel: Int, index: Int): Float =
    (channel / 255f - IMAGENET_MEAN[index]) / IMAGENET_STD[index]
}
