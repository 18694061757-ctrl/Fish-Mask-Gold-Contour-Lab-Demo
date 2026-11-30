package com.yujian.fishmasklab.integration.orb.task

import com.yujian.fishmasklab.domain.BoundaryTerminationReason
import com.yujian.fishmasklab.domain.ContourData
import com.yujian.fishmasklab.domain.ImageCoordinateMapper
import kotlin.math.max
import kotlin.math.min

data class FishEnergyBranchSnapshot(
  val photoGenerationId: Long,
  val contourIdentity: String,
  val branchId: String,
  val sourcePerimeterSide: PerimeterSide,
  val sourcePerimeterFraction: Float,
  val sourcePosition: Vec2,
  val targetContourIndex: Int,
  val targetContourPosition: Vec2,
  val curveControlPoints: List<Vec2>,
  val branchProgress: Float,
  val arrivalReached: Boolean,
  val frameTimestampNs: Long,
)

/** Derives a perimeter-to-mask branch exclusively from a quality-gated closed true contour. */
object FishEnergyBranchGeometry {
  fun create(
    layout: PhotoFrameGeometry,
    perimeter: PerimeterArcLengthTable,
    contour: ContourData,
    mapper: ImageCoordinateMapper,
    photoGenerationId: Long,
    contourIdentity: String,
    frameTimestampNs: Long,
    progress: Float = 0f,
  ): FishEnergyBranchSnapshot? {
    if (!layout.isValid() || photoGenerationId <= 0L || contourIdentity.isBlank() ||
      !contour.traceClosed || contour.terminationReason != BoundaryTerminationReason.RETURNED_TO_START ||
      mapper.origWidth <= 0 || mapper.origHeight <= 0 || contour.simplifiedPoints.size < 3 ||
      frameTimestampNs <= 0L
    ) return null

    val points = contour.simplifiedPoints.map { p ->
      if (!p.x.isFinite() || !p.y.isFinite()) return null
      Vec2(
        layout.leftPx + (p.x / mapper.origWidth.toFloat()) * layout.widthPx,
        layout.topPx + (p.y / mapper.origHeight.toFloat()) * layout.heightPx,
      )
    }
    if (points.any { !it.isFinite() || it.x !in layout.leftPx..layout.rightPx || it.y !in layout.topPx..layout.bottomPx }) return null
    val areaCentroid = polygonCentroid(points) ?: return null

    // The perimeter contact is the sampled boundary nearest the actual contour polygon.
    var bestSide = PerimeterSide.LEFT
    var bestFraction = 0f
    var bestScore = Float.POSITIVE_INFINITY
    val samplesPerSide = 220
    for (side in PerimeterSide.entries) {
      for (sampleIndex in 0..samplesPerSide) {
        val fraction = sampleIndex / samplesPerSide.toFloat()
        val sample = perimeter.sample(side, fraction)
        val score = distanceToPolyline(sample.positionPx, points) +
          (sample.positionPx - areaCentroid).length() * 0.0001f
        if (score < bestScore) {
          bestScore = score
          bestSide = side
          bestFraction = fraction
        }
      }
    }
    val sourceSample = perimeter.sample(bestSide, bestFraction)
    val source = sourceSample.positionPx
    val targetIndex = points.indices.minByOrNull { index -> distanceSquared(points[index], source) } ?: return null
    val target = points[targetIndex]
    val distance = (target - source).length()
    if (!distance.isFinite() || distance < 1f) return null

    val inset = max(1f, min(distance * 0.28f, min(layout.widthPx, layout.heightPx) * 0.18f))
    val c1 = clampInside(source + sourceSample.outwardNormal * -inset, layout)
    val previous = points[(targetIndex - 1 + points.size) % points.size]
    val next = points[(targetIndex + 1) % points.size]
    val tangent = (next - previous).normalized()
    val c2 = clampInside(target - tangent * max(1f, min(distance * 0.18f, 72f)), layout)
    val controls = listOf(source, c1, c2, target)
    if (controls.any { !it.isFinite() || it.x < layout.leftPx - 0.01f || it.x > layout.rightPx + 0.01f || it.y < layout.topPx - 0.01f || it.y > layout.bottomPx + 0.01f }) return null

    val p = progress.takeIf { it.isFinite() }?.coerceIn(0f, 1f) ?: 0f
    return FishEnergyBranchSnapshot(
      photoGenerationId = photoGenerationId,
      contourIdentity = contourIdentity,
      branchId = "$photoGenerationId:$contourIdentity:perimeter-${bestSide.name.lowercase()}-${"%.4f".format(java.util.Locale.US, bestFraction)}",
      sourcePerimeterSide = bestSide,
      sourcePerimeterFraction = bestFraction,
      sourcePosition = source,
      targetContourIndex = targetIndex,
      targetContourPosition = target,
      curveControlPoints = controls,
      branchProgress = p,
      arrivalReached = p >= 1f,
      frameTimestampNs = frameTimestampNs,
    )
  }

  fun cubic(points: List<Vec2>, t: Float): Vec2? {
    if (points.size != 4 || !t.isFinite()) return null
    val u = t.coerceIn(0f, 1f)
    val inv = 1f - u
    return points[0] * (inv * inv * inv) +
      points[1] * (3f * inv * inv * u) +
      points[2] * (3f * inv * u * u) +
      points[3] * (u * u * u)
  }

  private fun distanceToPolyline(point: Vec2, points: List<Vec2>): Float {
    var best = Float.POSITIVE_INFINITY
    for (i in points.indices) {
      val a = points[i]
      val b = points[(i + 1) % points.size]
      val ab = b - a
      val length2 = ab.dot(ab)
      val t = if (length2 <= 1e-6f) 0f else ((point - a).dot(ab) / length2).coerceIn(0f, 1f)
      val nearest = a + ab * t
      best = min(best, (point - nearest).length())
    }
    return best
  }

  private fun distanceSquared(a: Vec2, b: Vec2): Float {
    val dx = a.x - b.x
    val dy = a.y - b.y
    return dx * dx + dy * dy
  }

  private fun polygonCentroid(points: List<Vec2>): Vec2? {
    var twiceArea = 0f
    var cx = 0f
    var cy = 0f
    for (i in points.indices) {
      val a = points[i]
      val b = points[(i + 1) % points.size]
      val cross = a.x * b.y - b.x * a.y
      twiceArea += cross
      cx += (a.x + b.x) * cross
      cy += (a.y + b.y) * cross
    }
    if (!twiceArea.isFinite() || kotlin.math.abs(twiceArea) < 1e-3f) {
      val average = Vec2(points.sumOf { it.x.toDouble() }.toFloat() / points.size, points.sumOf { it.y.toDouble() }.toFloat() / points.size)
      return average.takeIf { it.isFinite() }
    }
    val centroid = Vec2(cx / (3f * twiceArea), cy / (3f * twiceArea))
    return centroid.takeIf { it.isFinite() }
  }

  private fun clampInside(point: Vec2, rect: PhotoFrameGeometry): Vec2 = Vec2(
    point.x.coerceIn(rect.leftPx + 0.5f, rect.rightPx - 0.5f),
    point.y.coerceIn(rect.topPx + 0.5f, rect.bottomPx - 0.5f),
  )
}
