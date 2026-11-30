package com.yujian.fishmasklab.integration

import com.yujian.fishmasklab.domain.BoundaryTerminationReason
import com.yujian.fishmasklab.domain.ContourData
import com.yujian.fishmasklab.domain.ContourPoint
import com.yujian.fishmasklab.domain.ImageCoordinateMapper
import com.yujian.fishmasklab.integration.orb.task.FishEnergyBranchGeometry
import com.yujian.fishmasklab.integration.orb.task.PerimeterArcLengthTable
import com.yujian.fishmasklab.integration.orb.task.PerimeterPathGeometry
import com.yujian.fishmasklab.integration.orb.task.PerimeterSide
import com.yujian.fishmasklab.integration.orb.task.PhotoFrameGeometry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FishEnergyBranchGeometryTest {
  private val photo = PhotoFrameGeometry(0f, 0f, 400f, 200f, 18f)
  private val perimeter = PerimeterArcLengthTable(PerimeterPathGeometry(photo))
  private val mapper = ImageCoordinateMapper.create(1000, 500)

  @Test
  fun `branch starts at actual nearest perimeter and ends at a real contour vertex`() {
    val contour = contour(
      listOf(
        ContourPoint(930f, 180f), ContourPoint(970f, 180f),
        ContourPoint(970f, 230f), ContourPoint(930f, 230f),
      ),
    )

    val branch = FishEnergyBranchGeometry.create(
      layout = photo,
      perimeter = perimeter,
      contour = contour,
      mapper = mapper,
      photoGenerationId = 7L,
      contourIdentity = "7:mask-1",
      frameTimestampNs = 10L,
    )

    assertNotNull(branch)
    assertEquals(PerimeterSide.RIGHT, branch!!.sourcePerimeterSide)
    assertTrue(contour.simplifiedPoints.any { point ->
      kotlin.math.abs(branch.targetContourPosition.x - point.x * 0.4f) < 0.01f &&
        kotlin.math.abs(branch.targetContourPosition.y - point.y * 0.4f) < 0.01f
    })
    assertEquals(4, branch.curveControlPoints.size)
    assertTrue(branch.curveControlPoints.all { it.x in photo.leftPx..photo.rightPx && it.y in photo.topPx..photo.bottomPx })
    assertEquals(branch.targetContourPosition, FishEnergyBranchGeometry.cubic(branch.curveControlPoints, 1f))
  }

  @Test
  fun `open or non-finite contours fail closed`() {
    val open = contour(listOf(ContourPoint(100f, 100f), ContourPoint(120f, 100f), ContourPoint(110f, 120f)))
      .copy(traceClosed = false, terminationReason = BoundaryTerminationReason.MAX_STEPS)
    assertNull(FishEnergyBranchGeometry.create(photo, perimeter, open, mapper, 1L, "open", 1L))

    val invalid = contour(listOf(ContourPoint(Float.NaN, 100f), ContourPoint(120f, 100f), ContourPoint(110f, 120f)))
    assertNull(FishEnergyBranchGeometry.create(photo, perimeter, invalid, mapper, 1L, "invalid", 1L))
  }

  private fun contour(points: List<ContourPoint>) = ContourData(
    rawPoints = points,
    simplifiedPoints = points,
    startPoint = points.first(),
    bezierSegments = emptyList(),
    totalLength = 1f,
    rawPointCount = points.size,
    simplifiedPointCount = points.size,
    extractionTimeMs = 0L,
    traceClosed = true,
    terminationReason = BoundaryTerminationReason.RETURNED_TO_START,
  )
}
