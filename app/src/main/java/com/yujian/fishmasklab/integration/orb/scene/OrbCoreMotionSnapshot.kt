package com.yujian.fishmasklab.integration.orb.scene

import com.yujian.fishmasklab.integration.orb.geometry.Vec3
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** Immutable core motion values bridged from the single Water World timeline. */
data class OrbCoreMotionSnapshot(
  val simTimeSec: Double,
  val outerGlassScaleX: Float = 1f,
  val outerGlassScaleY: Float = 1f,
  val outerGlassScaleZ: Float = 1f,
  val outerGlassYawDeg: Float = 0f,
  val outerGlassPitchDeg: Float = 0f,
  val outerGlassRollDeg: Float = 0f,
  val coreRotationAxis: Vec3,
  val coreRotationAngleDeg: Float,
  val coreAngularVelocityDegPerSec: Float,
  val coreRotationMat3: FloatArray,
  val fluidPhase: Float,
  val meniscusPhase: Float,
  val causticsPhase: Float,
  val ribbonTimeSec: Float,
  val secondaryOpticsPhase: Float,
)

/** Small pure-math subset retained from the excluded standalone AI Orb motion controller. */
object OrbCoreMotionMath {
  fun buildAxisAngleMat3(axis: Vec3, angleRad: Float): FloatArray {
    val magnitude = sqrt((axis.x * axis.x + axis.y * axis.y + axis.z * axis.z).toDouble()).toFloat()
    require(magnitude.isFinite() && magnitude > 1e-6f) { "Core rotation axis must be finite and non-zero" }
    require(angleRad.isFinite()) { "Core rotation angle must be finite" }
    val x = axis.x / magnitude
    val y = axis.y / magnitude
    val z = axis.z / magnitude
    val c = cos(angleRad)
    val s = sin(angleRad)
    val t = 1f - c
    return floatArrayOf(
      t * x * x + c, t * x * y + s * z, t * x * z - s * y,
      t * x * y - s * z, t * y * y + c, t * y * z + s * x,
      t * x * z + s * y, t * y * z - s * x, t * z * z + c,
    )
  }
}
