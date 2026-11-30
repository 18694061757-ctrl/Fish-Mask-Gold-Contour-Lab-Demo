package com.yujian.fishmasklab.integration.orb.scene

/** Minimal, frozen subset of the V3 fidelity values consumed by the 3D volume shader. */
data class CoreVolumeFidelityConfig(
  val innerCavity: InnerCavity,
  val fluidVolume: FluidVolume,
  val outerGlass: OuterGlass,
  val sapphireValleys: SapphireValleys,
  val lighting: Lighting,
  val caustics: Caustics,
) {
  data class InnerCavity(
    val lensCenterX: Float = 0.1529f,
    val lensCenterY: Float = 0.336f,
    val lensCenterZ: Float = 0.16f,
    val lensRadiusX: Float = 0.3f,
    val lensRadiusY: Float = 0.1793f,
    val lensRadiusZ: Float = 0.39f,
    val lensWallThickness: Float = 0.047f,
    val cavityTintGain: Float = 0.14f,
    val cavityRimRefraction: Float = 0.752f,
    val upperGoldPenetration: Float = 0.86f,
  )

  data class FluidVolume(
    val width: Int = 256,
    val height: Int = 256,
    val depth: Int = 32,
    val foldNormalPerturbation: Float = 0.34f,
    val foldSpecularGain: Float = 0.42f,
    val foldRefraction: Float = 0.22f,
  )

  data class OuterGlass(
    val iorGlass: Float = 1.45f,
    val crownGoldStrength: Float = 0.4f,
    val upperHazeSuppress: Float = 0.8f,
  )

  data class SapphireValleys(
    val beerLambertR: Float = 2.6f,
    val beerLambertG: Float = 0.92f,
    val beerLambertB: Float = 0.42f,
  )

  data class Lighting(val volumeExposure: Float = 1.06f)
  data class Caustics(val causticIntensity: Float = 0.56f)

  companion object {
    val Default = CoreVolumeFidelityConfig(
      innerCavity = InnerCavity(),
      fluidVolume = FluidVolume(),
      outerGlass = OuterGlass(),
      sapphireValleys = SapphireValleys(),
      lighting = Lighting(),
      caustics = Caustics(),
    )
  }
}
