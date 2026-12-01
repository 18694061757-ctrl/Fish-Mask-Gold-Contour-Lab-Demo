package com.yujian.fishmasklab.integration.orb.task

/** Render-only diagnostic modes shared by the migrated Task Energy and perimeter passes. */
enum class TaskVisualDebugMode(val shaderDebugId: Int, val shortLabel: String) {
  NORMAL(0, "Normal"),
  GEOMETRY_MAGENTA(1, "Magenta"),
  ALPHA_HEATMAP(2, "Alpha"),
}

/** Debug switches do not change the Task Energy timeline or its events. */
data class TaskRenderDebugOptions(
  val mode: TaskVisualDebugMode = TaskVisualDebugMode.NORMAL,
  val showMainStream: Boolean = true,
  val showSecondaryStreams: Boolean = true,
  val showL1: Boolean = true,
  val showL2: Boolean = true,
  val showL3: Boolean = true,
  val showL4: Boolean = true,
) {
  val isTaskEnergyEnabled: Boolean get() = showMainStream || showSecondaryStreams
  val isPerimeterEnabled: Boolean get() = showL1 || showL2 || showL3 || showL4

  companion object {
    val Default = TaskRenderDebugOptions()
  }
}
