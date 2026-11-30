package com.yujian.fishmasklab.integration.orb.task

import android.opengl.GLES30
import com.yujian.fishmasklab.integration.orb.gl.GlBufferUtils
import com.yujian.fishmasklab.integration.orb.gl.GlShaderProgram

/** Draws a short, generation-scoped water ribbon from the selected perimeter point to true contour. */
class FishEnergyBranchRenderer {
  private var program: GlShaderProgram? = null
  private var vao = 0
  private var vbo = 0

  fun init() {
    release()
    program = GlShaderProgram(VERTEX_SHADER, FRAGMENT_SHADER, "FishEnergyBranch")
    val vaos = IntArray(1)
    val vbos = IntArray(1)
    GLES30.glGenVertexArrays(1, vaos, 0)
    GLES30.glGenBuffers(1, vbos, 0)
    vao = vaos[0]
    vbo = vbos[0]
  }

  /** Returns true only after a complete branch reaches its real contour anchor. */
  fun draw(snapshot: FishEnergyBranchSnapshot, layout: TaskSceneLayoutSnapshot): Boolean {
    val shader = program ?: return false
    if (vao == 0 || vbo == 0 || !layout.isValid() || snapshot.curveControlPoints.size != 4) return false
    val progress = snapshot.branchProgress.coerceIn(0f, 1f)
    if (progress <= 0f) return false
    val segments = 48
    val visibleSegments = (segments * progress).toInt().coerceAtLeast(1)
    val strideFloats = 4
    val vertices = FloatArray((visibleSegments + 1) * 2 * strideFloats)
    val widthPx = 2.2f
    for (i in 0..visibleSegments) {
      val t = progress * i / visibleSegments.toFloat()
      val point = FishEnergyBranchGeometry.cubic(snapshot.curveControlPoints, t) ?: return false
      val before = FishEnergyBranchGeometry.cubic(snapshot.curveControlPoints, (t - 0.004f).coerceAtLeast(0f)) ?: point
      val after = FishEnergyBranchGeometry.cubic(snapshot.curveControlPoints, (t + 0.004f).coerceAtMost(1f)) ?: point
      val tangent = (after - before).normalized()
      val normal = Vec2(-tangent.y, tangent.x)
      val fade = (0.24f + 0.76f * t).coerceIn(0f, 1f)
      for (sideIndex in 0..1) {
        val side = if (sideIndex == 0) -1f else 1f
        val x = point.x + normal.x * widthPx * side
        val y = point.y + normal.y * widthPx * side
        val offset = (i * 2 + sideIndex) * strideFloats
        vertices[offset] = x / layout.surfaceWidthPx * 2f - 1f
        vertices[offset + 1] = 1f - y / layout.surfaceHeightPx * 2f
        vertices[offset + 2] = t
        vertices[offset + 3] = fade
      }
    }

    GLES30.glDisable(GLES30.GL_DEPTH_TEST)
    GLES30.glDepthMask(false)
    GLES30.glEnable(GLES30.GL_BLEND)
    GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)
    shader.use()
    GLES30.glBindVertexArray(vao)
    GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo)
    GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, vertices.size * 4, GlBufferUtils.toFloatBuffer(vertices), GLES30.GL_DYNAMIC_DRAW)
    val strideBytes = strideFloats * 4
    GLES30.glEnableVertexAttribArray(0)
    GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, strideBytes, 0)
    GLES30.glEnableVertexAttribArray(1)
    GLES30.glVertexAttribPointer(1, 1, GLES30.GL_FLOAT, false, strideBytes, 8)
    GLES30.glEnableVertexAttribArray(2)
    GLES30.glVertexAttribPointer(2, 1, GLES30.GL_FLOAT, false, strideBytes, 12)
    GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, vertices.size / strideFloats)
    GLES30.glBindVertexArray(0)
    GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
    GLES30.glDisable(GLES30.GL_BLEND)
    return snapshot.arrivalReached
  }

  fun release() {
    program?.release()
    program = null
    if (vao != 0) GLES30.glDeleteVertexArrays(1, intArrayOf(vao), 0)
    if (vbo != 0) GLES30.glDeleteBuffers(1, intArrayOf(vbo), 0)
    vao = 0
    vbo = 0
  }

  private companion object {
    const val VERTEX_SHADER = """
      #version 300 es
      layout(location=0) in vec2 aPosition;
      layout(location=1) in float aAlong;
      layout(location=2) in float aAlpha;
      out float vAlong;
      out float vAlpha;
      void main() { gl_Position = vec4(aPosition, 0.0, 1.0); vAlong = aAlong; vAlpha = aAlpha; }
    """
    const val FRAGMENT_SHADER = """
      #version 300 es
      precision mediump float;
      in float vAlong;
      in float vAlpha;
      out vec4 fragColor;
      void main() {
        vec3 ice = vec3(0.42, 0.91, 1.0);
        vec3 gold = vec3(1.0, 0.78, 0.35);
        float goldMix = smoothstep(0.62, 1.0, vAlong) * 0.54;
        fragColor = vec4(mix(ice, gold, goldMix), vAlpha * 0.82);
      }
    """
  }
}
