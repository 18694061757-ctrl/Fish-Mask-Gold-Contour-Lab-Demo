package com.yujian.fishmasklab.integration.orb.gl

import android.opengl.GLES30

/** GPU mesh wrapper; ownership stays with the creating renderer and release is GL-thread only. */
data class GlMesh(
  val vaoId: Int,
  val vboId: Int,
  val eboId: Int,
  val count: Int,
  val primitiveMode: Int = GLES30.GL_TRIANGLES,
) {
  fun draw() {
    if (vaoId == 0 || count <= 0) return
    GLES30.glBindVertexArray(vaoId)
    if (eboId != 0) GLES30.glDrawElements(primitiveMode, count, GLES30.GL_UNSIGNED_INT, 0)
    else GLES30.glDrawArrays(primitiveMode, 0, count)
    GLES30.glBindVertexArray(0)
  }

  fun release() {
    if (vaoId != 0) GLES30.glDeleteVertexArrays(1, intArrayOf(vaoId), 0)
    if (vboId != 0) GLES30.glDeleteBuffers(1, intArrayOf(vboId), 0)
    if (eboId != 0) GLES30.glDeleteBuffers(1, intArrayOf(eboId), 0)
  }
}
