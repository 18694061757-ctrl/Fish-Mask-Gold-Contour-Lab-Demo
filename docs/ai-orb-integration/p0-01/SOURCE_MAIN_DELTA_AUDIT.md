# AI-Orb-Demo Main Delta Audit

Previously known Main: `614f25495e22175526e68e84ec1ca32fc3707e16`. Re-fetched current Main: `75929bff405e68c19a19151dae1bc1631638bb33`.

Commits since the previous known lock:
```
75929bff405e68c19a19151dae1bc1631638bb33	3bdddf697a6286ab9fdc0495a0f0777dcc11dff0	fix: make API36 SDK package verification resilient
3bdddf697a6286ab9fdc0495a0f0777dcc11dff0	614f25495e22175526e68e84ec1ca32fc3707e16	fix: close P0-01 API36 evidence validation
```

Changed paths (status and path from Git):
```
M	.github/workflows/tab3-transition-p0-01-api36.yml
M	app/src/androidTest/java/com/example/waterworld/TransitionMaskCaptureGpuTest.kt
A	app/src/androidTest/java/com/example/waterworld/TransitionMaskDiagnosticContractTest.kt
M	app/src/main/java/com/example/orb/scene/OrbFluidVolumeRenderer.kt
M	app/src/main/java/com/example/waterworld/TransitionMaskCapture.kt
M	app/src/main/java/com/example/waterworld/WaterWorldPreviewActivity.kt
M	app/src/main/java/com/example/waterworld/WaterWorldRenderTargetPool.kt
M	app/src/main/java/com/example/waterworld/WaterWorldShaders.kt
M	app/src/main/java/com/example/waterworld/WaterWorldStaticRenderer.kt
M	tools/tab3_transition/build_phase1_package.py
M	tools/tab3_transition/process_gpu_evidence.py
```

The source update includes commit `3bdddf697a6286ab9fdc0495a0f0777dcc11dff0` (`fix: close P0-01 API36 evidence validation`), adding diagnostic mask capture, readback/GL-state validation, and GPU renderer classification/telemetry. Its changed Orb/Water World files (`OrbFluidVolumeRenderer.kt`, `WaterWorldStaticRenderer.kt`, `WaterWorldShaders.kt`, `WaterWorldRenderTargetPool.kt`, `TransitionMaskCapture.kt`, `WaterWorldPreviewActivity.kt`) are included from current Main blobs with regenerated source hashes. The latest Main commit `75929bff405e68c19a19151dae1bc1631638bb33` changes only `.github/workflows/tab3-transition-p0-01-api36.yml`; it does not alter selected runtime source or assets. The source diffs do not change model assets, normal scene draw ownership, Task Energy, or perimeter runtime. This delta is audited, not runtime-tested by this design archive.
