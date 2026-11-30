# AI-Orb-Demo Reuse Audit V1

Locked source Main: 3bdddf697a6286ab9fdc0495a0f0777dcc11dff0. Historical source pack was available and CRC-checked, but it records a different package source HEAD d2a455d01e9af89a2acb99f387c9a47181428a67. This package instead hashes each source file against current Main. Per-file symbols, blob, imports and target path are in SOURCE_MIGRATION_MAP_V1.csv/json.

| capability | source implementation | decision | ownership |
|---|---|---|---|
| Main fusion scene | Tab2WaterWorldSceneRenderer | ADAPT | single target GL renderer; replace URI loading with ViewModel Bitmap |
| Android host | Tab2WaterWorldCanvas | ADAPT | isolated GLES3 surface and lifecycle pattern |
| Water World | WaterWorldStaticRenderer, graph, staging, motion | ADAPT | one shell, 11 passes, five optics, ecology and front/back occlusion |
| 3D core | OrbFluidVolumeRenderer.drawVolumeOnly | ADAPT | WATER_INTERIOR subpass only |
| Task Energy | Controller, Geometry, RibbonRenderer, TaskWaterLightShaders | ADAPT | four source-to-photo streams and actual milestone events |
| perimeter | PerimeterWaterLightRenderer/path/arc table | ADAPT | V2 L1-L4/refraction, no new duplicate border |
| independent full Orb | AIOrbScene/Core and satellites | EXCLUDE | would duplicate shell/volume; audit snapshot only |
| fish branch | absent in source | NEW | live perimeter to real contour |
| target contour/reveal | current Fish-Mask | DIRECT protected | Canvas, receipt, stability and classifier policy |

Current source build stages Water World archive, Work1.5 geometry/scene graph, Work3 motion profile and 12 selected members from perimeter ZIP. The source Main Gradle task copies the Water World archive subtree broadly; P0-02 must ensure reference-only/preview items are not in APK.
