# Render Graph Contract V1

Single owner: adapt Tab2WaterWorldSceneRenderer and Tab2WaterWorldCanvas to one GLES 3 host. Do not mount independent AIOrbScene beside it. WaterWorldStaticRenderer owns one shell, water depth, ecology and Resident front/back. OrbFluidVolumeRenderer.drawVolumeOnly is called only in WATER_INTERIOR and emits no second shell. Existing Compose FishContourGlowCanvas and status/actions remain above the GL area. API36 Z-order is NOT_TESTED.

| Order | Pass | Owner | Inputs/outputs | GL state | thread/lifecycle |
|---|---|---|---|---|---|
|1|Underwater background|Tab2UnderwaterBackgroundRenderer|full viewport to framebuffer|opaque background, depth off per renderer|GL thread; release on GL thread|
|2|Water World scene|WaterWorldStaticRenderer, 11-pass graph|Orb viewport/FBO|source draw binding owns blend/depth|GL thread; cache-staged assets|
|3|Orb volume|OrbFluidVolumeRenderer.drawVolumeOnly|WATER_INTERIOR attachment|source volume shader state|GL thread; no shell|
|4|Task Energy ribbons|TaskEnergyRibbonRenderer|Orb origin to photo bottom contact|source shader alpha contract|GL thread; immutable shared snapshot|
|5|User photo|PhotoTextureRenderer adaptation|borrowed ViewModel Bitmap to texture|source photo material|upload GL thread; ViewModel retains ownership|
|6|Refraction snapshot|PerimeterWaterLightRenderer|photo/background snapshot RGBA8|capture before perimeter pass|GL thread; resize/recreate on surface|
|7|Perimeter L1-L4|PerimeterWaterLightRenderer|live rounded frame and arc table|source Tab2V22 materials|GL thread; no duplicate border shader|
|8|Fish Energy Branch|new P0-02 component|live perimeter to true contour|same water material, photo interior clip|GL thread; immutable snapshot|
|9|True contour|existing FishContourGlowCanvas|Compose fitted photo rect|existing Canvas Paints|UI/Compose thread; real draw receipt|
|10|Status/actions|existing Compose UI|safe area|Compose-owned|UI thread|

Water World named passes: 01_BACKGROUND, 02_RESIDENT_BACK, 03_SPHERE_BACK, 04_WATER_INTERIOR, 05_FAR_ECOLOGY, 06_LIGHTING, 07_FISH, 08_NEAR_ECOLOGY, 09_SPHERE_FRONT, 10_RESIDENT_FRONT, 11_FINAL_COMPOSITE. Five optical nodes are source-owned. Resolve exact blend/depth/alpha from source shaders/bindings during port; this contract does not invent global GL state.

Create all textures/programs/FBOs/buffers on GL thread. Pause freezes shared clock; dispose/context loss releases on GL thread; new context stages/reuploads. Actual GPU and Surface/Compose lifecycle are NOT_TESTED.
