#!/usr/bin/env python3
"""Validate the P0-01 locked runtime asset closure and optionally its APK copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACK = ROOT / "docs/ai-orb-integration/p0-01/FISH_MASK_AI_ORB_P0_01_RESOURCE_PACK_V1.zip"
PACK_SHA256 = "e75b3a334e2e1b33412e1e31676f9cc622bd5c59c308fd0b9e4af7912d49e658"
ASSET_MANIFEST = ROOT / "docs/ai-orb-integration/p0-01/RUNTIME_RESOURCE_MANIFEST_V1.json"
PACK_PREFIX = "FISH_MASK_AI_ORB_P0_01_RESOURCE_PACK_V1/"
REFERENCE_ASSET = "models/水光触达鱼体：水下生态轨迹.png"
MODEL_SHA256 = {
    "models/fish_detector_yolox_nano_v0_1.onnx": "98257b953b0e9f8aa673572fe4a9749a730ed8a2c014a42b7c492a0e3592c9a1",
    "models/slimsam/onnx/vision_encoder_quantized.onnx": "cce23c7b2e5d4f330932738fb67ba518e04b0d99ccdd1cccd22a7da4e01f2971",
    "models/slimsam/onnx/prompt_encoder_mask_decoder_quantized.onnx": "cb90b279f549d2cab7fd6e20c38522438c65d84bdcca3d2a764cff7d857fdce2",
    "models/fish_classifier_v0_2.tflite": "29c2f2fd1608178f023b8e35edf632c0dd685df4a7ae1c3562220a7352ccce18",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def runtime_entries(manifest: dict) -> list[dict]:
    selected = []
    for item in manifest["resources"]:
        role = item.get("resource_role")
        dest = item.get("destination_path") or ""
        if role == "RUNTIME_REQUIRED" or (
            role == "RUNTIME_OPTIONAL"
            and pathlib.PurePosixPath(dest).name not in {"MASTER_FIDELITY_V32.json", "SHA256SUMS"}
        ):
            selected.append(item)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apk", type=pathlib.Path)
    args = parser.parse_args()

    assert sha256(PACK.read_bytes()) == PACK_SHA256, "P0-01 Resource ZIP SHA256 changed"
    manifest = json.loads(ASSET_MANIFEST.read_text(encoding="utf-8"))
    entries = runtime_entries(manifest)
    assert len(entries) == 180, f"runtime closure size={len(entries)} expected=180"

    with zipfile.ZipFile(PACK) as pack:
        for item in entries:
            destination = item["destination_path"].removeprefix("03_RUNTIME_ASSETS/")
            member = PACK_PREFIX + item["destination_path"]
            assert member in pack.namelist(), f"resource ZIP missing {member}"
            payload = pack.read(member)
            assert payload, f"empty resource: {destination}"
            assert sha256(payload) == item["sha256"], f"resource pack checksum mismatch: {destination}"
            local = ROOT / "app/src/main/assets" / destination
            assert local.is_file(), f"APK runtime asset missing: {local}"
            assert local.stat().st_size > 0, f"empty APK runtime asset: {local}"
            assert sha256(local.read_bytes()) == item["sha256"], f"APK source asset checksum mismatch: {destination}"

    for rel, expected in MODEL_SHA256.items():
        path = ROOT / "app/src/main/assets" / rel
        assert path.is_file(), f"model asset missing: {rel}"
        assert sha256(path.read_bytes()) == expected, f"model SHA256 mismatch: {rel}"
    assert not (ROOT / "app/src/main/assets" / REFERENCE_ASSET).exists(), "reference-only high-fidelity image must not be packaged"

    perimeter_manifest = json.loads((ROOT / "app/src/main/assets/perimeter/manifest.json").read_text())
    assert perimeter_manifest["schema_version"] == "fish-mask-perimeter-assets-v1"
    for relative, record in perimeter_manifest["files"].items():
        payload = (ROOT / "app/src/main/assets" / record["asset_path"]).read_bytes()
        assert sha256(payload) == record["sha256"], f"perimeter runtime manifest mismatch: {relative}"

    if args.apk:
        with zipfile.ZipFile(args.apk) as apk:
            names = set(apk.namelist())
            for item in entries:
                destination = item["destination_path"].removeprefix("03_RUNTIME_ASSETS/")
                apk_path = f"assets/{destination}"
                assert apk_path in names, f"APK missing runtime asset {apk_path}"
                assert sha256(apk.read(apk_path)) == item["sha256"], f"APK asset SHA256 mismatch: {apk_path}"
            for rel, expected in MODEL_SHA256.items():
                apk_path = f"assets/{rel}"
                assert apk_path in names, f"APK missing model {apk_path}"
                assert sha256(apk.read(apk_path)) == expected, f"APK model SHA256 mismatch: {apk_path}"
            assert f"assets/{REFERENCE_ASSET}" not in names, "reference-only high-fidelity image was packaged"
            assert "lib/arm64-v8a/libonnxruntime.so" in names
            assert "lib/arm64-v8a/libonnxruntime4j_jni.so" in names

    print(f"PASS: locked runtime assets={len(entries)}, model assets={len(MODEL_SHA256)}")
    if args.apk:
        print(f"PASS: APK asset closure verified: {args.apk}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AssertionError, KeyError, OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        raise SystemExit(1)
