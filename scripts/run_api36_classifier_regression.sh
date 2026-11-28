#!/usr/bin/env bash
set -u

report_dir="app/build/api36-instrumentation"
report_file="$report_dir/four_photo_results.json"
mkdir -p "$report_dir"

./gradlew :app:connectedDebugAndroidTest \
  -Pandroid.testInstrumentationRunnerArguments.class=com.yujian.fishmasklab.runtime.FishClassifierFourPhotoInstrumentationTest
test_status=$?

adb exec-out run-as com.yujian.fishmasklab \
  cat files/fish_classifier_regression/four_photo_results.json \
  > "$report_file" 2>/dev/null || true
adb logcat -d -s FishClassifierFourPhoto:I FishClassifierTrace:I \
  > "$report_dir/classifier-logcat.txt" 2>/dev/null || true

if [ ! -s "$report_file" ]; then
  printf '{"status":"NO_REPORT","testExitCode":%s}\n' "$test_status" > "$report_file"
  if [ "$test_status" -eq 0 ]; then
    test_status=1
  fi
fi

if [ "$test_status" -eq 0 ]; then
  python3 - "$report_file" <<'PY'
import json
import pathlib
import sys

report = json.loads(pathlib.Path(sys.argv[1]).read_text())
expected = {
    "preset_fish": "4f0bda4d423239352ccc6f453ec7c02349203929e9ffde15cb547c6572bb7933",
    "preset_catfish": "386bb6ac75cade6043c7b2a3cb965d779c7ca96efe703db9d1120a097d8ed763",
    "preset_snakehead": "b24ab3a0841ed437369b5c893d1e08dab7d05fa3ca1f56333367a60ff99d2269",
    "fish_crop": "fb4470a4ec1e330c312adc7c13220b75e80a1891ce612dc424df553ad635cf6a",
}
assert report["expectedFixtureCount"] == len(expected)
assert report["detectedCount"] == len(expected)
assert report["classifiedCount"] == len(expected)
assert report["modelSha256"] == "29c2f2fd1608178f023b8e35edf632c0dd685df4a7ae1c3562220a7352ccce18"
results = {item["fixtureId"]: item for item in report["results"]}
assert set(results) == set(expected)
for fixture_id, digest in expected.items():
    item = results[fixture_id]
    assert item["fixtureSha256"] == digest
    assert item["top1"]["displayNameZh"].strip()
print("PASS: 4 real Android YOLOX + TFLite fixture reports verified")
PY
  report_status=$?
  if [ "$report_status" -ne 0 ]; then
    test_status=$report_status
  fi
fi

exit "$test_status"
