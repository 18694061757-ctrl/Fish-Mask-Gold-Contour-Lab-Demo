# Recovery and Rebuild Report

Date: 2026-11-30 (Asia/Shanghai).

| Recovery source | Result | Evidence / disposition |
|---|---|---|
| Original Codex Work workspace | Not available in this executor | Fresh worktree at /workspace/scratch/debc550fb4e6/fish-mask; no prior task workspace mount or artifact was present. |
| Candidate Git commit f187300290e93100539ccebe3c8faa353acefafc | Not found | Current clone reflog contains only clone; git cat-file fails; fsck found no unreachable candidate; no fetched branch/ref contains it. No SHA was fabricated. |
| Original Resource ZIP | Not found | Known SHA a479456e5be5ce41b77da41f2e3246e7638fa8e83cffe403587add7bc312f802 is not present in accessible workspace or current repository. Rebuilt ZIP has a new SHA. |
| Original design files | Not found as files | Reconstructed from current locked source code and recovered references; do not describe as byte-restored. |
| Target/source GitHub Main | Available | Fish-Mask 3f7564d421ed922f604963d7475505c42fb5d25d; AI-Orb-Demo 3bdddf697a6286ab9fdc0495a0f0777dcc11dff0; both remotes re-fetched and matched. |
| High-fidelity source PNG | Recovered byte-for-byte | 1672×941 RGB, Git Blob fd65aae54cfb33c288053e7e5ac6a40e0dcf487d, SHA256 4c2c111c851782a740e10e9ae72340a6f1da7b12f83b9550ca6853fac2984a84; copied unchanged. |
| AI-Orb V1.3 resource ZIP | Recovered from source Main | 52,480,301 bytes; 304 entries; SHA256 15353563aa30b72e91ef28ce9fe987e113eb6eaafa4c7aeb4d6af1e8eec31ecd; ZIP CRC PASS. Its package source lock is old, so current Main dependencies were extracted instead of copying whole pack. |

No production Kotlin/model file changed. Current Android GL/GPU, true-mask energy branch, API36 surface lifecycle/Z order, KF01-KF06 rendering and real-device acceptance are NOT_TESTED.
