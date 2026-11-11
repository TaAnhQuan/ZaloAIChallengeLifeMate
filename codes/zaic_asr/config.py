"""Defaults shared by ASR commands without importing model dependencies."""

MODEL_ID = "vinai/PhoWhisper-medium"
# Pinned commit of MODEL_ID (last modified 2024-11-12). Used when ASR() is built from a hub id.
# Switched from vinai/PhoWhisper-small (a86b604c346caf7148c37512eafe783a16420adb) on 2026-11-07: transcripts in
# asr_output/ and reports/validation-asr-v1 were produced by the small model and are not comparable.
REVISION = "55a7e3eb6c906de891f8f06a107754427dd3be79"
