"""
Step 2 — Clean empty waveform directories from previous download
Run this AFTER step1, BEFORE step3.
Removes the 288 empty folders so the waveforms/ directory is clean.
"""

import os
import shutil

WAVE_DIR = "waveforms"

if not os.path.exists(WAVE_DIR):
    print(f"  '{WAVE_DIR}' folder not found. Nothing to clean.")
    exit()

empty   = []
filled  = []

for d in os.listdir(WAVE_DIR):
    path  = os.path.join(WAVE_DIR, d)
    if not os.path.isdir(path):
        continue
    files = [f for f in os.listdir(path) if f.endswith(".mseed")]
    if files:
        filled.append(d)
    else:
        empty.append(d)

print("=" * 55)
print("BEFORE CLEANING")
print(f"  Directories with waveforms    : {len(filled)}")
print(f"  Directories WITHOUT waveforms : {len(empty)}")
print("=" * 55)

if not empty:
    print("  Nothing to clean.")
else:
    confirm = input(f"\n  Delete {len(empty)} empty directories? (yes/no): ").strip().lower()
    if confirm == "yes":
        for d in empty:
            shutil.rmtree(os.path.join(WAVE_DIR, d))
        print(f"\n  Removed {len(empty)} empty directories.")
        print(f"  Kept    {len(filled)} directories with waveforms.")
    else:
        print("  Cancelled. Nothing deleted.")

print("=" * 55)
print("Ready for step3_redownload.py")