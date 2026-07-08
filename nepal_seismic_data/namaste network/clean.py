import os

wave_dir = "waveforms"
empty = []
filled = []

for d in os.listdir(wave_dir):
    path = os.path.join(wave_dir, d)
    files = [f for f in os.listdir(path) if f.endswith(".mseed")]
    if files:
        filled.append((d, len(files)))
    else:
        empty.append(d)

print(f"Directories WITH waveforms : {len(filled)}")
print(f"Directories WITHOUT waveforms : {len(empty)}")
print(f"\nFirst 5 filled:")
for d, n in sorted(filled)[:5]:
    print(f"  {d} — {n} files")
print(f"\nFirst 5 empty:")
for d in sorted(empty)[:5]:
    print(f"  {d}")

# clean_empty.py
import os, shutil

wave_dir = "waveforms"
removed = 0
for d in os.listdir(wave_dir):
    path = os.path.join(wave_dir, d)
    files = [f for f in os.listdir(path) if f.endswith(".mseed")]
    if not files:
        shutil.rmtree(path)
        removed += 1
print(f"Removed {removed} empty directories. Kept {len(os.listdir(wave_dir))} events.")