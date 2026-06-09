"""
HEIC to JPEG Converter
----------------------
Converts all .heic camera images to .jpg for much faster training.
Creates a 'jpeg_images' subfolder with the same depth-folder structure.

Run from the "Tire Tread Depth" folder:
    python convert_heic.py
"""

import os
import sys
from PIL import Image

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    print("ERROR: pillow-heif not installed.")
    print("  Run:  pip install pillow-heif")
    sys.exit(1)

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_ROOT  = os.path.join(SCRIPT_DIR, "jpeg_images")
JPEG_QUALITY = 95   # 95 is near-lossless; file size is bigger but no visual quality loss

print(f"Source : {SCRIPT_DIR}")
print(f"Output : {OUTPUT_ROOT}")
print()

total_converted = 0
total_skipped   = 0
total_errors    = 0

for folder in sorted(os.listdir(SCRIPT_DIR)):
    src_folder = os.path.join(SCRIPT_DIR, folder)
    if not os.path.isdir(src_folder) or folder == "jpeg_images":
        continue
    try:
        float(folder.replace("-32", "").strip())
    except ValueError:
        continue  # not a depth folder (e.g. __pycache__)

    dst_folder = os.path.join(OUTPUT_ROOT, folder)
    os.makedirs(dst_folder, exist_ok=True)

    heic_files = [
        f for f in os.listdir(src_folder)
        if f.lower().endswith((".heic", ".heif"))
    ]

    if not heic_files:
        print(f"  {folder}: no HEIC files found, skipping")
        continue

    print(f"  {folder}: converting {len(heic_files)} files...", end="", flush=True)

    folder_converted = 0
    for filename in heic_files:
        src_path = os.path.join(src_folder, filename)
        dst_name = os.path.splitext(filename)[0] + ".jpg"
        dst_path = os.path.join(dst_folder, dst_name)

        if os.path.exists(dst_path):
            total_skipped += 1
            continue

        try:
            img = Image.open(src_path).convert("RGB")
            img.save(dst_path, "JPEG", quality=JPEG_QUALITY)
            folder_converted += 1
            total_converted  += 1
        except Exception as e:
            print(f"\n    WARNING: could not convert {filename}: {e}")
            total_errors += 1

    print(f" {folder_converted} new  ({total_skipped} already existed)")

print()
print(f"Done.")
print(f"  Converted : {total_converted}")
print(f"  Skipped   : {total_skipped}  (already existed, not re-converted)")
print(f"  Errors    : {total_errors}")
print(f"\nJPEG images saved to:  {OUTPUT_ROOT}")
