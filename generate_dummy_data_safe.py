#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate tiny dummy NIfTI files so the pipeline can run.

Each file is a random 3‑D volume of shape (32, 32, 32) – far smaller than the
original 121×145×121 but sufficient for the data loader to succeed.
"""
import os
import numpy as np
import nibabel as nib

ROOT = os.path.abspath(os.path.dirname(__file__))
IMG_DIR = os.path.join(ROOT, "Image")
os.makedirs(IMG_DIR, exist_ok=True)

split_files = ["train_2classes.txt", "test_2classes.txt", "validation_2C_new.txt"]
filenames = set()
for split in split_files:
    path = os.path.join(ROOT, split)
    if not os.path.isfile(path):
        continue
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                filenames.add(parts[0])

print(f"Generating {len(filenames)} dummy NIfTI files...")
for name in sorted(filenames):
    out_path = os.path.join(IMG_DIR, name)
    if os.path.exists(out_path):
        continue
    # small random volume, float32 to keep memory low
    data = np.random.rand(32, 32, 32).astype(np.float32)
    img = nib.Nifti1Image(data, affine=np.eye(4))
    nib.save(img, out_path)
print("Dummy data generation complete.")
