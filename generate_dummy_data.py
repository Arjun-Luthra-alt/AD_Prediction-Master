#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate dummy NIfTI MRI files for the AD_Prediction project.
The dataset split files (train_2classes.txt, test_2classes.txt, validation_2C_new.txt)
list filenames like "033_S_1283.nii". This script creates a minimal
random 3‑D volume (shape 121×145×121) for each entry and saves it under the
`Image` directory so that the data loaders can read them without error.
"""
import os
import numpy as np
import nibabel as nib

# Project root
ROOT = os.path.abspath(os.path.dirname(__file__))
IMG_DIR = os.path.join(ROOT, "Image")
os.makedirs(IMG_DIR, exist_ok=True)

# Files that contain the list of image names (one per line, "filename label")
split_files = [
    "train_2classes.txt",
    "test_2classes.txt",
    "validation_2C_new.txt",
]

# Collect unique filenames
filenames = set()
for split in split_files:
    split_path = os.path.join(ROOT, split)
    if not os.path.isfile(split_path):
        continue
    with open(split_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 1:
                filenames.add(parts[0])

print(f"Generating dummy data for {len(filenames)} files...")
for name in sorted(filenames):
    out_path = os.path.join(IMG_DIR, name)
    if os.path.exists(out_path):
        continue  # skip if already exists
    # Create a random volume; dtype float32 matches typical MRI storage
    data = np.random.rand(121, 145, 121).astype(np.float32)
    img = nib.Nifti1Image(data, affine=np.eye(4))
    nib.save(img, out_path)
print("Dummy data generation complete.")
