# Image Stitching using SIFT + RANSAC

### CSL7360  Computer Vision

## 1. Overview

This project implements a complete panorama stitching pipeline using classical computer vision techniques:

- Cylindrical Projection
- SIFT Feature Detection & Description
- Feature Matching with Lowe’s Ratio Test
- Homography Estimation using RANSAC
- Warping into a Common Frame
- Seam Reduction using Feather Blending
- Automatic Cropping of Valid Panorama Region

The project also compares:

> **Naive Direct Overlay Stitching vs Final Processed Panorama**
> 

to demonstrate the importance of blending and seam handling.

## 2. 📂 Repository Structure

```
.
├── codebase_feather_rect.ipynb# FINAL version (recommended to run)
├── codebase_feather.ipynb# Intermediate feather blending version
├── codebase_feather.py# Python script version (intermediate)
├── codebase_alpha.ipynb# Earlier alpha blending attempt
├── codebase_alpha.py# Python script version (earlier)
├── img_1.jpg
├── img2.jpg
├── img3.jpg
└── README.md
```

## 3. Final Code to Run

### 📘 `codebase_feather_rect.ipynb`

This is the **final and most refined implementation**.

It includes:

- Cylindrical warping (inverse mapping + bilinear interpolation)
- SIFT feature extraction (max 4000 features)
- Brute-force KNN matching
- Lowe’s ratio test (0.75 threshold)
- RANSAC-based homography estimation
- Warping into a common panorama frame
- Naive overlay stitching
- Feather blending using distance transform
- Gain compensation for brightness matching
- Largest rectangle cropping to remove black borders
- Side-by-side comparison output

This notebook produces:

- Feature match visualizations
- Naive panorama
- Blended panorama
- Final comparison image

## 4. Previous Versions (Stepping Stones)

These files represent earlier stages of development:

### 🔹 `codebase_alpha.ipynb` / `codebase_alpha.py`

- Used alpha blending approach
- Basic seam smoothing
- No rectangular cropping
- Visible seam artifacts

### 🔹 `codebase_feather.ipynb` / `codebase_feather.py`

- Introduced distance-transform feather blending
- Improved seam smoothness
- Did not include largest-rectangle cropping

These versions were important for iterative refinement but are not the final submission version.

## 5. Required Input Images

The following images must be present in the same directory as the notebook:

```
img_1.jpg
img2.jpg
img3.jpg
```

They are stitched in the following order:

```
Left  →  Center  →Right
```

The final version (`codebase_feather_rect.ipynb`) is configured to use these filenames directly.

## 6. ▶️ How to Run

1. Install dependencies:
    
    ```
    pip install opencv-python numpy matplotlib
    ```
    
2. Open:
    
    ```
    codebase_feather_rect.ipynb
    ```
    
3. Run all cells sequentially.

Outputs will be displayed inline and final images will be saved as:

```
final_panorama.jpg
comparison_report.jpg
```

## 7. Key Implementation Highlights

### Cylindrical Projection

Reduces perspective distortion caused by camera rotation.

### SIFT + RANSAC

Ensures robust geometric alignment by:

- Detecting distinctive features
- Rejecting incorrect matches
- Estimating accurate homographies

### Feather Blending

Uses distance transform to compute smooth weights in overlapping regions, reducing seam visibility.

### Gain Compensation

Matches mean intensity in overlapping regions to reduce exposure mismatch.

### Largest Rectangle Cropping

Removes black borders automatically after warping.

## 8. 📊 Results

The comparison between:

- **Naive Overlay**
- **Feather Blended + Cropped Panorama**

clearly demonstrates:

- Reduced seam visibility
- Better exposure consistency
- Improved visual continuity
- Clean rectangular output

## 9. Extensibility

The current implementation stitches 3 images.

It can be extended to:

- N-image stitching
- Multi-band blending
- Automatic focal length estimation
- Exposure compensation models

## 10. 📌 Notes

- Image resizing is used to reduce computational load.
- Up to 4000 SIFT features are extracted per image.
- Homography estimation requires at least 4 correspondences.
- RANSAC threshold is set to 5 pixels.
