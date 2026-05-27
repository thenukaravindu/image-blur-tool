# Smart Photo Culling & Blur Tool

An intelligent photo culling tool that uses computer vision to scan, score, and select the best shots from a batch of images. It is especially tuned for action and sports photography.

## Features

- **Intelligence Culling**: Discards photos with no subject detected or poor exposure.
- **Dlib Facial Landmarks & Expression Analysis**:
  - Blinking detection (using Eye Aspect Ratio)
  - Smile estimation
  - Head orientation / looking-at-camera ratio
- **Sports & Action Prioritization**:
  - Ball detection using Hough Circles
  - Sharpness score (Laplacian variance to detect motion blur)
  - Action intensity detection (analyzing body aspect ratios using HOG)
  - Subject centering score
- **Automatic Clustering**: Identifies similar photos using perceptual image hashing (`imagehash`) and selects the single best photo from each group.
- **Auto Organization**: Moves duplicates, blinked-eyes photos, and rejected exposures to separate folders automatically.

## Requirements

Before running the tool, install the required Python libraries:

```bash
pip install opencv-python dlib numpy pillow scipy rawpy imagehash
```

*Note: installing `dlib` on Windows may require Visual Studio Build Tools with C++ desktop development package.*

## Model Setup

This tool requires the `shape_predictor_68_face_landmarks.dat` model file from dlib. 

Due to GitHub's file size limits, this large binary (~95 MB) is not committed to the repository. Please download it using the link below and place it in the project root directory:

- [Download shape_predictor_68_face_landmarks.dat](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) (Extract the `.bz2` archive to get the `.dat` file).

## How to Run

1. Open `main.py`.
2. Scroll to the bottom and update the source directory path to your photos directory:
   ```python
   process_smart_culling(r"C:\path\to\your\photos")
   ```
3. Run the script:
   ```bash
   python main.py
   ```
