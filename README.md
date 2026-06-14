# Multi-Object Detection and Tracking Using Optical Flow

**Course:** CST 544 – Artificial Intelligence in Computer Vision  
**Week:** 5  
**Dataset:** UCF-101 Action Recognition – TennisSwing Class  

---

## Project Overview

This project implements classical multi-object detection and tracking using sparse optical flow on a short sports video clip. The application loads a UCF-101 TennisSwing video, detects stable corner feature points in the first frame, and tracks those points across every subsequent frame using the Lucas-Kanade method. Each tracked point is assigned a unique integer ID, and its full motion path is drawn as a colored trajectory line. No deep learning, neural networks, or pre-trained models are used.

---

## Dataset

**UCF-101 Action Recognition Dataset**  
University of Central Florida – Center for Research in Computer Vision  
[https://www.crcv.ucf.edu/data/UCF101.php](https://www.crcv.ucf.edu/data/UCF101.php)

- **Class used:** TennisSwing  
- **Clip used:** `v_TennisSwing_g01_c01.avi` (renamed to `input_video.mp4`)  
- **Resolution:** 320 × 240 pixels  
- **Frame rate:** 29.97 fps  
- **Total frames:** 77 (~2.6 seconds)  

UCF-101 is a benchmark action recognition dataset containing 13,320 video clips across 101 human action categories. All clips are recorded in realistic, unconstrained environments.

---

## Goal

Track multiple moving feature points across the frames of a sports video using only classical computer vision techniques, visualize each point's full motion path, and save the annotated output as a video, screenshots, and a trajectory plot.

---

## Methods

### 1. Grayscale Conversion
Each frame is converted from BGR color to grayscale using `cv2.cvtColor` before any processing. Optical flow and corner detection both operate on single-channel grayscale images because they rely on pixel intensity gradients, not color information.

### 2. Shi-Tomasi Corner Detection
`cv2.goodFeaturesToTrack` detects up to 100 strong corner keypoints in the first frame. Corners are used because they have well-defined gradients in two directions, making them stable and trackable across frames.

| Parameter | Value | Purpose |
|---|---|---|
| `maxCorners` | 100 | Maximum number of points to detect |
| `qualityLevel` | 0.3 | Minimum quality score relative to the strongest corner |
| `minDistance` | 7 | Minimum pixel distance between detected points |
| `blockSize` | 7 | Neighbourhood size for computing the corner response |

### 3. Lucas-Kanade Sparse Optical Flow
`cv2.calcOpticalFlowPyrLK` propagates each tracked point from frame N to frame N+1 by solving the Lucas-Kanade equations within a local search window. A status vector is returned for each point: `status == 1` means the point was successfully tracked; `status == 0` means it was lost and is removed.

| Parameter | Value | Purpose |
|---|---|---|
| `winSize` | (15, 15) | Pixel search window at each pyramid level |
| `maxLevel` | 2 | Number of image pyramid levels for handling larger motion |
| Termination | 10 iterations or ε < 0.03 | Stops iteration when motion estimate converges |

New feature points are re-detected every 30 frames and when the tracked count drops below 10, to keep the tracker populated throughout the clip.

### 4. Unique Object ID Assignment
Every feature point detected at any point during the video receives the next available integer ID, starting from 0. IDs are never recycled — once a point is lost it retires its ID permanently. This allows each line in the trajectory plot to represent one physically distinct tracked location.

### 5. Trajectory Visualization
Each frame's tracked positions are accumulated in a per-ID history dictionary. Trajectory lines are drawn on a persistent overlay mask using `cv2.line` and blended with each video frame using `cv2.add`. A final Matplotlib plot renders every track's complete path on a dark canvas, with one color per unique ID.

---

## Requirements

Python 3.8 or later is required. Install the following libraries before running:

```
pip install opencv-python numpy matplotlib
```

| Library | Purpose |
|---|---|
| `opencv-python` | Video I/O, grayscale conversion, corner detection, optical flow, drawing |
| `numpy` | Array operations, point filtering, color generation |
| `matplotlib` | Trajectory plot rendering and saving |

---

## How to Run

1. Place `input_video.mp4` (your TennisSwing clip) in the same folder as the script.
2. Open a terminal in that folder.
3. Run:

```
python tennis_optical_flow.py
```

To use a different video file, pass its path as an argument:

```
python tennis_optical_flow.py path\to\your_video.mp4
```

All output files are written to the `output/` folder, which is created automatically.

---

## Output Files

| File | Description |
|---|---|
| `output/tracked_output.mp4` | Full annotated video with circles, ID labels, trajectory lines, and a frame counter HUD |
| `output/first_frame_keypoints.png` | Frame 1 showing initial Shi-Tomasi detections with IDs |
| `output/middle_frame_tracking.png` | Mid-clip frame showing accumulated trajectory lines and active IDs |
| `output/final_frame_tracking.png` | Last frame showing the complete trajectory overlay |
| `output/trajectory_plot.png` | Matplotlib plot of every tracked point's full motion path |

---

## Expected Results

Running the script on the TennisSwing clip produces the following output:

```
FPS          : 29.97
Total frames : 77
Initial keypoints detected: 20
Tracked points at mid-frame (38): 22
Total unique IDs : 22
```

The trajectory plot shows colored motion paths concentrated around the player's body and racket. Shorter paths near the edges of the frame correspond to background corners on the court and net. The annotated video shows each tracked point labeled with its integer ID and a colored trail marking its movement over time.

---

## Limitations

- **No re-identification after occlusion.** If a tracked point disappears (due to fast motion, blur, or leaving the frame) and reappears later, it receives a new ID rather than recovering its original one. A Hungarian algorithm or IoU-based re-association could address this.
- **Feature-point tracking only.** The script tracks corner keypoints detected by Shi-Tomasi, not semantic objects such as the player, racket, or ball. The feature points happen to cluster on high-contrast regions of the scene but do not carry object-level meaning.
- **No motion filtering.** Points on static background regions (court lines, net) are detected and tracked alongside moving foreground points. Foreground/background separation would require a background subtraction step.
- **Short clip.** The UCF-101 TennisSwing clip is 77 frames (~2.6 seconds), which limits the length and complexity of visible trajectories.

---

## References

Bouguet, J.-Y. (2001). *Pyramidal implementation of the Lucas-Kanade feature tracker: Description of the algorithm*. Intel Corporation Microprocessor Research Labs.

Lucas, B. D., & Kanade, T. (1981). An iterative image registration technique with an application to stereo vision. *Proceedings of the 7th International Joint Conference on Artificial Intelligence (IJCAI)*, 674–679.

OpenCV. (2024). *Optical flow* [Documentation]. https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html

Shi, J., & Tomasi, C. (1994). Good features to track. *Proceedings of IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 593–600. https://doi.org/10.1109/CVPR.1994.323794

Soomro, K., Zamir, A. R., & Shah, M. (2012). *UCF101: A dataset of 101 human actions classes from videos in the wild* (CRCV-TR-12-01). University of Central Florida, Center for Research in Computer Vision. https://arxiv.org/abs/1212.0402
