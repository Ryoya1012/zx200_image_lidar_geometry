# zx200_image_lidar_geometry

Camera-LiDAR geometry processing package for ZX200.

This package estimates:

- Global 3D coordinates (E, N, H) from image pixels
- Real-world distances between two selected image points
- Local LiDAR planes associated with camera rays

using:

- Camera images
- Camera intrinsic parameters
- LiDAR point clouds
- Vehicle pose
- ROS 2 TF

## Current status

Version 0.1.0 is an experimental implementation validated with ZX200 data.

Implemented functions include:

- Camera pixel to 3D camera ray conversion
- Camera/LiDAR/world coordinate transformation
- Camera-LiDAR timestamp correction
- Multi-frame LiDAR integration
- Local plane estimation using RANSAC
- Ray-plane intersection
- Global coordinate estimation
- Two-point real-world distance measurement
- Precision zoom UI for pixel selection

## Current validation

The current implementation has demonstrated:

- Global coordinate estimation from arbitrary image pixels
- Local dimensional measurement for targets on approximately planar surfaces
- Measurement of mm-to-cm-scale targets using image and LiDAR geometry

Absolute global-coordinate accuracy and dimensional measurement accuracy are still under evaluation.

## Environment

- Ubuntu 24.04
- ROS 2 Jazzy
- Python 3
- OpenCV
- NumPy
- rosbag2_py

## License

Apache-2.0
