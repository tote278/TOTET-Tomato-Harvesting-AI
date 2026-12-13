# Stereo measurements and the camera frame

![Stereo and reprojection](figures/stereo.svg)

Intrinsics describe focal lengths fx, fy and principal point (cx,cy) in pixels for the configured resolution. Extrinsics describe the rigid transform between optical frames, including baseline B. Rectification uses the calibrated extrinsics and lens models to warp both images onto corresponding epipolar rows. Changing resolution or cropping requires consistent camera parameters. Windows requests the ZED SDK IMAGE coordinate system and metres. In the rectified left camera frame +X is image right, +Y down, +Z forward. [Camera](../harvest_ai/v5_rgbd/camera.py) · [Pixel inspection](../harvest_ai/v5_rgbd/geometry.py)

## Rectified projection on the Pi

StereoSGBM optimizes correspondence costs with smoothness constraints along several directions. For matched pixels on a rectified pair use disparity d = uL − uR in pixels (convert OpenCV fixed-point output by the matcher scale, typically 16). A right-to-left map uses the reverse convention: check that the forward and reverse displacement lead back to the starting pixel. Occlusion, textureless surfaces and specular highlights can invalidate a correspondence.

For horizontal rectification, equal rectified principal points and consistent units, Z = fB/d, X = (u−cx)Z/fx and Y = (v−cy)Z/fy. With B in metres, X,Y,Z are metres. Small d is highly sensitive to pixel errors. Use the calibrated Q for the actual profile: (a,b,c,w)ᵀ = Q(u,v,d,1)ᵀ and XYZ = (a/w,b/w,c/w). Q includes principal-point offsets and baseline sign. No numeric baseline or calibration is assumed here.

For ROI origin (l,t), a local pixel maps to (u+l,v+t) **before** applying full-frame Q. If left/right crop origins differ, d_global = d_local + l_left − l_right. The selected Pi implementation retains full-frame bidirectional matching; postchecks and XYZ projection can be restricted to target regions. Narrow-strip matching changed reconstructed positions by up to 0.792 m in replay and was discarded. This is a disagreement against baseline geometry, not absolute fruit metrology. [Pi measurements](EDGE_DEPLOYMENT.md) · [OpenCV stereo documentation](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

## From observed skeleton to 3D

Bind the trace to the observation frame, time, target, aligned XYZ field and mask digest. Keep finite points with valid depth on the observed pedicel path. Pixels inferred across a mask gap have no measured support there. Parameterize ordered points by path progress. Fit line and quadratic candidates with RANSAC using Euclidean residuals in metres, inspect inlier support, contiguous gaps and residual improvement. The implementation also estimates planar support. Differentiate the accepted curve locally and normalize its tangent; require depth support on both sides of the evaluation location. A good fit score alone cannot recover a gap at the tangent. [Fitter and fixtures](../experiments/fruit_guided_pedicel_v6/geometry_v62.py)

Fixture PASS demonstrates arithmetic and rejection handling. Real pedicel XYZ error, tangent angular error and repeatability require a calibrated physical reference and synchronized multi-view fruit observations. To express a point in robot coordinates a measured rigid transform T_robot←camera is needed; apply it to homogeneous coordinates, and rotate directions without translation. Hand–eye calibration, uncertainty and tool clearance remain PLANNED.
