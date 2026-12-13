# Hardware architecture

![Physical interface overview](figures/hardware.svg)

| Environment | Data path | What was measured |
|---|---|---|
| Windows research laptop | ZED 2 over USB → ZED SDK → left and right RGB, depth and XYZ → RTX 3060 Laptop GPU (6 GiB) inference → browser | V5.4 live throughput, GPU memory and latency. V6 segmentation and ROI evaluation are offline development runs. |
| Raspberry Pi 5 edge | ZED 2 over USB → OpenCV rectified stereo on the host. Pi exchanges model tensors with Hailo-8L over PCIe. Browser dashboard via LAN. LCD 1602 via I²C. | V5.3.3 live full RGB-D + Hailo. V5.3.5 and V5.3.6 replay timings on the physical edge runtime. |

The camera belongs to one capture worker in a session. On Windows the ZED SDK supplies metric depth in the rectified camera frame. On Pi the host performs stereo matching. The Hailo device runs supported neural graphs while the host schedules, decodes, validates XYZ and renders. The chart depicts two alternative camera connections. A replay frame arriving at capture cadence does not measure the USB camera’s live end-to-end rate.

No verified hand–eye calibration, robot controller integration, cutter geometry, wiring pinout or power design is included in the hardware record. See [edge measurements](EDGE_DEPLOYMENT.md) and [coordinate conventions](RGBD_GEOMETRY.md).
