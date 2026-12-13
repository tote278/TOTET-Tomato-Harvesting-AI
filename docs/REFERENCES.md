# Sources and interpretation

## Fruit localization and picking geometry

**Wang Yong, Xu Shunfa and Cheng Konghao (2025).** “YOLOv8-LBP: multi-scale attention enhanced YOLOv8 for ripe tomato detection and harvesting keypoint localization,” *Frontiers in Plant Science*. Publisher full text and DOI metadata checked. The authors combine multi-scale feature fusion (BiFPN) and large separable kernel attention with a pose detector. They report 236 original images expanded to 780 and keypoint AP50–95 increasing from 0.752 to 0.785 in their experiment. This motivates testing explicitly reviewed landmarks and multi-scale context in elongated fruit. TOTET's V6 segmentation checkpoints use YOLO11n-seg; they cannot reproduce the paper’s pose metric. Author order follows the publisher display. [Article](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1656381/full) · [DOI](https://doi.org/10.3389/fpls.2025.1656381)

**Weike Lan, Kehua Dang, Di Xin, Pengjie Pan, Chongshuo Zhang, Zijie Niu, Dongyan Zhang, Jun Zhang and Yongjie Cui (2026).** “Tomato picking point detection and three-dimensional pose estimation based on keypoint detection and pedicel skeleton point cloud,” *Engineering Applications of Artificial Intelligence*. Checked bibliographic metadata and publisher abstract/highlights; full methods and evaluation tables were unavailable. The authors describe a lightweight YOLOv8n-pose variant, depth reconstruction of the distal pedicel skeleton, plane/arc fitting and a local tangent. They report 52 ms after 2D detection and 93.4% within 20° in their experiment. TOTET’s ordered RANSAC curve fixture and future physical reference study address related geometry. Neither of those paper results is a TOTET measurement. [Publisher](https://www.sciencedirect.com/science/article/pii/S0952197626028113) · [DOI](https://doi.org/10.1016/j.engappai.2026.116527)

**Active perception and harvesting.** Bajcsy (1988) treats sensing decisions as part of perception, a foundation for requesting a different view when attachment is occluded. Bac, van Henten, Hemming and Edan (2014) review crop-harvesting robots and the distinction between perception and successful integrated harvesting. [Active perception](https://doi.org/10.1109/5.5968) · [Harvesting robots for high-value crops](https://doi.org/10.1002/rob.21525)

## Reproduction sources

| Topic | Source and use |
|---|---|
| Laboro | Ripeness labels and upstream use terms. [LaboroTomato](https://github.com/laboroai/LaboroTomato) |
| WUR | Greenhouse truss and plant structure; preserve native landmark order. [Dataset revision](https://github.com/akshaykburusa/tomato_greenhouse_dataset/tree/23aaed91f04daf6871b145f25635e08ce9312710) · [Associated structure-estimation study](https://arxiv.org/abs/2311.04699) |
| V6 source | COCO polygon/RLE archive, version 7. [Tomato_Ripeness0429](https://universe.roboflow.com/tomato-tpxuq/tomato_ripeness0429/dataset/7) |
| Ultralytics | Detect and Segment layers, loss definitions and mask reconstruction. Pin implementation to the producing version. [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [Segmentation loss](https://docs.ultralytics.com/reference/utils/loss/) |
| SAM family | Prompt-based boundary proposals. [Segment Anything](https://arxiv.org/abs/2304.02643) · [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) · [SAM 2 paper](https://arxiv.org/abs/2408.00714) · [SAM 2.1 releases](https://github.com/facebookresearch/sam2) |
| Stereo | Metric camera conventions, rectification, disparity and reprojection. [ZED coordinate frames](https://www.stereolabs.com/docs/positional-tracking/coordinate-frames/) · [OpenCV calib3d](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) |
| Edge | Compilation recipes versus runtime APIs. [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo) · [HailoRT](https://github.com/hailo-ai/hailort) |

The [BibTeX file](references.bib) records sources for citation. Cite this repository by title, commit and access date. Project author and licensing metadata await owner confirmation. Attribution for the photographic example is in the [figure credits](figures/ATTRIBUTION.md).
