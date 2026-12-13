# From boxes to a target-specific trace

## Search, suppression and coordinates

Rank Laboro candidates within the ripeness task, select a ripe box and record the selected fruit’s entity ID. Its confidence is a model score. For boxes A and B, IoU = area(A ∩ B) / area(A ∪ B). NMS keeps the highest-scoring box and suppresses overlapping lower-scoring candidates according to its configured class policy and threshold. A ripe queue is for operator selection; a lost target ends its episode. [Detector](../harvest_ai/v5_rgbd/engine.py) · [Active Vision](ACTIVE_VISION.md)

The initial research crop expands the fruit box by 0.6 of its width and height **on each side**, rounds the left/top down and right/bottom up and clips to the frame. Let its original origin be (l,t), network letterbox gain g and padding (px,py). A model pixel (u′,v′) maps to (l+(u′−px)/g, t+(v′−py)/g). Use the actual rounded resize/pad recorded for the invocation. Clip masks and boxes in native dimensions. An ROI-size mask must be pasted into that window exactly once. [Crop implementation](../harvest_ai/v5_rgbd/harvest.py)

## V6.3 adaptive search

Trace the A ROI candidates first. A related calyx or pedicel touching within one pixel of a non-image crop boundary creates a directional signal. Expand the implicated sides (minimum 8 px, using 35% of the larger current ROI or target span on each relevant axis). Cap area at 90% of the original frame, allow at most two expansions and stop launching calls after 300 ms. In-flight inference can overrun that deadline. If evidence remains incomplete and within budget, the hybrid mode consults A Full. Ambiguous branches require re-observation. A disagreement can veto the path. Ground truth is used only by the evaluator. Digital cropping changes pixel sampling; a physical view change can reveal an occluded attachment. [Adaptive search, conflicts and budget](../experiments/fruit_guided_pedicel_v6/adaptive_v63.py)

## Masks and raster geometry

For candidate i, logits at location (x,y) are Σⱼ cᵢⱼ Pⱼ(x,y), with coefficients c and shared prototype maps P. The thresholded source-resolution mask is an instance. Rasterize native polygons on the oriented image grid. Represent disjoint components of a single fruit as the union of their true parts. A filled bridge can change the graph topology and attach the wrong fruit. V6.4 isolates lossy multipart exports. Mask IoU uses intersection over union; Dice = 2|A∩B|/(|A|+|B|). Skeleton coverage counts reference centreline samples within the specified tolerance of predicted support, divided by the sampled reference length/count. State which mask was measured: best available candidate and selected trace give different answers. [Refinement logic](../experiments/fruit_guided_pedicel_v6/refinement_v64.py)

## Pedicel graph

![Tracing steps](figures/tracing.svg)

1. Match the locked box to a unique fruit mask. Enumerate contacting calyx and pedicel instances. Refuse ambiguous fruit matches, multiple plausible attachments, shared pedicels, intersections with competing stalks or conflicting support masks.
2. Separate connected components. Identify the calyx component supported by both fruit and stalk. A disconnected pedicel can generate a proposed gap for inspection. Keep this inferred segment outside the observed path.
3. Thin a connected stalk mask to a single-pixel skeleton. Use distance to the mask boundary as a local radius estimate. Form an eight-neighbour graph with axial and diagonal step lengths; graph degree distinguishes endpoints and junctions. Find the root using observed attachment contact.
4. Traverse accumulated geodesic distances from the root. Examine candidate routes to distal endpoints, local width, elongation and competing routes. A short spur can be recorded and ignored. Substantial branching, cycles, an unresolved endpoint or a sepal-like path triggers refusal. No preferred image direction is assumed.

A geometrically plausible 2D trace supplies input to a separate depth study. In development, better retention of stalk pixels did not produce a single accepted path from predicted masks. V6.4 adds a narrow review-only association proposal for short visible stalks with unique touching parts. [Source](../experiments/fruit_guided_pedicel_v6/adaptive_v63.py) · [Measured outcomes](EXPERIMENTAL_RESULTS.md)
