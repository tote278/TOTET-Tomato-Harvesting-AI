# Datasets, provenance and annotation

| Source and task | Train / validation / test | Instance evidence and restrictions |
|---|---|---|
| LaboroTomato, little-tomato detection | 231 / 58 / 73 images | 4,426 / 971 / 1,470 boxes. Train and validation derive from 289 official training images. Source IDs 1/2/3 map by name to detector IDs 0/1/2. CC BY-NC-SA 4.0. |
| WUR greenhouse, detect | 550 / 104 / 101 images | 756 recorded, 755 valid annotated. 23,779 annotations: 18,675 tomato, 2,969 MainStem, 651 six-point peduncle and 1,484 six-point petiole. CC BY 4.0. |
| WUR pose ROIs | Peduncle 464 / 82 / 89, petiole 802 / 163 / 240 | Counts are crops. 295 partial same-class pose crops quarantined. Keep all derived crops in the source image group. |
| Tomato_Ripeness0429 v7, COCO instances | 316 / 80 / 62 images | Fruit 1,847 / 554 / 628, calyx 1,083 / 299 / 271, pedicel 740 / 205 / 193. 5,785 polygon and 35 RLE annotations. Declared CC BY 4.0; third-party image rights unresolved. |

Acquire from the upstream providers under their terms. WUR source revision `23aaed91f04daf6871b145f25635e08ce9312710`; v7 ZIP SHA256 `c51c5dc2d7364bbe29c545f25bbb70f8c587afa6e782b545fc51be94861fb3c6`. Additional real RGB research and a licensed Roma illustration support UI/shape studies. The Roma control has no labelled harvest geometry. An unnamed keypoint from a different source cannot be mapped to a cut candidate. [Laboro](https://github.com/laboroai/LaboroTomato) · [WUR](https://github.com/akshaykburusa/tomato_greenhouse_dataset) · [Roboflow v7](https://universe.roboflow.com/tomato-tpxuq/tomato_ripeness0429/dataset/7) · [Mapping decisions](../harvest_ai/configs/source_mappings.json)

## Split integrity

Normalize image orientation before comparing annotated dimensions or rasterizing coordinates. The Laboro preparation orients images (183 required rotation in the source audit), matches class names explicitly, checks SHA and keeps the official test membership. Hashing detects identical bytes or decoded content under the selected normalization. pHash identifies candidate visually similar frames for review. Filename-derived groups and perceptual similarity cannot prove different plant, recording day or scene. WUR recorded eight pHash candidate pairs and one exact-content group. Historical Laboro/CNN follow-up flagged a train/test near-duplicate. Scene independence remains UNKNOWN.

Split before deriving crops. In r2, A Full used 81/20/26 frame inputs, A ROI 78/19/6 crops, B Full 26/6/26 frames and B ROI 24/6/6 crops. These curated subsets differ from the full archive. Frozen independent cohort of 24 is reserved; its association accuracy is NOT_EVALUATED. Legacy annotation QA once rendered sealed source image img-00397; the incident is recorded without inference, scoring or threshold selection. Subsequent QA checks membership through metadata. No locked test inference was performed for this release. [Run manifests and settings](evidence/run-summary.json)

## What an annotation certifies

| Status | Scope |
|---|---|
| SOURCE_ANNOTATED | Source polygon or RLE. COCO lacks fruit-to-stalk ownership. |
| AUTO_PROPOSED | Candidate mask, multipart merge or relation awaiting human review. |
| AUTO_ASSISTED | A derived selection or edit with algorithm provenance. It cannot certify the relation. |
| HUMAN_VERIFIED | A reviewer accepted the specified instance, relation or explicit absence. Image completion and split eligibility have separate gates. |

163 source images have no labelled pedicel. An absent label may reflect occlusion, ambiguity or incomplete coverage. The reviewer can decline attachment or preserve several candidates. Record image fingerprint, source object IDs, individual components, proposed corrections, decision and revision. Keep prior decisions on re-export. The 20-item queue prioritizes development examples with uncertain pedicels. Independent items are blind to development proposals. [Review UI](../experiments/fruit_guided_pedicel_v6/annotate_v6.js) · [Revision builder](../experiments/fruit_guided_pedicel_v6/revision_v64.py)

## Proposal studies and V6.4 status

Ten reviewed seeds informed development. A prompt-based comparison used 134 accepted polygons coinciding with source geometry. MobileSAM achieved median IoU 0.8011 and retained 42/47 pedicels at IoU ≥0.50; SAM 2.1 Tiny gave 0.8369 and 44/47. OpenCV closing mostly reproduced the prompt. Auto-Annotate matched one of 134 references. These results measure fidelity to supplied prompts and support optional reviewer assistance. They do not evaluate new-object discovery. [Assist implementation](../experiments/fruit_guided_pedicel_v6/annotation_assist_v611.py)

The 12 December revision holds 458 image IDs. Of 33 touched images, 22 have a viewed flag, 10 polygon checks, 14 relation checks and 9 whole-image checks. There are 216 accepted polygons and 19 verified relation/visibility records, including explicit absence. Eight images satisfy the export schema. **Zero qualify for new training/validation.** Five of eight already belong to r2 training, two have sealed-test filename groups and one belongs to the independent cohort. Four of the newly touched source-validation images intersect the reserved cohort. Editing history is not permission to score those images.

One fruit had four fragments. Joining them with a single polygon added 203 artificial pixels to 231,574 source pixels. Store one physical ID with four native components and quarantine a lossy YOLO conversion. A calyx shared by adjacent fruit can also propose a false merge, so the reviewer accepts or declines explicitly. [Refinement tests](../experiments/fruit_guided_pedicel_v6/test_refinement_v64.py)
