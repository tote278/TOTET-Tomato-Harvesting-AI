"""Supplement saved validation audit with paired controls, pixel checks and code references."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import math
import numpy as np
from PIL import Image,ImageOps
from wur_dataset import HARVEST,KEYPOINTS,load_json,write_json,sha256,WurError
from wur_end_to_end_metrics import assignment
from wur_end_to_end_visuals import write_csv


def crop_error_bound(point,crop,gt_bbox,pck_fraction):
    if not point['gt_valid'] or crop is None:return {'outside_distance_px':None,'PCK_unreachable_with_crop_bound':False}
    x,y=point['gt_xy_source_px'];l,t,r,b=crop
    distance=math.hypot(max(l-x,0,x-r),max(t-y,0,y-b))
    return {'outside_distance_px':distance,'PCK_unreachable_with_crop_bound':distance>pck_fraction*math.hypot(gt_bbox[2],gt_bbox[3])}


def crop_limits(analyses,recommended,pck_fraction=.05):
    rows=[]
    for mode in ('predicted_roi','expanded_roi'):
        for c in analyses[recommended+'/'+mode]['cases']:
            if not c['gt_annotation'] or not c['region'] or not c['region'].get('transform'):continue
            for point in c['points']:
                if not point['gt_valid']:continue
                rows.append({'source_image_id':c['source_image_id'],'source_annotation_id':c['source_annotation_id'],'mode':mode,
                    'keypoint':point['keypoint'],'outside_crop':point['outside_crop'],
                    **crop_error_bound(point,c['region']['transform']['crop_xyxy_px'],c['gt_annotation']['bbox'],pck_fraction)})
    return rows


def triple_paired(rows):
    tight={(r['source_image_id'],r['source_annotation_id'],r['keypoint']):r for r in rows if r['mode']=='predicted_roi'}
    expanded={(r['source_image_id'],r['source_annotation_id'],r['keypoint']):r for r in rows if r['mode']=='expanded_roi'}
    common=[]
    for key in tight.keys()&expanded.keys():
        a,b=tight[key],expanded[key]
        common.append({'source_image_id':key[0],'source_annotation_id':key[1],'keypoint':key[2],
            'gt_roi_error_px':a['gt_roi_error_px'],'tight_error_px':a['predicted_roi_error_px'],
            'expanded_error_px':b['predicted_roi_error_px']})
    summary=[]
    for key in sorted({r['keypoint'] for r in common}):
        values=[r for r in common if r['keypoint']==key]
        summary.append({'keypoint':key,'paired_points':len(values),'GT_roi_mean_px':float(np.mean([r['gt_roi_error_px'] for r in values])),
            'tight_mean_px':float(np.mean([r['tight_error_px'] for r in values])),
            'expanded_mean_px':float(np.mean([r['expanded_error_px'] for r in values])),
            'scope':'same confident instance-qualified points in all three modes; conditional diagnostic, no config change'})
    return common,summary


def independent_crop_pixels(root,manifest):
    full={s['source_image_id']:s for s in manifest['samples'] if s['task']=='detect' and s['split']=='val'}
    images={};rows=[]
    for sample in manifest['samples']:
        if sample['split']!='val' or sample['task']=='detect':continue
        sid=sample['source_image_id']
        if sid not in images:
            with Image.open(root/full[sid]['image_relpath']) as image:images[sid]=ImageOps.exif_transpose(image).convert('RGB')
        reconstructed=images[sid].crop(sample['crop_xyxy_px'])
        with Image.open(root/sample['image_relpath']) as image:prepared=image.convert('RGB')
        same_shape=reconstructed.size==prepared.size
        error=int(np.max(np.abs(np.asarray(reconstructed).astype(int)-np.asarray(prepared).astype(int)))) if same_shape else None
        rows.append({'source_image_id':sid,'source_annotation_id':int(sample['sample_id'].rsplit('ann',1)[1]),'task':sample['task'],
            'crop_xyxy_px':sample['crop_xyxy_px'],'same_dimensions':same_shape,'max_pixel_difference':error,'exact_pixel_match':same_shape and error==0})
    return {'published_val_ROIs_checked':len(rows),'exact_pixel_matches':sum(r['exact_pixel_match'] for r in rows),
            'mismatches':[r for r in rows if not r['exact_pixel_match']],'rows':rows,'inference_executed':False}


def saved_gt_mask_check(validation,manifest):
    """Compare saved scorer masks directly with publisher COCO visibility, not another scorer."""
    raw=load_json(Path(manifest['source_root'])/'annotations.json');byid={a['id']:a for a in raw['annotations']}
    categories={c['id']:c['name'] for c in raw['categories']};plan=load_json(validation/'plan.json')
    rows=0;errors=[]
    for candidate in plan['candidate_parameters']:
        for mode in ('gt_roi','predicted_roi','expanded_roi'):
            metrics=load_json(validation/candidate/mode/'metrics.json')
            if metrics['split']!='val':raise WurError('only validation masks may enter this audit')
            for match in metrics['matches']:
                ann=byid[match['source_annotation_id']];names=KEYPOINTS[categories[ann['category_id']]]
                expected=[k for k,v in enumerate(ann['keypoints'][2::3]) if v in (1,2)]
                scored_names={p['name'] for p in match['keypoint_errors']};valid_names={names[k] for k in expected}
                rows+=1
                if match['gt_valid_keypoint_indices']!=expected or not scored_names<=valid_names or match.get('READY_FOR_CUT') is not False:
                    errors.append({'candidate':candidate,'mode':mode,'source_image_id':ann['image_id'],'source_annotation_id':ann['id']})
    return {'saved_GT_masks_checked':rows,'source':'pinned publisher COCO directly','mismatches':errors,'inference_executed':False,'READY_FOR_CUT':False}


def paired_points(analyses,recommended):
    modes=('gt_roi','predicted_roi','expanded_roi');cases={}
    for mode in modes:
        candidate='baseline' if mode=='gt_roi' else recommended
        cases[mode]={(c['source_image_id'],c['source_annotation_id']):c for c in analyses[candidate+'/'+mode]['cases'] if c['source_annotation_id'] is not None}
    rows=[]
    for key,oracle in cases['gt_roi'].items():
        for mode in ('predicted_roi','expanded_roi'):
            other=cases[mode].get(key)
            if not other or not oracle['match'] or not other['match']:continue
            allowed_a={p['name'] for p in oracle['match']['keypoint_errors']};allowed_b={p['name'] for p in other['match']['keypoint_errors']}
            for a,b in zip(oracle['points'],other['points']):
                name=a['keypoint'].split('/')[1]
                if name not in allowed_a or name not in allowed_b:continue
                rows.append({'source_image_id':key[0],'source_annotation_id':key[1],'keypoint':a['keypoint'],'mode':mode,
                    'gt_roi_error_px':a['error_px'],'predicted_roi_error_px':b['error_px'],'difference_px':b['error_px']-a['error_px'],
                    'GT_point_outside_predicted_crop':b['outside_crop'],'gt_roi_confidence':a['confidence'],'predicted_roi_confidence':b['confidence']})
    summary=[]
    for key in sorted({r['keypoint'] for r in rows}):
        for mode in ('predicted_roi','expanded_roi'):
            selected=[r for r in rows if r['keypoint']==key and r['mode']==mode]
            if not selected:continue
            summary.append({'keypoint':key,'mode':mode,'paired_points':len(selected),
                'gt_roi_mean_error_px':float(np.mean([r['gt_roi_error_px'] for r in selected])),
                'predicted_roi_mean_error_px':float(np.mean([r['predicted_roi_error_px'] for r in selected])),
                'mean_difference_px':float(np.mean([r['difference_px'] for r in selected])),
                'limitation':'same annotation/keypoint and confident, instance-qualified in both; conditional paired subset, not full-cohort causal effect'})
    return rows,summary


def index_permutations(analyses,recommended):
    rows=[]
    for mode,candidate in [('gt_roi','baseline'),('expanded_roi',recommended)]:
        matrix=analyses[candidate+'/'+mode]['cross_index_distance_matrix']
        for cls in ('peduncle','petiole'):
            # Only schema positions with GT evidence in validation participate; do not relabel anything.
            indices=sorted({x['GT_index'] for x in matrix if x['class_name']==cls})
            if not indices:continue
            costs=np.full((len(indices),len(indices)),1e9)
            for entry in matrix:
                if entry['class_name']==cls and entry['predicted_index'] in indices and entry['GT_index'] in indices:
                    costs[indices.index(entry['predicted_index']),indices.index(entry['GT_index'])]=entry['mean_normalized_error']
            pairs=assignment(costs)
            rows.append({'candidate':candidate,'mode':mode,'class_name':cls,'active_indices':indices,
                'minimum_cost_assignment':[[indices[i],indices[j]] for i,j in pairs],
                'identity_mean_normalized_error':float(np.trace(costs)/len(indices)),
                'minimum_assignment_mean_normalized_error':float(sum(costs[i,j] for i,j in pairs)/len(indices)),
                'applied_to_predictions':False,'interpretation':'validation diagnostic only; a hypothetical permutation is not proof of a schema bug or grounds to relabel'})
    return rows


def supplement(output,root,manifest,recommended,pck_fraction=.05,validation=None):
    output,root=Path(output),Path(root);destination=output/'supplemental'
    if destination.exists():raise WurError('supplement already exists; refusing overwrite')
    destination.mkdir()
    analyses=load_json(output/'analyses.json');main=analyses[recommended+'/expanded_roi']
    flags=[];ambiguous=[]
    for c in main['cases']:
        secondary=[]
        if any(p['outside_crop'] for p in c['points']):secondary.append('GT_LABELLED_POINT_OUTSIDE_CROP')
        if any(p['gt_valid'] and p['usable'] and not p['pck_hit'] for p in c['points']):secondary.append('CONFIDENT_GT_DISAGREEMENT')
        if c['region'] and c['region']['status']=='AMBIGUOUS':
            secondary.append('POSE_INSTANCE_AMBIGUOUS_UNKNOWN_PHYSICAL_CAUSE');ambiguous.append(dict(c,priority_reasons=['POSE_INSTANCE_AMBIGUOUS_SECONDARY']))
        if c['alternative_gt_instances']:secondary.append('ALTERNATIVE_GT_INSTANCE_SUSPECT')
        if c['match'] and c['match']['status']=='POSE_WRONG_INSTANCE_OR_GEOMETRY':secondary.append('POSE_GT_BBOX_MISMATCH_UNKNOWN_PHYSICAL_CAUSE')
        flags.append({'case_id':c['case_id'],'source_image_id':c['source_image_id'],'source_annotation_id':c['source_annotation_id'],
            'region_id':c['region_id'],'primary_category':c['category'],'secondary_flags':secondary,'review_status':'UNKNOWN'})
    write_csv(destination/'secondary_failure_flags.csv',flags,['case_id','source_image_id','source_annotation_id','region_id','primary_category','secondary_flags','review_status'])
    rows,paired=paired_points(analyses,recommended)
    write_csv(destination/'paired_point_errors.csv',rows,['source_image_id','source_annotation_id','keypoint','mode','gt_roi_error_px','predicted_roi_error_px','difference_px',
        'GT_point_outside_predicted_crop','gt_roi_confidence','predicted_roi_confidence'])
    write_json(destination/'paired_summary.json',paired);write_json(destination/'index_order_diagnostic.json',index_permutations(analyses,recommended))
    triple,triplesummary=triple_paired(rows)
    write_json(destination/'triple_paired.json',{'rows':triple,'summary':triplesummary})
    limits=crop_limits(analyses,recommended,pck_fraction)
    write_json(destination/'crop_limits.json',limits)
    pixels=independent_crop_pixels(root,manifest);write_json(destination/'published_crop_pixels.json',pixels)
    if validation is not None:write_json(destination/'saved_GT_masks.json',saved_gt_mask_check(validation,manifest))
    expected=math.exp(-(10**2)/((2/6)**2*(100*100*.53)*2))
    code={
        'pose_native_coordinate_restoration':{'file':str(HARVEST.parent/'.venv/Lib/site-packages/ultralytics/models/yolo/pose/predict.py'),'finding':'construct_result applies ops.scale_coords to orig_img.shape before returning Results'},
        'pose_OKS_sigmas':{'file':str(HARVEST.parent/'.venv/Lib/site-packages/ultralytics/models/yolo/pose/val.py'),'line':112,'finding':'six-point non-COCO default is np.ones(nkpt)/nkpt; no custom sigma in WUR YAML'},
        'pose_OKS_formula':{'file':str(HARVEST.parent/'.venv/Lib/site-packages/ultralytics/utils/metrics.py'),'line':195,'finding':'OKS averages exp(-d/((2*sigma)^2*area*2)) over GT-visible points'},
        'numerical_example':{'scope':'METRIC_FORMULA_DEMONSTRATION_NOT_NEW_INFERENCE','bbox':[100,100],'error_px_each':10,'PCK_threshold_px':.05*math.hypot(100,100),
            'PCK_pass':False,'default_six_point_OKS':expected,'interpretation':'high OKS/AP does not imply a stringent PCK or pixel-accuracy guarantee'}}
    for k in ('pose_native_coordinate_restoration','pose_OKS_sigmas','pose_OKS_formula'):code[k]['file_sha256']=sha256(Path(code[k]['file']))
    write_json(destination/'installed_code_evidence.json',code)
    if ambiguous:
        from wur_geometry_visuals import render_review_pack
        folder=destination/'association_review';folder.mkdir()
        converted={tuple(k.split('/',1)):v for k,v in analyses.items()}
        render_review_pack(ambiguous,converted,folder,root)
    counts=Counter(c['category'] for c in main['cases'])
    summary={'status':'PASS','scope':'VALIDATION_104_ONLY','GT_instance_count':main['aggregate']['ground_truth'],
        'primary_categories':{k:counts[k] for k in ('DETECT_MISS','BBOX_CROP_ERROR','INSTANCE_ASSOCIATION_SUSPECT','KEYPOINT_LOCALIZATION_ERROR',
            'ANNOTATION_INCONSISTENCY','UNKNOWN','GEOMETRY_PASS','DETECT_FALSE_POSITIVE')},
        'primary_counts_include_FP_separately':True,'physical_annotation_correctness':'UNKNOWN',
        'ambiguous_association_secondary_cases':[(c['source_image_id'],c['source_annotation_id'],c['region_id']) for c in ambiguous],
        'additional_association_cards':len(ambiguous),'READY_FOR_CUT':False,'model_or_inference_executed':False,
        'published_ROIs_pixel_comparison':{'count':pixels['published_val_ROIs_checked'],'exact':pixels['exact_pixel_matches']}}
    write_json(destination/'summary.json',summary);return summary
