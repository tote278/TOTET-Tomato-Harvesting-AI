"""User-operated validation-only calibration. No training; GT ROI is an oracle control."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from wur_dataset import HARVEST,DEFAULT_OUTPUT,TASKS,KEYPOINTS,SKELETONS,WurError,load_json,write_json,sha256,validate_derivative
from wur_end_to_end import DEFAULT_CONFIG,read_config,model_evidence,OfflineModels,read_rgb,new_output
from wur_end_to_end_core import Config,infer_image,choose_pose,xywh_to_xyxy
from wur_end_to_end_metrics import evaluate_records
from wur_end_to_end_visuals import write_csv
from wur_training import TrainingLock,run_log

GRID=HARVEST/'configs/wur_validation_grid_v1.json'
ALLOWED={'detect_conf','pose_conf','keypoint_conf','context_margin','association_iou','association_gap'}


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def candidates(base,grid):
    if grid.get('schema')!='wur_validation_grid_v1' or grid.get('split')!='val':raise WurError('calibration grid must be validation-only')
    if not grid.get('candidates') or grid['candidates'][0]!={'id':'baseline','overrides':{}}:
        raise WurError('grid must begin with the unchanged baseline for a valid trade-off comparison')
    output=[];ids=set()
    for item in grid['candidates']:
        name=item['id']
        if not name.replace('_','').isalnum() or name in ids:raise WurError('candidate IDs must be unique safe names')
        ids.add(name)
        if set(item['overrides'])-ALLOWED:raise WurError('grid cannot alter models, GT matching, split or metric definition')
        output.append((name,replace(base,**item['overrides'])))
    if not output:raise WurError('empty calibration grid')
    return output


def validation_items(manifest,split='val'):
    if split!='val':raise WurError('test/train calibration is forbidden')
    samples=sorted((s for s in manifest['samples'] if s['task']=='detect' and s['split']=='val'),key=lambda s:s['source_image_id'])
    if len(samples)!=104:raise WurError('full validation calibration requires exactly104 full-source images')
    return samples


def select_recommendation(rows):
    eligible=[row for row in rows if row.get('split')=='val' and row.get('scope')=='FULL_104_VALIDATION' and row['roi_mode']=='expanded_roi']
    if not eligible:raise WurError('only full104 validation expanded-ROI rows may select a config; no test/oracle selection')
    def score(row):
        p,r=row['metrics']['precision'] or 0,row['metrics']['recall'] or 0
        return (row['metrics']['structural_geometry_pass_rate_all_gt'] or 0,
                row['metrics']['pck_all_labelled'] or 0,2*p*r/(p+r) if p+r else 0)
    return max(eligible,key=score)  # stable original order for exact ties


class CachedValidationModels:
    def __init__(self,engine,cache_dir,models,floor):
        self.engine=engine;self.folder=Path(cache_dir);self.folder.mkdir(parents=True,exist_ok=True)
        self.namespace={'schema':'wur_validation_cache_v1','split':'val','models':models,'floor':floor.dictionary()}
        marker=self.folder/'namespace.json'
        if marker.exists():
            if load_json(marker)!=self.namespace:raise WurError('cache namespace mismatch; test/model/parameter cache reuse refused')
        else:
            if any(self.folder.iterdir()):raise WurError('cache directory is nonempty without a validation namespace')
            write_json(marker,self.namespace)
        self.memory={};self.hits=0;self.misses=0

    def predict(self,task,image):
        pixel_hash=hashlib.sha256(image.tobytes()).hexdigest()
        request={'namespace_sha256':digest(self.namespace),'task':task,'image_size':list(image.size),'RGB_sha256':pixel_hash,'split':'val'}
        key=digest(request)
        if key in self.memory:self.hits+=1;return self.memory[key]
        path=self.folder/(key+'.json')
        if path.is_file():
            doc=load_json(path)
            if doc['request']!=request or doc['instances_sha256']!=digest(doc['instances']):raise WurError('validation prediction cache corrupted')
            result=doc['instances'];self.hits+=1
        else:
            result=self.engine.detect(image) if task=='detect' else self.engine.pose(task,image)
            write_json(path,{'request':request,'instances':result,'instances_sha256':digest(result)});self.misses+=1
        self.memory[key]=result;return result

    def detect(self,image):return self.predict('detect',image)
    def pose(self,task,image):return self.predict(task,image)


def gt_roi_control(image,samples,annotations,pose,config):
    """Published GT ROI primary-target control, explicitly excluded from E2E selection."""
    byid={a['id']:a for a in annotations};regions=[];truth=[]
    for sample in samples:
        aid=int(sample['sample_id'].rsplit('ann',1)[1]);ann=byid[aid];task=sample['task'];cls=task.removesuffix('_pose')
        left,top,right,bottom=sample['crop_xyxy_px'];box=xywh_to_xyxy(ann['bbox'])
        transform={'source_size_px':list(image.size),'crop_xyxy_px':[left,top,right,bottom],
            'crop_size_px':[right-left,bottom-top],'roi_to_source':[[1,0,left],[0,1,top],[0,0,1]],
            'source_to_roi':[[1,0,-left],[0,1,-top],[0,0,1]],'crop_origin':'PUBLISHED_GT_ROI_ORACLE_CONTROL_ONLY'}
        candidate=pose(task,image.crop((left,top,right,bottom)))
        region={'region_id':len(regions),'class_id':ann['class_id'],'class_name':cls,'detect_confidence':1.,
            'bbox_xyxy_source_px':box,'pose_task':task,'keypoint_names':KEYPOINTS['6kp_'+cls],
            'skeleton':SKELETONS['6kp_'+cls],'pose_attempted':True,'transform':transform}
        region.update(choose_pose(candidate,box,transform,config))
        for result in region['candidates']:
            for point in result['keypoints']:point['name']=region['keypoint_names'][point['index']]
        regions.append(region);truth.append(ann)
    return {'status':'ORACLE_CONTROL','regions':regions,'pose_input':'GT_ROI_ORACLE_CONTROL_ONLY','READY_FOR_CUT':False},truth


def common_cohort(records,full_metrics,primary_ids,config):
    """Same published primary IDs across controls; not an operational precision estimate."""
    matching={(x['source_image_id'],x['region_id']):x['source_annotation_id'] for x in full_metrics['matches']}
    subset=[]
    for r in records:
        p=dict(r['prediction']);p['regions']=[roi for roi in p['regions'] if matching.get((r['source_image_id'],roi['region_id'])) in primary_ids]
        subset.append(dict(r,prediction=p,ground_truth=[a for a in r['ground_truth'] if a['id'] in primary_ids]))
    result=evaluate_records(subset,config)
    return {'scope':'COMMON_PUBLISHED_GT_ROI_PRIMARY_COHORT','metrics':result['aggregate'],
            'warning':'ROI availability/geometry comparison only; oracle/control precision is not Detect operational precision'}


def calibrate(items,manifest,root,variants,engine,output):
    if len(items)!=104 or any(s['split']!='val' for s in items):raise WurError('calibration requires104 validation images, never test/subsets')
    roi_samples={s['source_image_id']:[] for s in items}
    for s in manifest['samples']:
        if s['split']=='val' and s['task']!='detect' and s['source_image_id'] in roi_samples:roi_samples[s['source_image_id']].append(s)
    primary_ids={int(s['sample_id'].rsplit('ann',1)[1]) for values in roi_samples.values() for s in values}
    # Process one source at a time; cached identical crops avoid repeated GPU calls across the grid.
    records={(name,mode):[] for name,_ in variants for mode in ('gt_roi','predicted_roi','expanded_roi')}
    for number,sample in enumerate(items):
        source=root/sample['image_relpath']
        if sha256(source)!=sample['image_sha256']:raise WurError('validation source image changed')
        image=read_rgb(source);print(f'VALIDATION {number+1}/104 image{sample["source_image_id"]}',flush=True)
        for name,cfg in variants:
            for mode in ('gt_roi','predicted_roi','expanded_roi'):
                effective=replace(cfg,context_margin=0.) if mode=='predicted_roi' else cfg
                if mode=='gt_roi':
                    prediction,truth=gt_roi_control(image,roi_samples[sample['source_image_id']],sample['source_annotations'],engine.pose,effective)
                else:
                    prediction=infer_image(image,engine.detect,engine.pose,effective);truth=sample['source_annotations']
                records[name,mode].append({'source_image_id':sample['source_image_id'],'group_id':sample['group_id'],
                    'source_image':str(source),'prediction':prediction,'ground_truth':truth})
        if sha256(source)!=sample['image_sha256']:raise WurError('validation image changed during calibration')
    rows=[]
    for name,cfg in variants:
        for mode in ('gt_roi','predicted_roi','expanded_roi'):
            effective=replace(cfg,context_margin=0.) if mode=='predicted_roi' else cfg
            batch=records[name,mode];metrics=evaluate_records(batch,effective)
            metrics.update(split='val',evaluation_scope='FULL_104_VALIDATION',roi_mode=mode,
                detection_metrics_are_oracle=(mode=='gt_roi'),READY_FOR_CUT=False,
                pose_input='GT_ROI_ORACLE_CONTROL_ONLY' if mode=='gt_roi' else 'PREDICTED_DETECT_ROI_ONLY')
            common=common_cohort(batch,metrics,primary_ids,effective)
            folder=output/name/mode;folder.mkdir(parents=True)
            write_json(folder/'metrics.json',metrics);write_json(folder/'common_cohort.json',common)
            write_json(folder/'predictions.json',{'split':'val','roi_mode':mode,'parameters':effective.dictionary(),
                'images':[{k:v for k,v in r.items() if k!='ground_truth'} for r in batch]})
            rows.append({'candidate_id':name,'roi_mode':mode,'split':'val','scope':'FULL_104_VALIDATION',
                'parameters':cfg.dictionary(),'effective_parameters':effective.dictionary(),
                'parameters_sha256':digest(cfg.dictionary()),'effective_context_margin':None if mode=='gt_roi' else effective.context_margin,
                'metrics':metrics['aggregate'],'common_cohort':common['metrics']})
    return rows


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=('val',),default='val');p.add_argument('--dataset',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--base-config',type=Path,default=DEFAULT_CONFIG);p.add_argument('--grid',type=Path,default=GRID)
    p.add_argument('--device',default='0');p.add_argument('--output',type=Path);p.add_argument('--cache-dir',type=Path)
    p.add_argument('--dry-run','--check-only',action='store_true',dest='dry_run');return p


def main(argv=None):
    p=parser();a=p.parse_args(argv);output=None
    try:
        root=a.dataset.resolve();doc,base=read_config(a.base_config);grid=load_json(a.grid);variants=candidates(base,grid)
        validation=validate_derivative(root)
        if not validation['format_valid']:raise WurError('dataset validation FAIL')
        manifest=load_json(root/'manifest.json');items=validation_items(manifest,a.split);models=model_evidence(doc,root)
        floor=replace(base,detect_conf=min(c.detect_conf for _,c in variants),pose_conf=min(c.pose_conf for _,c in variants))
        plan={'schema':'wur_validation_calibration_v1','split':'val','scope':'FULL_104_VALIDATION','input_count':104,
            'source_image_ids':[s['source_image_id'] for s in items],'models':models,'base_config_sha256':sha256(a.base_config),
            'grid_sha256':sha256(a.grid),'dataset_manifest_sha256':sha256(root/'manifest.json'),
            'candidate_parameters':{name:cfg.dictionary() for name,cfg in variants},'prediction_floor':floor.dictionary(),
            'candidate_parameters_sha256':{name:digest(cfg.dictionary()) for name,cfg in variants},
            'selection_rule':grid['selection_rule'],'GT_control_excluded_from_config_selection':True,
            'test_predictions_read':False,'training_started':False,'READY_FOR_CUT':False,'metrics_status':'PROVISIONAL'}
        if a.dry_run:print(json.dumps(plan,indent=2));print('PASS: validation104 calibration plan only; no model loaded or inference');return 0
        output=new_output(a.output or HARVEST/'reports/wur_validation_calibration'/f'{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}')
        if a.cache_dir:
            cache=a.cache_dir.resolve()
            protected=[HARVEST/'datasets',HARVEST/'models',*[HARVEST.parent/x for x in ('datasets','runs','laboro_little','hailo_export')]]
            if any(cache.is_relative_to(x.resolve()) for x in protected):raise WurError('cache must be outside protected data/models')
        else:cache=output/'cache'
        with TrainingLock(),run_log(output):
            config_hashes={}
            for name,cfg in variants:
                candidate_doc=copy.deepcopy(doc);candidate_doc['parameters']=cfg.dictionary()
                candidate_doc['threshold_origin']='VALIDATION_CANDIDATE_NOT_SELECTED'
                file=output/name/'config.json';write_json(file,candidate_doc);config_hashes[name]=sha256(file)
            plan['candidate_config_sha256']=config_hashes
            write_json(output/'plan.json',plan)
            runtime=OfflineModels(models,floor,a.device);engine=CachedValidationModels(runtime,cache,models,floor)
            rows=calibrate(items,manifest,root,variants,engine,output)
            for row in rows:row['candidate_config_sha256']=config_hashes[row['candidate_id']]
            if sha256(root/'manifest.json')!=plan['dataset_manifest_sha256'] or sha256(a.grid)!=plan['grid_sha256'] or sha256(a.base_config)!=plan['base_config_sha256']:
                raise WurError('dataset/grid/config changed during calibration')
            if any(sha256(Path(model['path']))!=model['sha256'] for model in models.values()):raise WurError('model weights changed')
            choice=select_recommendation(rows)
            recommended=copy.deepcopy(doc);recommended['parameters']=choice['parameters']
            recommended.update(threshold_origin='SELECTED_ON_FULL_104_VALIDATION_ONLY',calibration_evidence={
                'directory':str(output),'split':'val','source_image_ids':plan['source_image_ids'],'grid_sha256':plan['grid_sha256'],
                'metric_protocol':'WUR_GT_VISIBILITY_MASK_V2','candidate_id':choice['candidate_id']})
            write_json(output/'recommended_config.json',recommended)
            recommendation={'status':'PROVISIONAL_VALIDATION_RECOMMENDATION','candidate_id':choice['candidate_id'],
                'config_sha256':sha256(output/'recommended_config.json'),'chosen_metrics':choice['metrics'],
                'selection_rule':plan['selection_rule'],'model_improvement_claim':False,'READY_FOR_CUT':False,
                'tradeoff':{'precision':choice['metrics']['precision'],'recall':choice['metrics']['recall'],
                    'fp':choice['metrics']['fp'],'fn':choice['metrics']['fn'],
                    'bbox_identity_or_geometry_mismatch_rate':choice['metrics']['pose_bbox_identity_or_geometry_mismatch_rate']},
                'baseline_expanded_roi_metrics':rows[2]['metrics'],'cache_hits':engine.hits,'GPU_predict_calls':engine.misses}
            write_json(output/'comparison.json',rows);write_json(output/'recommendation.json',recommendation)
            write_csv(output/'comparison.csv',[dict(candidate_id=r['candidate_id'],roi_mode=r['roi_mode'],
                candidate_config_sha256=r['candidate_config_sha256'],parameters_sha256=r['parameters_sha256'],
                effective_context_margin=r['effective_context_margin'],**r['metrics']) for r in rows],
                ['candidate_id','roi_mode','candidate_config_sha256','parameters_sha256','effective_context_margin',*rows[0]['metrics'].keys()])
            (output/'report.md').write_text('# Validation-only calibration — PROVISIONAL\n\n104 validation images; no test-set selection. GT ROI is an oracle control, never used to choose the E2E config.\n\n'+
                f'Recommended candidate: {choice["candidate_id"]}. Config SHA: {recommendation["config_sha256"]}.\n\n'+
                f'Detect precision={choice["metrics"]["precision"]}, recall={choice["metrics"]["recall"]}; compare all FP/FN/PCK/coverage in comparison.csv.\n\n'+
                'Use recommended_config.json once on test after freezing it; do not select another config from test results. READY_FOR_CUT=false.\n',encoding='utf-8')
            write_json(output/'completed.json',{'status':'PASS','input_count':104,'split':'val','recommended_config_sha256':recommendation['config_sha256'],'training_started':False})
            print('PASS validation calibration:',output,flush=True)
        return 0
    except (WurError,OSError,ValueError,KeyError,RuntimeError) as exc:
        if output:write_json(output/'failure.json',{'status':'FAIL','error':str(exc),'training_started':False})
        p.exit(2,f'FAIL: {exc}\n')


if __name__=='__main__':raise SystemExit(main())
