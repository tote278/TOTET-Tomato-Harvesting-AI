"""Publish a new reviewer-selected WUR derivative; never alter the candidate or raw source."""
import argparse
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from wur_dataset import (HARVEST,DEFAULT_OUTPUT,TASKS,WurError,load_json,write_json,sha256,
                         validate_derivative,write_task_yaml,image_url)


def curate(dataset,reviews_path,split_review_path,output):
    dataset,output=Path(dataset).resolve(),Path(output).resolve()
    if output.exists():raise WurError(f'refusing existing curated output: {output}')
    if not output.is_relative_to(HARVEST/'datasets/normalized'):raise WurError('curated output must stay under normalized datasets')
    validation=validate_derivative(dataset)
    if validation['errors']:raise WurError('candidate failed validation: '+str(validation['errors'][:3]))
    manifest=load_json(dataset/'manifest.json');reviews=load_json(reviews_path);split_review=load_json(split_review_path)
    if reviews.get('schema')!='wur_review_decisions_v1' or reviews.get('derivative_manifest_sha256')!=sha256(dataset/'manifest.json'):
        raise WurError('reviews are not bound to this exact derivative manifest')
    choices=reviews.get('decisions',[])
    if len({r['sample_id'] for r in choices})!=len(choices):raise WurError('duplicate review sample ID')
    byid={s['sample_id']:s for s in manifest['samples']};selected=[]
    for decision in choices:
        if decision.get('status') not in {'UNKNOWN','REJECTED','REVIEWED'}:raise WurError('invalid review status')
        if decision['sample_id'] not in byid:
            if decision['sample_id'].startswith('quarantine:'):continue
            raise WurError('review references unknown candidate sample')
        if decision['status']!='REVIEWED':continue
        if not (decision.get('coverage_complete') is True and decision.get('annotations_verified') is True and
                str(decision.get('reviewer','')).strip() and str(decision.get('reviewed_utc','')).strip()):
            raise WurError(f'{decision["sample_id"]}: reviewed selection lacks annotation/coverage evidence')
        sample=dict(byid[decision['sample_id']]);sample['review_status']='REVIEWED';sample['annotation_coverage']='REVIEWED_COMPLETE_FOR_TASK'
        sample['review_evidence']=decision;selected.append(sample)
    if not selected:raise WurError('no reviewed, coverage-complete samples selected; no dataset published')
    used_groups={s['group_id'] for s in selected};group_evidence=split_review.get('group_evidence',{})
    groups_verified=(split_review.get('status')=='VERIFIED' and split_review.get('scene_independence')=='VERIFIED' and
        str(split_review.get('reviewer','')).strip() and str(split_review.get('reviewed_utc','')).strip() and
        bool(split_review.get('cross_group_independence_evidence')) and all(
            group_evidence.get(g,{}).get('status')=='VERIFIED' and bool(group_evidence[g].get('evidence')) for g in used_groups))
    readiness={}
    for task,spec in TASKS.items():
        samples=[s for s in selected if s['task']==task];counts=Counter(s['split'] for s in samples);reasons=[]
        if not groups_verified:reasons.append('independent scene-group review is missing or unverified')
        if any(not counts[split] for split in ('train','val','test')):reasons.append('train/val/test must all contain reviewed samples')
        for split in ('train','val','test'):
            present={int(line.split()[0]) for sample in samples if sample['split']==split for line in (dataset/sample['label_relpath']).read_text().splitlines() if line.strip()}
            if present!=set(range(len(spec['names']))):reasons.append(f'{split}: missing class coverage')
        readiness[task]={'status':'READY_FOR_TRAINING' if not reasons else 'NOT_READY','reasons':reasons,'sample_counts':dict(counts)}
    output.parent.mkdir(parents=True,exist_ok=True);staging=Path(tempfile.mkdtemp(prefix='.wur-curated-',dir=output.parent))
    for name in ('ATTRIBUTION.md','SOURCE_LICENCE.txt','SOURCE_README.md'):
        if (dataset/name).is_file():shutil.copyfile(dataset/name,staging/name)
    for task in TASKS:
        for split in ('train','val','test'):
            (staging/task/'images'/split).mkdir(parents=True);(staging/task/'labels'/split).mkdir(parents=True)
        write_task_yaml(staging,output,task)
    for sample in selected:
        for key in ('image_relpath','label_relpath'):shutil.copyfile(dataset/sample[key],staging/sample[key])
        sample['image_url']=image_url(output/sample['image_relpath'])
    all_ready=all(r['status']=='READY_FOR_TRAINING' for r in readiness.values())
    manifest.update(samples=selected,task_readiness=readiness,training_status='READY_FOR_TRAINING' if all_ready else ('PARTIALLY_READY' if any(r['status']=='READY_FOR_TRAINING' for r in readiness.values()) else 'NOT_READY'),
        scene_independence='VERIFIED' if groups_verified else 'UNKNOWN',benchmark_status='REVIEWED_GROUPS' if groups_verified else 'NOT_READY',
        sample_counts={task:dict(Counter(s['split'] for s in selected if s['task']==task)) for task in TASKS},
        curation={'candidate_root':str(dataset),'candidate_manifest_sha256':sha256(dataset/'manifest.json'),
                  'reviews_sha256':sha256(reviews_path),'split_review_sha256':sha256(split_review_path)})
    write_json(staging/'manifest.json',manifest);shutil.copyfile(reviews_path,staging/'reviews.json');shutil.copyfile(split_review_path,staging/'split_review.json')
    result=validate_derivative(staging,expected_root=output);write_json(staging/'validation_report.json',result)
    if result['errors']:raise WurError(f'curated validation failed: {result["errors"][:3]}; staging retained at {staging}')
    staging.rename(output);return readiness


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--reviews',type=Path,required=True);p.add_argument('--split-review',type=Path,required=True)
    p.add_argument('--output',type=Path,default=HARVEST/'datasets/normalized/wur_structural_curated')
    a=p.parse_args()
    try:print(json.dumps(curate(a.dataset,a.reviews,a.split_review,a.output),indent=2))
    except (WurError,OSError) as exc:p.exit(1,str(exc)+'\n')
if __name__=='__main__':main()
