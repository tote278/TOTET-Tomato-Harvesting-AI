"""Summarize attributed reviewer exports only; suggestions and fixtures are not reviews."""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
from wur_dataset import HARVEST,DEFAULT_OUTPUT,WurError,load_json,write_json,sha256
from wur_priority import DEFAULT_BUNDLE

ANNOTATION_ERRORS={'bbox_wrong','missing_annotation','wrong_category','keypoint_position','keypoint_visibility','keypoint_order','crop_geometry_wrong'}
OTHER_REASONS={'accepted','duplicate','insufficient_context','image_quality','coverage_unknown','other','uncertain'}


def _timestamp(value):
    if not isinstance(value,str):raise ValueError('review timestamp must be ISO-8601 text')
    result=datetime.fromisoformat(value.replace('Z','+00:00'))
    if result.tzinfo is None:raise ValueError('review timestamp requires a timezone')
    return result.astimezone(timezone.utc)


def _rates(rows):
    accepted=sum(r['status']=='REVIEWED' for r in rows);rejected=sum(r['status']=='REJECTED' for r in rows);n=accepted+rejected
    errors=sum(r.get('reason_code') in ANNOTATION_ERRORS for r in rows if r['status']=='REJECTED')
    unclear=sum(r.get('reason_code') in {'other','uncertain','coverage_unknown',None,''} for r in rows if r['status']=='REJECTED')
    return {'accepted':accepted,'rejected':rejected,'decided':n,'confirmed_annotation_error_samples':errors,'uncoded_or_uncertain_rejections':unclear,
        'sample_rejection_rate':rejected/n if n else None,'confirmed_error_rate_lower_bound':errors/n if n else None,
        'confirmed_annotation_error_rate':errors/n if n and not unclear else None}


def summarize_exports(samples,exports,manifest_sha,priority=None):
    byid={s['sample_id']:s for s in samples};latest={};latest_time={};invalid=[];revisions=0;pair_latest={};pair_times={}
    for export_index,export in enumerate(exports):
        if export.get('synthetic_fixture') is True:raise WurError('synthetic fixture cannot be used as real reviewer evidence')
        if export.get('schema')!='wur_review_decisions_v1' or export.get('derivative_manifest_sha256')!=manifest_sha:
            raise WurError('review export schema/fingerprint does not match this derivative')
        seen=set()
        for decision in export.get('decisions',[]):
            sid=decision.get('sample_id')
            if sid in seen:raise WurError('duplicate decision sample ID in one export')
            seen.add(sid)
            try:
                if decision.get('synthetic_fixture') is True:raise ValueError('synthetic fixture decision is not human evidence')
                if sid not in byid:raise ValueError('unknown sample ID')
                status=decision.get('status')
                if status not in {'UNKNOWN','REVIEWED','REJECTED'}:raise ValueError('unsupported review status')
                if status=='UNKNOWN' and not decision.get('reviewer') and not decision.get('reviewed_utc'):continue
                if not isinstance(decision.get('reviewer'),str) or not decision['reviewer'].strip():raise ValueError('missing reviewer identity')
                stamp=_timestamp(decision.get('reviewed_utc'));sample=byid[sid]
                reason=decision.get('reason_code')
                if reason and reason not in ANNOTATION_ERRORS|OTHER_REASONS:raise ValueError('unknown reason code; do not infer meaning from notes')
                if status=='REVIEWED':
                    if sample.get('format_eligible',sample['task']!='quarantine') is not True:raise ValueError('quarantine cannot become an approved training sample')
                    if decision.get('coverage_complete') is not True or decision.get('annotations_verified') is not True:raise ValueError('approval lacks explicit coverage/annotation attestation')
                    if reason in ANNOTATION_ERRORS:raise ValueError('approval contradicts an annotation-error reason')
                if status=='REJECTED' and reason=='accepted':raise ValueError('rejection contradicts accepted reason')
                affected=decision.get('affected_annotation_ids',[])
                if not isinstance(affected,list) or not set(affected)<=set(sample.get('source_annotation_ids',[])):raise ValueError('affected annotation ID is not in sample')
                normalized=dict(decision)
                if not reason:normalized['reason_code']='accepted' if status=='REVIEWED' else None
                if sid in latest:
                    if stamp==latest_time[sid] and normalized!=latest[sid]:raise WurError(f'conflict: equal timestamp has different decisions for {sid}')
                    if stamp<latest_time[sid]:continue
                    if stamp>latest_time[sid]:revisions+=1
                latest[sid]=normalized;latest_time[sid]=stamp
            except WurError:raise
            except (ValueError,TypeError) as exc:invalid.append({'export_index':export_index,'sample_id':sid,'reason':str(exc)})
        known_pairs={p['pair_id']:p for p in (priority or {}).get('pairs',[])}
        for decision in export.get('pair_decisions',[]):
            try:
                pid=decision['pair_id']
                if pid not in known_pairs:raise ValueError('unknown pHash pair')
                if decision.get('synthetic_fixture') is True:raise ValueError('synthetic pair is not human evidence')
                if decision.get('verdict') not in {'SAME_SCENE_OR_DUPLICATE','DIFFERENT_CONTENT','UNSURE'}:raise ValueError('unsupported pair verdict')
                if not isinstance(decision.get('reviewer'),str) or not decision['reviewer'].strip():raise ValueError('missing pair reviewer')
                expected={str(known_pairs[pid]['image_a']),str(known_pairs[pid]['image_b'])}
                for field in ('image_ids','observed_image_ids'):
                    values=decision.get(field)
                    if not isinstance(values,list) or len(values)!=2 or set(map(str,values))!=expected:raise ValueError('pair source/observed image identities differ')
                if decision.get('viewed_both') is not True:raise ValueError('both pair source images were not observed')
                stamp=_timestamp(decision.get('reviewed_utc'))
                if pid in pair_latest and stamp==pair_times[pid] and decision!=pair_latest[pid]:raise WurError('conflict: equal timestamp pair verdict')
                if pid not in pair_times or stamp>=pair_times[pid]:pair_latest[pid]=decision;pair_times[pid]=stamp
            except WurError:raise
            except (KeyError,ValueError,TypeError) as exc:invalid.append({'export_index':export_index,'pair_id':decision.get('pair_id'),'reason':str(exc)})
    final=[d for d in latest.values() if d['status'] in {'REVIEWED','REJECTED'}]
    eligible_final=[d for d in final if byid[d['sample_id']].get('format_eligible',byid[d['sample_id']]['task']!='quarantine') is True]
    diagnostic_final=[d for d in final if d not in eligible_final]
    rates=_rates(final);strata={name:defaultdict(list) for name in ('task','split','group','class')};members={name:defaultdict(set) for name in strata}
    for sid,sample in byid.items():
        classes={a['class_name'] for a in sample.get('annotations',[])} or {'unlabelled_or_quarantine'}
        values={'task':{sample['task']},'split':{sample.get('split','none')},'group':{sample.get('group_id','quarantine')},'class':classes}
        for name,keys in values.items():
            for key in keys:
                members[name][key].add(sid)
                if sid in latest and latest[sid]['status'] in {'REVIEWED','REJECTED'}:strata[name][key].append(latest[sid])
    summaries={}
    for name,buckets in members.items():
        summaries['by_'+name]={key:{'candidate_samples':len(ids),'eligible_samples':sum(byid[sid].get('format_eligible',byid[sid]['task']!='quarantine') is True for sid in ids),
            **_rates(strata[name][key]),'undecided_samples':sum(sid not in latest or latest[sid]['status']=='UNKNOWN' for sid in ids)} for key,ids in sorted(buckets.items())}
    gaps=[{'dimension':name,'stratum':key,'eligible':row['eligible_samples'],'accepted':row['accepted'],'undecided':row['undecided_samples']}
          for name in ('task','split','group','class') for key,row in summaries['by_'+name].items() if row['eligible_samples'] and not row['accepted']]
    panels={}
    for panel,ids in (priority or {}).get('panels',{}).items():
        selected=[latest[sid] for sid in ids if sid in latest and latest[sid]['status'] in {'REVIEWED','REJECTED'}]
        panels[panel]={'suggested_samples':len(ids),**_rates(selected)}
    confirmed_ids=defaultdict(set)
    for d in final:
        if d['status']=='REJECTED' and d.get('reason_code') in ANNOTATION_ERRORS:confirmed_ids[byid[d['sample_id']]['task']].update(d.get('affected_annotation_ids',[]))
    clip_accepted=set();clip_rejected=set();clip_errors=set()
    for sid,entry in (priority or {}).get('entries',{}).items():
        clips=set(entry.get('clipped_annotation_ids',[]));decision=latest.get(sid,{})
        if decision.get('status')=='REVIEWED':clip_accepted.update(clips)
        elif decision.get('status')=='REJECTED':
            clip_rejected.update(clips)
            if decision.get('reason_code') in ANNOTATION_ERRORS:clip_errors.update(clips&set(decision.get('affected_annotation_ids',[])))
    return {'schema':'wur_real_review_statistics_v1','derivative_manifest_sha256':manifest_sha,
        'review_exports_supplied':len(exports),'eligible_candidate_samples':sum(s.get('format_eligible',s['task']!='quarantine') is True for s in samples),
        'diagnostic_only_samples':sum(s.get('format_eligible',s['task']!='quarantine') is not True for s in samples),
        'accepted_samples':rates['accepted'],'rejected_samples':rates['rejected'],'valid_final_decisions':rates['decided'],
        **rates,**summaries,'invalid_decisions':invalid,'later_revisions':revisions,'coverage_gaps':gaps,
        'rejection_reasons':dict(Counter(d.get('reason_code') or 'UNSPECIFIED' for d in final if d['status']=='REJECTED')),
        'confirmed_error_annotation_ids':{k:sorted(v) for k,v in confirmed_ids.items()},'by_priority_panel':panels,
        'summarized_population':'Top-level rates include all queue items; use eligible_dataset_statistics for derivative-only quality, excluding diagnostic quarantines.',
        'eligible_dataset_statistics':_rates(eligible_final),'diagnostic_statistics':_rates(diagnostic_final),
        'clip_review_coverage':{'suggested_annotation_cases':(priority or {}).get('clip_annotation_count',0),
            'annotations_in_approved_samples':len(clip_accepted),'annotations_in_rejected_samples_not_all_confirmed_wrong':len(clip_rejected),
            'reviewer_confirmed_error_annotation_ids':sorted(clip_errors),
            'not_yet_decided':(priority or {}).get('clip_annotation_count',0)-len(clip_accepted|clip_rejected)},
        'pair_verdicts':list(pair_latest.values()),'pair_verdict_counts':dict(Counter(d['verdict'] for d in pair_latest.values())),
        'benchmark_scene_independence':'UNKNOWN','training_gate_changed':False,'dev_only_enabled':False,
        'interpretation':'Rates describe attributed final sample decisions in the supplied exports, not population annotation-error estimates. Class strata overlap. Missing/uncertain rejection reasons keep annotation-error rate UNKNOWN. Pair DIFFERENT_CONTENT does not establish scene independence.'}


def write_statistics(dataset=DEFAULT_OUTPUT,bundle=DEFAULT_BUNDLE,review_paths=None,output_dir=None):
    dataset,bundle=Path(dataset),Path(bundle);output_dir=Path(output_dir or HARVEST/'reports').resolve()
    if not output_dir.is_relative_to((HARVEST/'reports').resolve()):raise WurError('statistics output must remain under harvest_ai/reports')
    priority=load_json(bundle/'priority.json') if (bundle/'priority.json').exists() else None
    queue=load_json(dataset/'review_queue.json');digest=sha256(dataset/'manifest.json')
    if queue['derivative_manifest_sha256']!=digest:raise WurError('queue fingerprint mismatch')
    if priority and priority['derivative_manifest_sha256']!=digest:raise WurError('priority fingerprint mismatch')
    samples=queue['samples']+(priority or {}).get('extra_samples',[])
    if review_paths is None:
        review_paths=[]
        for path in sorted((HARVEST/'reviews').glob('*.json')):
            value=load_json(path)
            if value.get('schema')=='wur_review_decisions_v1':review_paths.append(path)
    exports=[];receipts=[]
    for path in review_paths:
        path=Path(path).resolve()
        if path.is_relative_to((HARVEST/'tests').resolve()):raise WurError('test fixtures are not real reviewer exports')
        exports.append(load_json(path));receipts.append({'path':str(path),'sha256':sha256(path)})
    result=summarize_exports(samples,exports,digest,priority);result['input_receipts']=receipts
    output_dir.mkdir(parents=True,exist_ok=True);write_json(output_dir/'wur_review_statistics.json',result)
    lines=['# WUR reviewer statistics','',f'Reviewer export files supplied: {len(exports)}. Accepted: {result["accepted_samples"]}; rejected: {result["rejected_samples"]}.',
        '', 'No reviewer decisions are generated by this script. Suggestions/fixtures are excluded. Scene independence and official benchmark remain UNKNOWN; training gates are unchanged.',
        '', '| Task | Eligible candidates | Accepted | Rejected | Undecided |','|---|---:|---:|---:|---:|']
    for task,row in result['by_task'].items():lines.append(f'| {task} | {row["eligible_samples"]} | {row["accepted"]} | {row["rejected"]} | {row["undecided_samples"]} |')
    def percent(value):return 'UNKNOWN' if value is None else f'{value:.2%}'
    lines+=['',f'Sample rejection rate: {percent(result["sample_rejection_rate"])}. Confirmed annotation-error sample rate: {percent(result["confirmed_annotation_error_rate"])}.',
        f'Denominator: {result["valid_final_decisions"]} valid final REVIEWED/REJECTED sample decisions. Uncoded/uncertain rejections: {result["uncoded_or_uncertain_rejections"]}.',
        f'The rates above include ineligible diagnostic queue items. Derivative-only annotation-error rate: {percent(result["eligible_dataset_statistics"]["confirmed_annotation_error_rate"])}; denominator {result["eligible_dataset_statistics"]["decided"]}. Diagnostic-only decisions are reported separately.',
        '', 'Priority-selected reviews are biased toward suspected problems. The fixed-seed random panel is reported separately, but its task/split stratification is not a population-weighted error estimate. Class-level sample counts overlap; error-affected annotation counts require explicit annotation IDs from the reviewer.',
        '', f'Invalid decisions: {len(result["invalid_decisions"])}. Per-class, task, split, group, reasons, pair verdicts and missing strata are in wur_review_statistics.json and CSV.',
        '', 'No export files were found; all quality/error rates remain UNKNOWN.' if not exports else 'Only supplied, fingerprint-matching and attributed reviewer records contribute. Later timestamps replace earlier decisions; equal-time conflicts fail explicitly.']
    (output_dir/'wur_review_statistics.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (output_dir/'wur_review_statistics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['dimension','stratum','eligible','accepted','rejected','decided','undecided','sample_rejection_rate','confirmed_annotation_error_rate']);writer.writeheader()
        for dimension in ('task','split','group','class'):
            for key,row in result['by_'+dimension].items():writer.writerow({'dimension':dimension,'stratum':key,'eligible':row['eligible_samples'],'accepted':row['accepted'],'rejected':row['rejected'],'decided':row['decided'],'undecided':row['undecided_samples'],'sample_rejection_rate':row['sample_rejection_rate'],'confirmed_annotation_error_rate':row['confirmed_annotation_error_rate']})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,default=DEFAULT_OUTPUT);p.add_argument('--bundle',type=Path,default=DEFAULT_BUNDLE)
    p.add_argument('--reviews',type=Path,nargs='*',default=None);p.add_argument('--output-dir',type=Path,default=HARVEST/'reports');a=p.parse_args()
    try:
        result=write_statistics(a.dataset,a.bundle,a.reviews,a.output_dir)
        print(json.dumps({k:result[k] for k in ('review_exports_supplied','accepted_samples','rejected_samples','sample_rejection_rate','confirmed_annotation_error_rate','benchmark_scene_independence','training_gate_changed')},indent=2))
        return 1 if result['invalid_decisions'] else 0
    except (WurError,OSError) as exc:p.exit(2,str(exc)+'\n')
if __name__=='__main__':raise SystemExit(main())
