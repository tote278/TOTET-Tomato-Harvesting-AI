"""Read immutable human geometry events and propose validation-only follow-up cases."""
from __future__ import annotations
import argparse,csv,html,json,math
from collections import defaultdict,Counter
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlencode
from wur_dataset import HARVEST,load_json,sha256,write_json,WurError
from prepare_wur_geometry_focus import DEFAULT_FOCUS
from wur_geometry_review_store import validate_envelope,evidence_identity_warnings,timestamp

DEFAULT_OUTPUT=HARVEST/'reports/wur_human_review_20261031'


def physical(record):
    t=record['target'];return t['task'],t['source_image_id'],t['source_annotation_id']


def scope(record):
    t=record['target'];return (*physical(record),t['scope'],t['keypoint_name'])


def canonical(record):return json.dumps(record,sort_keys=True,ensure_ascii=False,separators=(',',':'))


def collect(paths,manifest):
    """Historical validity is separate from text consistency; never rewrite an event."""
    events={};invalid=[];sources=[];conflicting_ids=set();occurrences=0
    for path in sorted(map(Path,paths)):
        source={'path':str(path.resolve()),'sha256':sha256(path)};sources.append(source)
        try:
            envelope=load_json(path);validate_envelope(envelope,manifest)
        except (ValueError,KeyError,TypeError) as exc:
            invalid.append({**source,'error':str(exc)});continue
        for record in envelope['decisions']:
            occurrences+=1;rid=record['review_id']
            if rid in events:
                if canonical(events[rid]['record'])!=canonical(record):
                    conflicting_ids.add(rid);events[rid].setdefault('conflicting_versions',[]).append({'record':record,'source':source})
                events[rid]['sources'].append(source)
            else:events[rid]={'record':record,'sources':[source],'warnings':evidence_identity_warnings(record)}
    rows=list(events.values())
    for rid in conflicting_ids:events[rid]['warnings'].append({'code':'IMMUTABLE_EVENT_ID_CONFLICT','selection_blocked':True})
    # Exact text reuse across physical targets is a warning, not an inferred GT verdict.
    text_groups=defaultdict(list);equivalents=defaultdict(list)
    for row in rows:
        r=row['record'];text=(' '.join(r['notes'].split()),' '.join(r['evidence'].split()))
        text_groups[text].append(row);equivalents[(r['case_id'],scope(r),r['reviewer'],r['verdict'],text)].append(row)
    for group in text_groups.values():
        if len({physical(row['record']) for row in group})>1:
            for row in group:row['warnings'].append({'code':'CROSS_TARGET_IDENTICAL_TEXT','other_event_ids':[x['record']['review_id'] for x in group if physical(x['record'])!=physical(row['record'])]})
    for group in equivalents.values():
        if len(group)>1:
            for row in group:row['warnings'].append({'code':'REPEATED_EQUIVALENT_EVENT','same_target_event_ids':[x['record']['review_id'] for x in group if x is not row]})
    grouped=defaultdict(list)
    for row in rows:grouped[row['record']['case_id']].append(row)
    cases=[]
    for case_id,group in sorted(grouped.items()):
        ordered=sorted(group,key=lambda x:(timestamp(x['record']['reviewed_utc']),x['record']['review_id']))
        top_time=timestamp(ordered[-1]['record']['reviewed_utc']);top=[x for x in ordered if timestamp(x['record']['reviewed_utc'])==top_time]
        # Equal-time disagreement has no arbitrary filename/UUID tiebreaker.
        tie=len({canonical({k:v for k,v in row['record'].items() if k not in ('review_id','viewports')}) for row in top})>1
        blocked=any(row['record']['review_id'] in conflicting_ids for row in ordered)
        selected=None if tie or blocked else top[-1]['record']
        warnings=[{'event_id':row['record']['review_id'],**warning} for row in ordered for warning in row['warnings']]
        if tie:warnings.append({'code':'LATEST_TIMESTAMP_CONFLICT','selection_blocked':True})
        per_scope=[];scopes=defaultdict(list)
        for row in ordered:scopes[scope(row['record'])].append(row)
        for key,items in scopes.items():
            last=items[-1]['record'];at_time=[x['record'] for x in items if timestamp(x['record']['reviewed_utc'])==timestamp(last['reviewed_utc'])]
            unique={canonical({k:v for k,v in r.items() if k not in ('review_id','viewports')}) for r in at_time}
            per_scope.append({'target':last['target'],'latest_event_id':last['review_id'] if len(unique)==1 and not blocked else None,
                'latest_verdict':last['verdict'] if len(unique)==1 and not blocked else None,'event_count':len(items)})
        cases.append({'case_id':case_id,'event_count':len(ordered),'latest_event_id':selected['review_id'] if selected else None,
            'latest_verdict':selected['verdict'] if selected else None,'latest_record':selected,'latest_per_scope':per_scope,
            'latest_warnings':events[selected['review_id']]['warnings'] if selected else [],
            'event_ids':[x['record']['review_id'] for x in ordered],'warnings':warnings})
    return {'schema':'wur_human_geometry_summary_v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'dataset_manifest_sha256':manifest['dataset_manifest_sha256'],'bundle_fingerprint':manifest['bundle_fingerprint'],
        'file_count':len(sources),'event_occurrences':occurrences,'unique_event_count':len(rows),'case_count':len(cases),
        'latest_verdict_counts':dict(Counter(c['latest_verdict'] or 'UNKNOWN_CONFLICT' for c in cases)),
        'identity_inconsistent_event_count':sum(any(w['code']=='EVIDENCE_TARGET_IDENTITY_MISMATCH' for w in row['warnings']) for row in rows),
        'invalid_files':invalid,'conflicting_event_ids':sorted(conflicting_ids),'sources':sources,'events':rows,'cases':cases,
        'coverage_complete':False,'sample_review_status':'UNCHANGED','scene_independence':'UNKNOWN','READY_FOR_CUT':False}


def point_measure(case,kind):
    region=case['oracle_region'] if kind=='oracle' else case['predicted_region'];i=case['keypoint_names'].index(case['default_keypoint'])
    values=case['gt_annotation']['keypoints'];visibility=values[i*3+2]
    selected=None if not region or region['selected_index'] is None else region['candidates'][region['selected_index']]
    p=None if selected is None else selected['keypoints'][i]
    gt=values[i*3:i*3+2] if visibility in (1,2) else None
    return {'keypoint':case['default_keypoint'],'visibility':visibility,'gt_xy_source_px':gt,
        'prediction_xy_source_px':p['xy_source_px'] if p else None,'confidence':p['confidence'] if p else None,
        'error_px':math.dist(gt,p['xy_source_px']) if gt is not None and p else None}


def propose(manifest,summary,limit=20):
    if not 1<=limit<=20:raise WurError('follow-up limit must be1..20')
    reviewed={physical(row['record']) for row in summary['events']}
    pool=[c for c in manifest['cases'] if c['split']=='val' and c['gt_annotation'] is not None and c['gt_roi'] and
        c['default_prediction_kind']=='oracle' and (c['task'],c['source_image_id'],c['source_annotation_id']) not in reviewed and point_measure(c,'oracle')['error_px'] is not None]
    rank=lambda c:(-point_measure(c,'oracle')['error_px'],c['source_image_id'],c['source_annotation_id'])
    high=[]
    for task,quota in [('peduncle_pose',7),('petiole_pose',8)]:
        high.extend((c,'GT_ROI_DISAGREEMENT') for c in sorted([x for x in pool if x['task']==task and x['audit_category']=='KEYPOINT_LOCALIZATION_ERROR'],key=rank)[:quota])
    images={c['source_image_id'] for c,_ in high}
    controls=sorted([c for c in pool if c['audit_category']=='GEOMETRY_PASS'],key=lambda c:(c['source_image_id'] not in images,point_measure(c,'oracle')['error_px'],c['source_image_id']))
    picks=(high+[(c,'CONTROL_SAME_IMAGE' if c['source_image_id'] in images else 'CONTROL_GEOMETRY_PASS') for c in controls[:5]])[:limit]
    rows=[];seen=set()
    for c,reason in picks:
        key=(c['task'],c['source_image_id'],c['source_annotation_id'])
        if key in seen:continue
        seen.add(key)
        link='/harvest_ai/scripts/annotation_review.html?'+urlencode({'wur':1,'geometry':1,'case':c['case_id'],
            'image_id':c['source_image_id'],'annotation_id':c['source_annotation_id'],'task':c['task'],'keypoint':c['default_keypoint']})
        rows.append({'priority':len(rows)+1,'case_id':c['case_id'],'source_image_id':c['source_image_id'],
            'source_annotation_id':c['source_annotation_id'],'task':c['task'],'keypoint':c['default_keypoint'],
            'reason':reason,'oracle':point_measure(c,'oracle'),'e2e':point_measure(c,'e2e'),'source_url':c['source']['url'],
            'source_filename':c['source']['source_filename'],'case_sha256':c['case_sha256'],'reviewer_url':link,
            'review_status':'PROPOSED_UNREVIEWED','READY_FOR_CUT':False})
    return {'schema':'wur_geometry_followup_proposals_v1','split':'val','max_cases':20,'cases':rows,
        'selection':'Existing frozen validation audit only: up to7peduncle and8petiole GT ROI disagreements, then5GT ROI controls (same-image controls first); exclude all previously targeted instances. No threshold tuning.',
        'limitations':['Prioritized model–GT disagreement is not evidence that GT is incorrect.','Existing gallery GT ROI geometry-pass controls are petiole only; no independent scene or representative prevalence claim.'],
        'dataset_manifest_sha256':manifest['dataset_manifest_sha256'],'bundle_fingerprint':manifest['bundle_fingerprint'],'READY_FOR_CUT':False}


def write_outputs(summary,proposals,output,report):
    output=Path(output).resolve();report=Path(report).resolve();reports=(HARVEST/'reports').resolve()
    if not output.is_relative_to(reports) or not report.is_relative_to(reports):raise WurError('summary/proposals must stay under harvest_ai/reports')
    write_json(output/'summary.json',summary);write_json(output/'next_validation_cases.json',proposals)
    with (output/'next_validation_cases.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        fields=['priority','source_image_id','source_annotation_id','task','keypoint','reason','oracle_error_px','e2e_error_px','reviewer_url']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for c in proposals['cases']:writer.writerow({k:c.get(k) for k in fields[:6]}|{'oracle_error_px':c['oracle']['error_px'],'e2e_error_px':c['e2e']['error_px'],'reviewer_url':c['reviewer_url']})
    rows=['# WUR HUMAN REVIEW SUMMARY — 2026-10-31','',
        f"Nguồn: **{summary['file_count']} versioned files / {summary['unique_event_count']} event UUID / {summary['case_count']} case**. Chỉ tổng hợp quyết định đã có, không tạo verdict. Tất cả event và SHA được giữ trong [summary JSON](wur_human_review_20261031/summary.json).",'',
        '| Case | Scope | Events | Latest verdict | Reviewer / UTC | Latest event |','|---|---|---:|---|---|---|']
    for c in sorted(summary['cases'],key=lambda c:c['latest_record']['target']['source_image_id'] if c['latest_record'] else -1):
        r=c['latest_record'];t=r['target'] if r else {};rows.append(f"| image{t.get('source_image_id','?')} / ann{t.get('source_annotation_id','?')} | {t.get('keypoint_name') or t.get('scope','?')} | {c['event_count']} | {c['latest_verdict'] or 'UNKNOWN_CONFLICT'} | {r['reviewer']+' / '+r['reviewed_utc'] if r else 'conflict'} | `{c['latest_event_id']}` |")
    rows+=['','Latest được chọn theo `reviewed_utc` có timezone; không dựa vào mtime/thứ tự filename. Cùng UUID khác nội dung hoặc mâu thuẫn timestamp sẽ chặn chọn latest. `summary.json` giữ toàn bộ event, nguồn/SHA, warnings và latest theo scope; verdict của một keypoint không thay thế các keypoint khác.','','| Kiểm tra | PASS / FAIL / UNKNOWN | Evidence |','|---|---|---|',
        f"| Schema / provenance lịch sử | {'PASS' if not summary['invalid_files'] and not summary['conflicting_event_ids'] else 'FAIL'} | Validate từng envelope với frozen focus manifest; {len(summary['invalid_files'])}file invalid. |",
        '| Next/Previous giữ nhầm Notes/Evidence | UNKNOWN — không tái hiện | [Before](wur_human_review_20261031/navigation-before.json) và [after](wur_human_review_20261031/navigation-after.json): case mới trống; quay lại chỉ phục hồi đúng draft. Dropdown, đổi keypoint, rapid navigation cũng được kiểm tra. Không sửa logic điều hướng khi chưa có reproduction. |',
        '| Save chấp nhận evidence có explicit ID khác target | FAIL trước sửa; PASS sau sửa | Cùng reproduction209/21768 với prefix725/21919 được Save chấp nhận trước sửa và chặn trước POST sau sửa. Backend new-save guard cũng có regression. |',
        '| Tính nhất quán toàn bộ lịch sử | FAIL — giữ nguyên evidence lỗi | Event209 đầu có prefix725/21919 và Notes/Evidence trùng hai event725. Event209 sau có nội dung đúng target, không còn mismatch ID; verdict giữ đúng như reviewer ghi. Không xóa/đổi event cũ, không tự suy ra nguyên nhân thao tác. |',
        '| Quy ước giải phẫu Pd_end/Pd | UNKNOWN | Ba target UNCLEAR; một reviewer GT_CORRECT chỉ cho Petiole/Pd ann21768. Không suy ra quy ước đầy đủ, nhãn GT sai, coverage hay hiệu năng model. |',
        '| READY_FOR_CUT | FALSE | Không có nhãn cuống riêng từng quả; gate/scene independence/GT không đổi. |','',
        'Cảnh báo inconsistency (không tự loại event khỏi lịch sử):']
    for c in summary['cases']:
        codes=Counter(w['code'] for w in c['warnings'])
        if codes:rows+=['',f"- `{c['case_id']}`: "+', '.join(f'{code}×{count}' for code,count in sorted(codes.items()))+'.']
    rows+=['','`CROSS_TARGET_IDENTICAL_TEXT` cũng được gắn vào event725 vì trùng text với event209; **không có nghĩa verdict725 sai**. `REPEATED_EQUIVALENT_EVENT` ở274/725 là hai event UUID khác nhau với cùng nội dung; giữ cả hai, không tính thành hai instance/coverage. Lịch sử event209 có mâu thuẫn ID được giữ nguyên; UUID/latest được nêu trong bảng và summary JSON. Không có log keystroke/clipboard/video thao tác để kết luận tại sao text bị lặp.','',
        'Sửa code chỉ cho lỗi Save đã chứng minh: kiểm tra explicit leading `image… / ann…` trong Notes/Evidence ở bước tạo event mới và API new-save. Các nhắc đến case khác ở phần sau để đối chiếu vẫn được phép. Free text không ghi ID không thể được kiểm tra ngữ nghĩa tự động. Import/validate lịch sử vẫn giữ event cũ hợp lệ về schema, kèm warning trong summary; không viết lại review gốc. Sau cập nhật cần Ctrl+F5 trang và khởi động lại server để API dùng code mới.','',
        f"## Đề xuất {len(proposals['cases'])} case validation tiếp theo",'',proposals['selection'],'',
        'Đây là **PROPOSED_UNREVIEWED**, không phải verdict hoặc bằng chứng coverage. Chỉ dùng validation, không dùng test/chọn threshold. Ưu tiên xác minh endpoint/branch vật lý trên GT ROI ngay cả khi Detect không tham gia; đối chứng geometry-pass chỉ là quan sát so với GT đã cung cấp. Hai đối chứng cùng source image giúp so sánh cấu trúc, không chứng minh scene independence.','',
        '| # | Image / ann | Task / keypoint | Lý do | GT ROI error px | E2E error px | Reviewer |','|---:|---|---|---|---:|---:|---|']
    num=lambda value:'N/A' if value is None else f'{value:.3f}'
    for c in proposals['cases']:
        rows.append(f"| {c['priority']} | {c['source_image_id']} / {c['source_annotation_id']} | {c['task']} / {c['keypoint']} | {c['reason']} | {num(c['oracle']['error_px'])} | {num(c['e2e']['error_px'])} | [Mở](http://127.0.0.1:8787{c['reviewer_url']}) |")
    rows+=['','Giới hạn: gallery hiện có chỉ có GT ROI geometry-pass controls Petiole; batch này không cân bằng hai task và không dùng ước lượng tỷ lệ lỗi toàn dataset. [Queue JSON](wur_human_review_20261031/next_validation_cases.json), [CSV](wur_human_review_20261031/next_validation_cases.csv), [gallery liên kết](wur_human_review_20261031/next_validation_cases.html). Khi review hãy mô tả dấu mốc giải phẫu, visibility/occlusion và điểm chưa rõ; không dùng prediction làm GT mới.','',
        'Kiểm thử và bảo toàn: [verification](wur_human_review_20261031/verification.json), [integrity](wur_human_review_20261031/integrity.json). Không train/inference, sửa nhãn/model, HEF hoặc Pi/robot.']
    report.write_text('\n'.join(rows)+'\n',encoding='utf-8')
    cards=['<meta charset="utf-8"><title>WUR next validation reviews</title><style>body{font:16px system-ui;max-width:1050px;margin:24px}li{margin:20px 0}</style><h1>Validation: proposed follow-up cases</h1><p>PROPOSED_UNREVIEWED; no verdict/coverage. READY_FOR_CUT=false.</p><ol>']
    for c in proposals['cases']:cards.append(f'<li><a href="{html.escape(c["reviewer_url"],quote=True)}">image{c["source_image_id"]} / ann{c["source_annotation_id"]} — {html.escape(c["task"])} / {c["keypoint"]}</a> · {c["reason"]} · GT ROI error {num(c["oracle"]["error_px"])}px · E2E {num(c["e2e"]["error_px"])}px</li>')
    (output/'next_validation_cases.html').write_text('\n'.join(cards+['</ol>']),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--reviews',type=Path,default=HARVEST/'reviews/wur_geometry_decisions');parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();manifest=load_json(DEFAULT_FOCUS/'manifest.json');summary=collect(args.reviews.glob('*.json'),manifest);proposals=propose(manifest,summary)
    write_outputs(summary,proposals,args.output,HARVEST/'reports/WUR_HUMAN_REVIEW_SUMMARY.md')
    print(f"Historical schema {'PASS' if not summary['invalid_files'] else 'FAIL'}; {summary['unique_event_count']}events/{summary['case_count']}cases; {len(proposals['cases'])}validation proposals; no review events written")
    return 1 if summary['invalid_files'] or summary['conflicting_event_ids'] else 0


if __name__=='__main__':raise SystemExit(main())
