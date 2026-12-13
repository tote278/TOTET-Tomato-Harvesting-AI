"""Outputs for validation-only confirmation gates; consumes in-memory results."""
import hashlib
import io
import json
from pathlib import Path

from confirmation_gates import CLASSES, REOBS, decisions, write, csv_write


def export_tables(out,rows,result):
    csv_write(out/'threshold_sweep.csv',[result['A']]+result['B_points']+result['C_points'])
    comparisons=[]
    for item in result['comparisons']:
        c=item['C']
        flat={'C_threshold':c['threshold'],'C_true_ripe':c['confirmed_true_ripe'],'C_false_ripe':c['confirmed_nonripe'],
              'C_recall':c['ripe_recall_matched'],'comparison':item['comparison'],'verdict':item['verdict']}
        for key in ['B_exact','B_lower_recall','B_higher_recall']:
            point=item.get(key)
            for field in ['threshold','confirmed_true_ripe','confirmed_nonripe','ripe_recall_matched','needs_reobservation_all_boxes','confirmed_ripe_unmatched']:
                flat[key+'_'+field]=point[field] if point else None
        comparisons.append(flat)
    csv_write(out/'recall_matched_comparison.csv',comparisons)
    selected=result['selected']; configs={'A':result['A'],'C':selected['C']}
    configs['B']=selected.get('B_exact') or selected.get('B_lower_recall') or selected['B_higher_recall']
    predictions={method:decisions(rows,method,point['threshold']) for method,point in configs.items()}
    output=[]
    for i,r in enumerate(rows):
        output.append(dict(r,**{method:CLASSES[labels[i]] for method,labels in predictions.items()}))
    write(out/'selected_predictions.json',output)
    csv_write(out/'selected_predictions.csv',output)
    overview=[dict(label='A_original',**result['A']),dict(label='C_pure_agreement',**result['primary_anchor']['C'])]
    if result['primary_anchor'].get('B_exact'):
        overview.append(dict(label='B_same_recall_as_agreement',**result['primary_anchor']['B_exact']))
    overview.extend(dict(label=method+'_selected_comparison',**point) for method,point in configs.items() if method!='A')
    csv_write(out/'overview.csv',overview)
    return configs


def plot(out,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    panels=[('confirmed_nonripe','Confirmed nonripe (denominator: all 721 matched nonripe)'),
            ('needs_reobservation_all_boxes','NEEDS_REOBSERVATION, all 1496 boxes'),
            ('confirmed_ripe_unmatched','Unmatched boxes confirmed ripe'),
            ('classification_coverage_matched','Classification coverage of matched pairs')]
    for ax,(field,title) in zip(axes.ravel(),panels):
        for method,color in [('B','tab:blue'),('C','tab:orange')]:
            points=result[method+'_points']
            ax.plot([p['ripe_recall_matched']*100 for p in points],[p[field] for p in points],'.-',markersize=2,linewidth=.7,label=method,color=color)
        a=result['A']; ax.scatter([a['ripe_recall_matched']*100],[a[field]],color='black',marker='*',s=110,label='A')
        anchor=result['primary_anchor']['C']
        ax.scatter([anchor['ripe_recall_matched']*100],[anchor[field]],facecolors='none',edgecolors='red',s=100,label='C agreement')
        ax.set(xlabel='True-ripe confirmation recall (% of all 189 matched ripe GT)',ylabel=title)
        ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.suptitle('Validation only: fixed detections and GT pairs; rejected ripe remain in recall denominator')
    fig.text(.5,.005,'Lines guide the eye. Comparisons require exact integer TP equality; no interpolation.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.025,1,.96]); fig.savefig(out/'tradeoffs.png',dpi=160); fig.savefig(out/'tradeoffs.svg'); plt.close(fig)


def demo(out,reader,rows,configs):
    from PIL import Image,ImageOps,ImageDraw
    selected=[r for r in rows if r['source_key']=='train:73']
    source='../../laboro_little/train/IMG_1160.jpg'
    content=reader.get(source)
    if {r['source_sha256'] for r in selected}!={hashlib.sha256(content).hexdigest()}:
        raise ValueError('Demo source SHA differs from validation cache')
    with Image.open(io.BytesIO(content)) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
    thumb=ImageOps.contain(im,(700,850)); scale=thumb.width/im.width
    canvas=Image.new('RGB',(thumb.width*3,thumb.height+55),'white'); draw=ImageDraw.Draw(canvas)
    records=[]
    for col,method in enumerate(['A','B','C']):
        offset=col*thumb.width; point=configs[method]
        canvas.paste(thumb,(offset,55))
        draw.text((offset+4,5),f'{method}: '+('YOLO original' if method=='A' else f'confirmation threshold {point["threshold"]:.8g}'),fill='black')
        draw.text((offset+4,25),'REOBS = NEEDS_REOBSERVATION; identical boxes',fill='black')
        labels=decisions(selected,method,point['threshold'])
        for r,label in zip(selected,labels):
            b=r['xyxy']; box=[b[0]*scale+offset,b[1]*scale+55,b[2]*scale+offset,b[3]*scale+55]
            draw.rectangle(box,outline=['red','orange','lime','cyan'][label],width=2)
            text=f'#{r["detection_id"]} '+('REOBS' if label==REOBS else CLASSES[label])
            bounds=draw.textbbox((box[0],box[1]),text); draw.rectangle(bounds,fill='black'); draw.text((box[0],box[1]),text,fill='white')
            records.append({'method':method,'source_key':r['source_key'],'detection_id':r['detection_id'],'xyxy':r['xyxy'],'output':CLASSES[label]})
    canvas.save(out/'demo_ABC.jpg')
    write(out/'demo_ABC.json',{'source_key':'train:73','source_sha256':selected[0]['source_sha256'],'outputs':records,'no_model_forward':True})


def percent(value): return f'{value*100:.2f}%'


def table_row(label,p):
    return f'| {label} | {p["threshold"]:.10g} | {p["confirmed_nonripe"]}/{p["nonripe_denominator_matched"]} ({percent(p["nonripe_confirmation_rate"])}) | {p["confirmed_true_ripe"]}/{p["ripe_denominator_matched"]} ({percent(p["ripe_recall_matched"])}) | {p["needs_reobservation_all_boxes"]} / {p["needs_reobservation_matched"]} | {p["confirmed_ripe_unmatched"]} |'


def report(out,result,previous,locked,cost,configs):
    a=result['A']; anchor=result['primary_anchor']; selected=result['selected']; counts=result['nonzero_exact_counts']
    lines=['# Validation-only: cổng xác nhận YOLO-score và CNN', '',
           'Ngày 17/11/2026, laptop Windows `D:\\laboro_tomato_little`. Không train/model-forward, không đọc lại official test để tính metric/chọn ngưỡng. Đọc REPORT/CHECKPOINT cũ theo yêu cầu; số test có sẵn trong tài liệu không đi vào thuật toán. Kết quả cũ và `runs/cnn_v1` giữ nguyên.', '',
           '## Kết luận', '',
           f'Khuyến nghị theo protocol đã viết trước sweep: **{result["recommendation"]}**. Cổng CNN thuần đồng ý (C, ngưỡng 0) so với B tại recall bằng nhau: **{anchor["verdict"]}**.', '',
           f'Trên toàn bộ đường so sánh, tại recall khớp chính xác và TP>0: C ít lỗi hơn ở **{counts["C_better"]}** mức, bằng ở **{counts["tie"]}**, nhiều lỗi hơn ở **{counts["B_better"]}**. Có **{counts["UNKNOWN_no_exact_recall"]}** mức không có B khớp; chỉ báo hai lân cận, không coi là ngang nhau. Các mức này tương quan và không phải các phép thử độc lập.', '',
           ('C có vùng tốt hơn trên validation nhưng chỉ là **ứng viên**. Không chứng minh vượt trội trên dữ liệu mới. Rule ứng viên và B đối chứng được khóa trong `rule_locked.json` trước mọi đánh giá tương lai. Chưa có mức recall tối thiểu do người dùng đặt; điểm được chọn không đồng nghĩa đạt yêu cầu vận hành.' if result['recommendation']=='VALIDATION_CANDIDATE_ONLY' else 'Không tìm thấy C ít lỗi hơn B ở mức recall khớp chính xác. Đề xuất giữ **YOLO-only**; nếu cần cổng xác nhận, dùng ngưỡng score YOLO dựa trên mức recall chấp nhận được. Không triển khai thay đổi nào.'), '',
           '## A/B/C và mẫu số', '',
           '- A: nhãn YOLO gốc. B: chỉ xác nhận ripe khi YOLO đã báo ripe và score YOLO ≥ ngưỡng. C: chỉ xác nhận ripe khi YOLO đã báo ripe, CNN argmax=fully_ripe và pCNN(fully_ripe) ≥ ngưỡng.',
           '- B/C không qua cổng trả NEEDS_REOBSERVATION; dự đoán YOLO nonripe giữ nguyên. Không xóa detection, không nâng nonripe thành ripe, không chạy lại YOLO, không đổi NMS/ngưỡng detect hoặc matching.',
           '- 58 ảnh validation, 1.496 box, 910 cặp ghép cũ. Join bằng (source_key, detection_id), kiểm tra SHA/class/score/xyxy và tính một-một của cặp GT; không ghép lại.',
           '- Mẫu số lỗi chính: **721 GT nonripe đã ghép**, kể cả mọi ca từ chối. Mẫu số recall chính: **189 GT ripe đã ghép**, kể cả từ chối và ripe bị YOLO đoán nonripe. A chỉ có thể xác nhận tối đa 175/189; C không thể cứu ripe đã bị YOLO gán nonripe.',
           '- Validation có tổng 200 GT ripe và 11 ripe bị YOLO bỏ sót. Recall toàn GT = confirmed_true_ripe/200, lưu trong mọi dòng CSV; không dùng để làm nhỏ mẫu số khi từ chối.',
           '- 586 box không ghép được được báo riêng. Không mặc định chúng là quả không tồn tại hoặc nhãn sai vì có thể trùng box/IoU thấp/giới hạn GT.', '',
           'B/C ở đây khác ký hiệu thí nghiệm cũ: C là cổng AND, không phải CNN thay nhãn tất cả box.', '',
           '## So sánh tại recall tương đương', '',
           '| Phương án | Ngưỡng | Nonripe xác nhận chín /721 | Ripe xác nhận /189 | REOBS mọi box / đã ghép | Box không ghép xác nhận chín |',
           '|---|---:|---:|---:|---:|---:|',table_row('A gốc',a),table_row('C chỉ cần đồng ý',anchor['C'])]
    if anchor.get('B_exact'): lines.append(table_row('B cùng recall với C đồng ý',anchor['B_exact']))
    else:
        for key in ['B_lower_recall','B_higher_recall']:
            if anchor.get(key): lines.append(table_row(key+' (KHÔNG ngang recall)',anchor[key]))
    lines += [table_row('B tại điểm so sánh được chọn',configs['B']),table_row('C tại điểm so sánh được chọn',configs['C']), '',
              'Tất cả breakpoint score validation đủ điều kiện được quét (so sánh ≥, gồm cả endpoint từ chối hết). Ở mỗi số TP, đại diện lấy ít false-ripe nhất, rồi ít unmatched xác nhận ripe nhất, ít REOBS nhất, ngưỡng thấp hơn. B được chọn điểm tốt nhất tại đúng số TP đó, không chọn một B yếu để có lợi cho C. Nếu C tốt hơn ở vài mức, chọn mức TP cao nhất trong các mức đó theo protocol; nếu không thì giữ YOLO-only. Ngưỡng chính xác đầy đủ nằm trong JSON/CSV, không dùng số đã làm tròn trong bảng để chạy.', '',
              f'Tổng điểm sweep: B={len(result["B_points"])}, C={len(result["C_points"])}. [Toàn bộ sweep](threshold_sweep.csv), [so recall chính xác/lân cận](recall_matched_comparison.csv), [overview](overview.csv), [biểu đồ](tradeoffs.png), [SVG](tradeoffs.svg). Đường nối chỉ hướng dẫn mắt; không nội suy để tuyên bố recall ngang nhau.', '',
              '## Coverage và lỗi trên phần được chấp nhận', '',
              '| Điểm | Coverage mọi box | Coverage cặp ghép | Lỗi phân lớp / cặp ghép được chấp nhận | Recall ripe trên toàn 200 GT ripe |',
              '|---|---:|---:|---:|---:|']
    for method,p in configs.items():
        lines.append(f'| {method} | {percent(p["classification_coverage_all_boxes"])} | {percent(p["classification_coverage_matched"])} | {p["accepted_matched_classification_errors"]}/{p["accepted_matched_denominator"]} ({percent(p["accepted_matched_classification_error_rate"])}) | {p["confirmed_true_ripe"]}/200 ({percent(p["ripe_recall_all_gt"])}) |')
    lines += ['', 'Coverage ở đây là tỷ lệ box/cặp còn một nhãn 3 lớp thay vì REOBS; không phải recall phát hiện. Lỗi có điều kiện trên phần chấp nhận được báo phụ, không thay thế mẫu số lỗi/recall chính cố định.', '',
              '## Chi phí xử lý', '',
              'Phép thử hiện tại dùng cache, không phải benchmark triển khai mô hình. Gate-only đo trên các score đã ở RAM, 20 warmup rồi 100×10 lần; không crop/decode/YOLO/CNN. Số đo nhỏ có nhiễu scheduler/Python, không phải FPS hệ thống.', '',
              '| Gate | Mean ms cho cả 1.496 box | Mean ms/ảnh (chia 58) |', '|---|---:|---:|']
    for p in cost: lines.append(f'| {p["method"]} | {p["mean_ms_for_all_validation_boxes"]:.6f} | {p["amortized_mean_ms_per_image"]:.6f} |')
    latency=previous['latency']
    lines += ['',f'Chi phí thêm của crop+CNN toàn bộ box từ **lần validation cũ**, cùng model khóa và RTX 3060 Laptop: mean **{latency["per_image_mean_ms"]:.2f} ms/ảnh**, median **{latency["per_image_median_ms"]:.2f}**, p95 **{latency["per_image_p95_ms"]:.2f}**. Không đo lại hoặc cộng thành tốc độ end-to-end. YOLO-score B không cần CNN. Có thể chỉ chạy CNN trên {a["confirmed_true_ripe"]+a["confirmed_nonripe"]+a["confirmed_ripe_unmatched"]} box YOLO-ripe thay vì 1.496 box, nhưng latency của tối ưu này là **UNKNOWN**, không ước lượng tuyến tính từ số box.', '',
              '## Provenance, phạm vi và trạng thái', '',
              f'- YOLO SHA-256: `{locked["yolo_sha256"]}`; CNN SHA-256: `{locked["cnn_sha256"]}`. Model chỉ được hash, không load/forward/train.',
              '- Input chính: `../cnn_v1/yolo_val.json`, `../cnn_v1/evaluation_val/{predictions.json,matched_pairs.csv,metrics.json,missed_gt.json}`, config/lock và receipt hash cũ. Chỉ đọc metadata SHA trong receipt, không đọc các file official test được nó liệt kê.',
              '- Không đọc manifest trộn train/val/test, COCO test, ảnh test, cache/prediction test hoặc V4.1. Các source_key V4.1 Laboro train:185/226/242/187 bị chặn; validation membership khóa bằng hash cache cũ. Các nguồn V4.1 khác không thuộc cohort Laboro đã khóa.',
              '- Demo cố định ảnh validation train:73 (`IMG_1160.jpg`), kiểm tra source SHA, EXIF transpose, ba panel giữ đúng box/ID. [Demo](demo_ABC.jpg), [JSON](demo_ABC.json), [tất cả quyết định](selected_predictions.csv). Demo dùng điểm so sánh đã chọn, không chọn ảnh theo metric.',
              '- Validation đã được dùng chọn CNN trước đây và nay dùng khảo sát ngưỡng. Không có chứng cứ tổng quát hóa hoặc độc lập cây/phiên; SCENE_INDEPENDENCE=UNKNOWN. Không báo p-value hay gọi đây là benchmark độc lập.', '',
              '| Hạng mục | Trạng thái | Evidence |', '|---|---|---|',
              '| Hoàn tất validation-only, box/cặp và mẫu số cố định | PASS | summary.json, read_audit.json, selected_predictions.json |',
              '| C vượt B ở primary anchor đồng ý thuần | '+('PASS' if anchor['verdict']=='C_better' else ('UNKNOWN' if anchor['comparison']!='exact' else 'FAIL'))+' | primary_anchor trong summary.json |',
              '| Có vùng C ít false-ripe hơn B cùng recall | '+('PASS — chỉ ứng viên' if result['recommendation']=='VALIDATION_CANDIDATE_ONLY' else 'FAIL')+' | recall_matched_comparison.csv |',
              '| Hiệu quả trên RGB mới độc lập cây/phiên | UNKNOWN | Chưa có cohort mới; không đánh giá lại official test |',
              '| Chi phí CNN chỉ trên YOLO-ripe | UNKNOWN | Không chạy benchmark tối ưu đó |', '',
              'Các test mới và kiểm tra bảo toàn được lưu trong `tests.log`, `root_tests.log`, `preservation.json`, `verification.json`. Snapshot nguyên trạng dùng size/mtime cho các cây dữ liệu và artifact, **không đọc nội dung test để rehash**; các input validation/model và tài liệu cũ kiểm tra SHA. Phân biệt rõ đây không phải chứng minh byte-identical cho mọi ảnh test bằng rehash mới.', '',
              'Không chạy lại root dataset validator/CheckOnly hoặc test_experiment.py cũ trong lượt này vì chúng đọc cả official test hoặc artifact test, trái phạm vi validation-only mới. Các kết quả trước vẫn được giữ, không đổi thành “vừa chạy”. Root unit tests dùng dữ liệu tổng hợp được chạy riêng.', '',
              'Rule khóa chỉ dành cho nghiên cứu tiếp theo, không thay config vận hành. Muốn đánh giá ứng viên, cần bộ RGB **mới**, độc lập cây/phiên và nhãn khóa trước; dùng cùng cohort/box/GT để so A/B/C. Không dùng official test đã mở để tune lại.', '',
              '`PROTOCOL_PENDING=true` · `READY_FOR_CUT=false` · `execution_authorized=false`. Không Pi/camera/robot/HEF; chỉ độ chín cà chua bi thường RGB, không xác minh giống hay cuống riêng.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
