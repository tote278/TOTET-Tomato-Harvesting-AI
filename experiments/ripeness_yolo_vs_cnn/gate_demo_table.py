"""Standalone offline table of frozen gate predictions; reads only a new gate run."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path(__file__).resolve().parent/'runs/gates_val_v1')
    args=parser.parse_args()
    destination=args.run/'demo.html'
    if destination.exists(): raise FileExistsError(destination)
    rows=json.loads((args.run/'selected_predictions.json').read_text(encoding='utf-8'))
    assert all(r['source_key'].startswith('train:') for r in rows)
    payload=json.dumps(rows).replace('<','\\u003c')
    html='''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Validation gate demo</title>
<style>body{font:16px system-ui;margin:24px;background:#fafafa;color:#18232a}label{margin-right:20px}select{padding:8px}table{border-collapse:collapse;width:100%;margin-top:18px;background:white}th,td{padding:8px;text-align:left;border-bottom:1px solid #ddd}th{background:#e8edf1;position:sticky;top:0}.reobs{background:#fff0c2}.ripe{color:#9d1e16;font-weight:bold}.changed{border-left:4px solid #d38a00}small{color:#455}</style>
<h1>Cổng xác nhận A/B/C — validation</h1><p>Giữ nguyên mọi box; không model forward. A: YOLO. B: YOLO-score ≥0.3750517666339874. C: YOLO-ripe AND CNN argmax ripe AND pCNN ≥0.437686562538147.</p>
<p>NEEDS_REOBSERVATION là từ chối xác nhận, không phải xóa box hoặc đổi GT. GT trống nghĩa là box không ghép được. Các nhãn GT chỉ dùng đánh giá offline.</p>
<label>Ảnh <select id="source"></select></label><label><input type="checkbox" id="changes">Chỉ box có thay đổi A/B/C</label><p id="count" role="status"></p>
<table><thead><tr><th>ID</th><th>GT</th><th>YOLO score</th><th>pCNN ripe</th><th>CNN argmax</th><th>A</th><th>B</th><th>C</th><th>Box xyxy</th></tr></thead><tbody id="body"></tbody></table>
<p><small>Chỉ là demo từ cache validation; PROTOCOL_PENDING=true · READY_FOR_CUT=false · execution_authorized=false.</small></p>
<script>const rows=PAYLOAD;const labels=['fully_ripe','partially_ripe','green'];const source=document.getElementById('source'), changes=document.getElementById('changes'),body=document.getElementById('body');const keys=[...new Set(rows.map(r=>r.source_key))];for(const key of keys){const o=document.createElement('option');o.value=key;o.textContent=key;source.append(o)}const first=rows.find(r=>r.B!==r.C);if(first)source.value=first.source_key;
function render(){body.replaceChildren();const all=rows.filter(r=>r.source_key===source.value);const selected=all.filter(r=>!changes.checked||r.A!==r.B||r.B!==r.C);document.getElementById('count').textContent=`Hiển thị ${selected.length}/${all.length} box. Bộ lọc này chỉ đổi cách xem bảng, không đổi metric.`;for(const r of selected){const tr=document.createElement('tr');if(r.A!==r.B||r.B!==r.C)tr.className='changed';const values=[r.detection_id,r.gt===null?'UNMATCHED':labels[r.gt],r.score.toFixed(6),r.cnn_ripe_probability.toFixed(6),labels[r.cnn_class_id],r.A,r.B,r.C,r.xyxy.map(x=>x.toFixed(2)).join(', ')];for(const value of values){const td=document.createElement('td');td.textContent=value;if(value==='NEEDS_REOBSERVATION')td.className='reobs';if(value==='fully_ripe')td.className='ripe';tr.append(td)}body.append(tr)}}source.addEventListener('change',render);changes.addEventListener('change',render);render();</script></html>'''
    destination.write_text(html.replace('PAYLOAD',payload),encoding='utf-8')
    print('Created',destination,'with',len(rows),'immutable validation box records')


if __name__=='__main__': main()
