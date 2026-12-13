"""Update only gallery navigation links; preserve original HTML and all audit evidence."""
import re
from urllib.parse import urlencode
from pathlib import Path
from wur_dataset import HARVEST,load_json,write_json,sha256,WurError
from prepare_wur_geometry_focus import AUDIT,DEFAULT_FOCUS


def update(report=HARVEST/'reports/wur_focused_geometry_20261031'):
    report=Path(report);report.mkdir(parents=True,exist_ok=True)
    cases={c['case_id']:c for c in load_json(DEFAULT_FOCUS/'manifest.json')['cases']};receipt=[]
    for label,directory in [('main',AUDIT),('association',AUDIT/'supplemental/association_review')]:
        path=directory/'index.html';text=path.read_text(encoding='utf-8');backup=report/f'{label}-gallery-original.html'
        if backup.exists():raise WurError('navigation snapshot already exists; refusing overwrite')
        backup.write_bytes(path.read_bytes());before=sha256(path);count=0
        def replace(match):
            nonlocal count
            article=match.group(0);case_id=re.search(r'<h3>\d+ ([^<]+)</h3>',article).group(1);case=cases[case_id]
            query=urlencode({'wur':'1','geometry':'1','case':case_id,'image_id':case['source_image_id'],
                'annotation_id':case['source_annotation_id'] if case['source_annotation_id'] is not None else 'none',
                'task':case['task'],'keypoint':case['default_keypoint']})
            article,n=re.subn(r'(annotation_review\.html)\?[^"<>]+',lambda m:m.group(1)+'?'+query,article)
            if n!=1:raise WurError('expected exactly one reviewer link per card')
            count+=1;return article
        text=re.sub(r'<article\b.*?</article>',replace,text,flags=re.S)
        path.write_text(text,encoding='utf-8')
        receipt.append({'path':str(path),'before_sha256':before,'after_sha256':sha256(path),'backup':str(backup),'links':count})
    write_json(report/'gallery_navigation_receipt.json',{'only_html_navigation_changed':True,'files':receipt})
    print('PASS: focused deep links updated',sum(r['links'] for r in receipt))


if __name__=='__main__':update()
