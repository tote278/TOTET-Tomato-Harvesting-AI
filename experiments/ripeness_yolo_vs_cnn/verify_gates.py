"""Verify only saved validation gate artifacts and preservation metadata."""
import hashlib
import json
import re
from pathlib import Path
from confirmation_gates import HERE,ROOT,ALLOWED,write

RUN=HERE/'runs/gates_val_v1'


def main():
    baseline=json.loads((RUN/'protected_before.json').read_text(encoding='utf-8'))
    changed=[]
    for relative,before in baseline['files'].items():
        p=ROOT/relative
        if not p.is_file(): changed.append(relative); continue
        st=p.stat()
        if st.st_size!=before['bytes'] or st.st_mtime_ns!=before['mtime_ns']: changed.append(relative)
        if 'sha256' in before and hashlib.sha256(p.read_bytes()).hexdigest()!=before['sha256']: changed.append(relative)
    history=(ROOT/'CHECKPOINT.md').read_bytes().endswith((RUN/'CHECKPOINT.before.md').read_bytes())
    write(RUN/'preservation.json',{'status':'PASS' if not changed and history else 'FAIL',
          'metadata_entries':len(baseline['files']),'changed':changed,'checkpoint_old_history_preserved':history,
          'scope':'size/mtime for old models/data/outputs incl test; SHA for old experiment docs/config/code. No test-content rehash.'})
    assert not changed and history
    locked=json.loads((RUN/'rule_locked.json').read_text(encoding='utf-8'))
    for filename,digest in locked['implementation_sha256'].items():
        assert hashlib.sha256((HERE/filename).read_bytes()).hexdigest()==digest
    audit=json.loads((RUN/'read_audit.json').read_text(encoding='utf-8'))
    assert set(audit['data_model_inputs_opened'])<=ALLOWED
    assert audit['official_test_files_opened']==audit['v41_images_opened']==audit['training_steps']==audit['model_forwards']==0
    for relative,entry in audit['data_model_inputs_opened'].items():
        assert hashlib.sha256((HERE/relative).read_bytes()).hexdigest()==entry['sha256']
    links=[]
    for name in ['README.md','REPORT.md']:
        for target in re.findall(r'\]\(([^)]+)\)',(RUN/name).read_text(encoding='utf-8')):
            # This receipt is generated below in the same successful command.
            assert target=='verification.json' or (RUN/target).exists(),target
            links.append(target)
    def log_text(name):
        b=(RUN/name).read_bytes()
        return b.decode('utf-16' if b.startswith(b'\xff\xfe') else 'utf-8')
    assert '21 passed' in log_text('tests.log')
    assert '47 passed' in log_text('root_tests.log')
    artifacts={p.relative_to(RUN).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in RUN.rglob('*')
               if p.is_file() and p.name!='verification.json'}
    write(RUN/'verification.json',{'status':'PASS','new_tests_passed':21,'root_synthetic_tests_passed':47,
          'model_and_input_sha_unchanged':True,'locked_implementation_sha_unchanged':True,'metadata_preservation_entries':len(baseline['files']),
          'official_test_content_reads':0,'links_checked':len(links),'artifact_sha256':artifacts,
          'unrun_checks':'Root dataset validator/CheckOnly and old experiment tests intentionally not rerun because they read official test; superseded by validation-only checks for this task.'})
    print('PASS: preserved metadata, checkpoint history, locked code, validation input hashes, 21+47 tests, links and artifact seal')


if __name__=='__main__': main()
