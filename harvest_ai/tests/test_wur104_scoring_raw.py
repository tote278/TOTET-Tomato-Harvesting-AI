"""Saved-only decoder/scorer binding; no model inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest,json,hashlib,copy
import numpy as np
from harvest_ai.reports.score_wur_validation104 import verify_raw_prediction

class SavedScoringTests(unittest.TestCase):
    def test_canonical_real_reused_record_cannot_silently_drop_detections(self):
        root=Path(__file__).resolve().parents[2]
        protocol=root/'harvest_ai/reports/WUR-DETECT-AUDIT-20261101-040224-31fc2e/validation_plan/paired_validation_104.json'
        plan={'frozen_protocol_text':protocol.read_bytes().decode('utf-8'),'members':json.loads(protocol.read_text())['members'],'scores':{'A':.5,'B':.3}}
        receipt=json.loads((root/'harvest_ai/reports/WUR-PI-STAGE-20261101-022149-16bf99/pi_report/run.json').read_text())['models']['detect']['samples'][0]
        record={'arm':'A','image_id':123,'raw_sha256':receipt['raw_sha256'],
            'detections':[{'class_id':d['class_id'],'confidence':d['confidence'],'bbox_xyxy_source_px':d['xyxy']} for d in receipt['detections']]}
        raw=root/'harvest_ai/reports/WUR-PI-STAGE-20261101-022149-16bf99/pi_report/detect/raw_0.npz'
        self.assertTrue(verify_raw_prediction(plan,record,raw))
        tampered=copy.deepcopy(record);tampered['detections']=[]
        with self.assertRaises(ValueError):verify_raw_prediction(plan,tampered,raw)
        tampered=copy.deepcopy(record);tampered['detections'][0]['confidence']=.99
        with self.assertRaises(ValueError):verify_raw_prediction(plan,tampered,raw)

if __name__=='__main__':unittest.main()
