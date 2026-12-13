import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wur_runtime import assert_task_ready,validate_resume_path
from wur_dataset import WurError,HARVEST

class WurGateTests(unittest.TestCase):
    def test_unreviewed_candidate_cannot_train_even_if_boolean_ready_is_set(self):
        manifest={'training_status':'READY_FOR_TRAINING','scene_independence':'UNKNOWN','samples':[],
                  'task_readiness':{'detect':{'status':'READY_FOR_TRAINING'}}}
        with self.assertRaisesRegex(WurError,'scene'):assert_task_ready(manifest,'detect')

    def test_resume_cannot_target_existing_laboro_checkpoint(self):
        with self.assertRaisesRegex(WurError,'isolated WUR'):validate_resume_path(HARVEST.parent/'runs/detect/cherry_yolo11n/weights/last.pt')

if __name__=='__main__':unittest.main()
