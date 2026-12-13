"""CLI QA uses named synthetic scenarios only; no physical measurement claims."""
import importlib,unittest
import tempfile
from pathlib import Path


class ReplayTests(unittest.TestCase):
    def test_synthetic_P0_scenarios_stop_and_never_authorize(self):
        api=importlib.import_module('harvest_ai.v2.active_vision_replay')
        for name in ['target-change','caller-zero-counter','capture-timeout','missing-calibration']:
            result=api.run_scenario(name)
            self.assertEqual(result['data_kind'],'SYNTHETIC_TEST');self.assertFalse(result['empirical_camera_or_robot_result'])
            for d in result['decisions']:
                self.assertFalse(d['READY_FOR_CUT']);self.assertFalse(d['execution_authorized']);self.assertFalse(d['motion_command_issued']);self.assertIsNone(d['proposed_pose'])
            self.assertNotIn('READY_FOR_CUT',[d['state'] for d in result['decisions']])
        self.assertEqual(api.run_scenario('target-change')['decisions'][-1]['state'],'STOP')
        self.assertEqual(api.run_scenario('caller-zero-counter')['decisions'][-1]['observation_attempts'],4)

    def test_trace_writer_refuses_ADS_and_real_data_paths(self):
        api=importlib.import_module('harvest_ai.v2.active_vision_replay')
        with tempfile.TemporaryDirectory(prefix='SYNTHETIC-TRACE-') as temp:
            root=Path(temp);model=root/'SYNTHETIC-model.pt';model.write_bytes(b'SYNTHETIC ONLY')
            with self.assertRaises(ValueError):api.write_trace(Path(str(model)+':SYNTHETIC.json'),'[]')
            self.assertEqual(model.read_bytes(),b'SYNTHETIC ONLY')
            trace=root/'trace.json';api.write_trace(trace,'[]')
            with self.assertRaises(FileExistsError):api.write_trace(trace,'[1]')
            self.assertEqual(trace.read_text(),'[]')
        with self.assertRaises(ValueError):api.write_trace(api.V2/'pilot/real/DO-NOT-CREATE.json','[]')


if __name__=='__main__':unittest.main()
