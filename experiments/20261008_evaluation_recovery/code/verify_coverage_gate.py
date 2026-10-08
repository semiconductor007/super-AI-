"""Regression tests for the missing-negative-label evaluation failure."""
import argparse
import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import coverage_gate as gate


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        (self.root/'manifest.json').write_text(json.dumps(dict(videos=[dict(video_id='video',n_frames=100)])))
        (self.root/'gt.jsonl').write_text('[]')
        (self.root/'review1.txt').write_text('Continuous complete interval, predictions hidden, first pass')
        (self.root/'review2.txt').write_text('Second complete pass, predictions hidden, exact events reconciled')
        self.contract=dict(schema_version=1,
            manifest=dict(path='manifest.json',sha256=gate.sha(self.root/'manifest.json')),
            ground_truth=dict(path='gt.jsonl',sha256=gate.sha(self.root/'gt.jsonl')),
            videos=[dict(video_id='video',frame_range=[0,100],annotation_completeness='incomplete',reviews=[])])
        self.pred=[dict(frame_id=10,x=100.,y=100.,_line=1),dict(frame_id=70,x=300.,y=300.,_line=2)]
        self.gt=[dict(frame_id=10,x=100.,y=100.,valid=True,_line=1),dict(frame_id=20,x=200.,y=200.,valid=True,_line=2)]

    def tearDown(self):self.temp.cleanup()

    def test_sparse_labels_refuse_f1_before_using_predictions(self):
        with self.assertRaises(gate.IncompleteCoverage):gate.score(self.pred,self.gt,SCORER,'event_f1',self.contract,self.root)

    def test_unknown_prediction_not_reported_as_false_positive(self):
        row=gate.score(self.pred,self.gt,SCORER,'known_label_recall',self.contract,self.root)
        self.assertEqual((row['matched_known_events'],row['unmatched_known_events'],row['recall']),(1,1,.5))
        self.assertEqual(row['predictions_not_certified_as_false_positives'],1)
        self.assertIsNone(row['whole_video_f1']);self.assertNotIn('fp',row);self.assertNotIn('precision',row)

    def test_declaring_complete_without_review_evidence_refused(self):
        self.contract['videos'][0]['annotation_completeness']='complete'
        with self.assertRaises(gate.IncompleteCoverage):gate.require_complete(self.contract,self.root)

    def test_changed_ground_truth_fails_identity_check(self):
        gate.verify_contract(self.contract,self.root)
        (self.root/'gt.jsonl').write_text('changed')
        with self.assertRaises(ValueError):gate.verify_contract(self.contract,self.root)

    def test_complete_evidenced_fixture_uses_one_to_one_matching(self):
        row=self.contract['videos'][0];row.update(annotation_completeness='complete',unresolved_events=0,target_definition='All table contacts in the complete interval')
        row['reviews']=[dict(status='completed',model_outputs_hidden=True,reviewer='fixture-reviewer',method='continuous pass'+str(i),
            evidence=dict(path=f'review{i}.txt',sha256=gate.sha(self.root/f'review{i}.txt'))) for i in (1,2)]
        result=gate.score(self.pred,self.gt,SCORER,'event_f1',self.contract,self.root)
        self.assertEqual((result['tp'],result['fp'],result['fn'],result['f1']),(1,1,1,.5))
        (self.root/'review2.txt').write_text('changed evidence')
        with self.assertRaises(gate.IncompleteCoverage):gate.require_complete(self.contract,self.root)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mirror',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();path=a.mirror/gate.SCORER
    assert gate.sha(path)==gate.SCORER_SHA
    spec=importlib.util.spec_from_file_location('frozen_scorer',path);SCORER=importlib.util.module_from_spec(spec);spec.loader.exec_module(SCORER)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CoverageTests))
    doc=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        scope='Evaluation coverage safety, not proof real GT complete or hidden-score parity',
        scorer_sha256=gate.SCORER_SHA,gate_sha256=gate.sha(Path(gate.__file__)),test_source_sha256=gate.sha(Path(__file__)))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as stream:stream.write((json.dumps(doc,indent=2)+'\n').encode('utf-8'))
    if not result.wasSuccessful():raise SystemExit(1)
