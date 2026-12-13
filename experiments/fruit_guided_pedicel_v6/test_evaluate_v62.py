"""Regression checks for paired validation masks and reference handling."""

import numpy as np

from evaluate_v62 import compare_masks, trace_metric, visible_fraction


def mask(points):
    result = np.zeros((24, 24), np.uint8)
    for x, y in points:
        result[y, x] = 1
    return result


def test_pedicel_match_is_one_to_one_and_keeps_missed_masks():
    common = mask([(8, 9), (8, 10), (8, 11)])
    missing = mask([(20, 9), (20, 10), (20, 11)])
    rows, matches = compare_masks({'known': common, 'missed': missing}, {'p1': common, 'p2': common})
    assert len(matches) == 1 and set(matches.values()) == {'known'}
    assert rows['known']['iou'] == rows['known']['dice'] == 1
    assert rows['missed']['iou'] == rows['missed']['centerline_coverage_2px'] == 0


def test_continuity_measures_all_predicted_skeleton_components():
    reference = mask([(8, 9), (8, 10), (8, 11)])
    prediction = reference | mask([(20, 9), (20, 10)])
    rows, _ = compare_masks({'source': reference}, {'predicted': prediction})
    assert rows['source']['centerline_coverage_2px'] == 1
    assert rows['source']['skeleton_continuity'] == .6
    assert visible_fraction(reference, [0, 0, 24, 11]) == 2 / 3


def test_refusal_and_unresolved_reference_are_distinct(monkeypatch):
    monkeypatch.setattr('evaluate_v62.trace_pedicel', lambda *_: dict(status='UNKNOWN', reason_codes=['NO_MASK']))
    assert trace_metric([0, 0, 10, 10], {}, {}, None)['decision'] == 'REFUSED'
    monkeypatch.setattr('evaluate_v62.trace_pedicel',
                        lambda *_: dict(status='TRACED_2D', pedicel_id='prediction', reason_codes=[]))
    assert trace_metric([0, 0, 10, 10], {}, {}, None)['decision'] == 'UNVERIFIED_REFERENCE'
    assert trace_metric([0, 0, 10, 10], {}, {}, 'known')['decision'] == 'UNSUPPORTED_PROPOSAL'
    assert trace_metric([0, 0, 10, 10], {}, {'prediction': 'other'}, 'known')['decision'] == 'DIFFERENT_SOURCE_PEDICEL'
