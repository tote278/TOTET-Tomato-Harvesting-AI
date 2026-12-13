from copy import deepcopy

import cv2
import numpy as np
import pytest

from adaptive_v63 import CropBudget, adaptive_search, area, trace_v63
from fusion_v6 import trace_pedicel


def scene():
    # The cuống is to the right of the locked fruit.
    fruit, calyx, stem = (np.zeros((120, 160), np.uint8) for _ in range(3))
    fruit[46:69, 28:50] = 1
    calyx[54:62, 50:57] = 1
    stem[56:60, 57:102] = 1
    return (28, 46, 50, 69), {'fruit': {'fruit': fruit}, 'calyx': {'calyx': calyx},
                               'pedicel': {'stem': stem}}


def with_window(masks, rect):
    l, t, r, b = rect
    data = {}
    for category, items in masks.items():
        data[category] = {}
        for key, mask in items.items():
            clip = np.zeros_like(mask)
            clip[t:b, l:r] = mask[t:b, l:r]
            if clip.any():
                data[category][key] = clip
    return data


def test_trace_follows_calyx_to_distal_in_source_coordinates():
    box, masks = scene()
    result = trace_v63(box, masks)
    assert result['status'] == 'TRACED_2D'
    assert result['pedicel_id'] == 'stem'
    assert result['attachment_xy'][0] == 57
    assert result['centerline_xy'][0][0] < result['centerline_xy'][-1][0]
    assert result['geodesic_px'] > 30 and len(result['local_width_px']) == len(result['centerline_xy'])
    assert result['PROTOCOL_PENDING'] and not result['execution_authorized'] and not result['READY_FOR_CUT']


def test_calyx_must_bridge_fruit_and_pedicel_in_a_single_component():
    box, masks = scene()
    masks['calyx']['calyx'][72:75, 48:53] = 1
    assert trace_pedicel(box, masks)['reason_codes'] == ['DISCONNECTED_CALYX']
    result = trace_v63(box, masks)
    assert result['status'] == 'TRACED_2D'
    assert result['detached_calyx_parts'] == 1
    masks['calyx']['calyx'][:, 53:55] = 0
    assert trace_v63(box, masks)['reason_codes'] == ['DISCONNECTED_CALYX']


def test_split_pedicel_gap_is_explicit_hypothesis_without_repair():
    box, masks = scene()
    stem = masks['pedicel']['stem']
    stem[:] = 0
    stem[57, 57:78] = stem[57, 79:106] = 1
    before = stem.copy()
    result = trace_v63(box, masks)
    assert result['reason_codes'] == ['DISCONNECTED_PEDICEL']
    assert result['hypothesized_gaps_xy'] == [[[77, 57], [79, 57]]]
    assert not result['centerline_xy'] and not result['pedicel_id']
    assert np.array_equal(stem, before)


def test_competing_branches_crossings_and_shared_fruit_abstain():
    box, masks = scene()
    branching = deepcopy(masks)
    cv2.line(branching['pedicel']['stem'], (80, 57), (98, 23), 1, 3)
    result = trace_v63(box, branching)
    assert result['reason_codes'] == ['COMPETING_GEODESIC_PATHS']
    assert len(result['competing_paths_xy']) == 2
    crossing = deepcopy(masks)
    crossing['pedicel']['other'] = np.zeros_like(masks['pedicel']['stem'])
    crossing['pedicel']['other'][30:78, 87:90] = 1
    assert trace_v63(box, crossing)['reason_codes'] == ['CROSSING_PEDICEL_INSTANCES']
    shared = deepcopy(masks)
    shared['fruit']['other'] = np.zeros_like(masks['fruit']['fruit'])
    shared['fruit']['other'][59:80, 80:106] = 1
    assert trace_v63(box, shared)['reason_codes'] == ['PEDICEL_CLAIMED_BY_MULTIPLE_FRUITS']


def test_calyx_lobe_ambiguous_when_most_of_the_route_remains_inside_calyx():
    box, masks = scene()
    masks['calyx']['calyx'][55:62, 56:104] = 1
    outcome = trace_v63(box, masks)
    assert outcome['reason_codes'] == ['STEM_CALYX_LOBE_AMBIGUOUS']
    assert not outcome['centerline_xy'] and not outcome['pedicel_id']


def test_directional_roi_expands_only_toward_related_edge_without_full_when_resolved():
    box, masks = scene()
    rgb = np.zeros((120, 160, 3), np.uint8)
    calls = []

    def predict(model, frame, rect):
        assert frame is rgb
        calls.append((model, rect))
        return with_window(masks, rect), {}

    report, _ = adaptive_search(box, rgb, predict, fallback=True)
    first, *rest = report['history']
    assert first['edge_sides'] == ['right']
    assert rest and all(row['window'][:2] == first['window'][:2] for row in rest)
    assert report['expansions'] <= 2
    assert report['final_roi'][2] >= 102
    assert report['outcome']['status'] == 'TRACED_2D'
    assert not report['fallback_used'] and all(key == 'a_roi' for key, _ in calls)


def test_single_full_fallback_after_roi_has_no_evidence():
    box, masks = scene()
    rgb = np.zeros((120, 160, 3), np.uint8)
    calls = []

    def predict(model, _, rect):
        calls.append(model)
        return (with_window(masks, rect) if model == 'a_full' else {}), {}

    report, outputs = adaptive_search(box, rgb, predict, fallback=True)
    assert calls == ['a_roi', 'a_roi', 'a_full']
    assert report['selected_model'] == 'a_full'
    assert report['fallback_used'] and report['outcome']['status'] == 'TRACED_2D'
    assert set(outputs) == {'a_roi', 'a_full'}


def test_full_and_roi_incompatible_routes_keep_reobservation():
    box, masks = scene()
    masks['calyx']['calyx'][:, 55:] = 0
    masks['pedicel']['stem'][:] = 0
    masks['pedicel']['stem'][57, 55:102] = 1
    full = deepcopy(masks)
    full['pedicel']['stem'][:] = 0
    full['pedicel']['stem'][62:105, 52] = 1
    rgb = np.zeros((120, 160, 3), np.uint8)

    def predict(model, _, rect):
        return with_window(full if model == 'a_full' else masks, rect), {}

    report, _ = adaptive_search(box, rgb, predict, fallback=True, budget=CropBudget(expansions=0))
    assert report['fallback_used'] and report['outcome']['status'] == 'NEEDS_REOBSERVATION'
    assert all(row['trace']['status'] == 'TRACED_2D' for row in report['history'])
    assert report['outcome']['reason_codes'] == ['MODEL_CONTEXT_CONFLICT']


def test_budgets_protect_crop_area_call_count_and_late_relaunch():
    box, masks = scene()
    rgb = np.zeros((120, 160, 3), np.uint8)
    calls = []
    tick = 0.

    def predict(model, _, rect):
        nonlocal tick
        calls.append((model, rect))
        tick += .2
        return with_window(masks, rect), {}

    budget = CropBudget(expansions=2, max_area_fraction=.15, launch_deadline_ms=100)
    report, _ = adaptive_search(box, rgb, predict, fallback=True, budget=budget, clock=lambda: tick)
    assert len(calls) == 1 and area(calls[0][1]) <= .15*120*160
    assert report['deadline_exceeded'] and not report['fallback_used']
    assert report['outcome']['status'] == 'NEEDS_REOBSERVATION'
    assert 'ROI_CONTEXT_INCOMPLETE' in report['outcome']['reason_codes']
    with pytest.raises(ValueError):
        adaptive_search((-1, 0, 2, 5), rgb, predict)
