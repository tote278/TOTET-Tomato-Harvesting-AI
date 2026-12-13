"""Source-pixel research tracing and bounded crop search for one fruit."""

from dataclasses import dataclass
from heapq import heappop, heappush
from math import ceil, hypot
from time import perf_counter

import cv2
import numpy as np

from fusion_v6 import FLAGS, neighbors, touches, trace_pedicel
from harvest_ai.v5_rgbd.harvest import research_roi, thin
from harvest_ai.v5_rgbd.measurement import iou


@dataclass(frozen=True)
class CropBudget:
    expansions: int = 2
    max_area_fraction: float = .90
    launch_deadline_ms: float = 300.

    def __post_init__(self):
        if not (type(self.expansions) is int and 0 <= self.expansions <= 4
                and 0 < self.max_area_fraction < 1 and np.isfinite(self.launch_deadline_ms)
                and self.launch_deadline_ms > 0):
            raise ValueError("Invalid adaptive crop budget")


AMBIGUOUS = {
    'FRUIT_MASK_MATCH_AMBIGUOUS', 'COMPETING_ATTACHMENT_PATHS', 'PEDICEL_CLAIMED_BY_MULTIPLE_FRUITS',
    'CROSSING_PEDICEL_INSTANCES', 'SUPPORTING_BRANCH_OVERLAP', 'COMPETING_GEODESIC_PATHS',
    'STEM_CALYX_LOBE_AMBIGUOUS', 'CALYX_COMPONENTS_COMPETE', 'PEDICEL_ENDPOINT_CONTACT_UNRESOLVED',
    'BRANCHED_OR_CYCLIC_SKELETON',
}
SIDES = ('left', 'top', 'right', 'bottom')


def bounds(mask):
    x, y, w, h = cv2.boundingRect(mask.view('uint8'))
    return (x, y, x+w, y+h)


def local(mask, rect):
    l, t, r, b = rect
    return mask[t:b, l:r]


def partition(mask):
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return [labels == label for label in range(1, count)]


def graph_for(mask):
    skeleton = thin(mask)
    if skeleton is None:
        return {}
    points = set(map(tuple, np.argwhere(skeleton)[:, ::-1].tolist()))
    return {p: {q: hypot(u, v) for u in (-1, 0, 1) for v in (-1, 0, 1)
                if (u or v) and (q := (p[0]+u, p[1]+v)) in points
                and (not u or not v or ((p[0]+u, p[1]) not in points and (p[0], p[1]+v) not in points))}
            for p in sorted(points)}


def distances(graph, root):
    distance, parent = {root: 0.}, {}
    queue = [(0., root)]
    while queue:
        current, node = heappop(queue)
        if current != distance[node]:
            continue
        for next_node, cost in graph[node].items():
            move = current + cost
            if move < distance.get(next_node, float('inf')):
                distance[next_node], parent[next_node] = move, node
                heappush(queue, (move, next_node))
    return distance, parent


def route_to(parent, root, end):
    route = [end]
    while route[-1] != root:
        route.append(parent[route[-1]])
    return route[::-1]


def offset_path(path, shift):
    return [[x+shift[0], y+shift[1]] for x, y in path]


def shortest_contact(points, contact):
    order = np.asarray(sorted(points))
    close = np.asarray(contact)
    squared = np.square(order[:, None, :] - close[None, :, :]).sum(axis=-1)
    p, q = np.unravel_index(np.argmin(squared), squared.shape)
    return tuple(order[p].tolist()), tuple(close[q].tolist()), float(np.sqrt(squared[p, q]))


def gap_proposal(parts, contact, shift):
    """A single small collinear gap can be shown for review, without a filled mask."""
    if len(parts) != 2:
        return []
    graphs = [graph_for(part) for part in parts]
    ends = [[node for node, edges in graph.items() if len(edges) == 1] for graph in graphs]
    if any(len(pair) != 2 for pair in ends) or any(len(edges) > 2 for graph in graphs for edges in graph.values()):
        return []
    if sum(bool((part & contact).any()) for part in parts) != 1:
        return []
    widths = [part.sum()/len(graph) for part, graph in zip(parts, graphs)]
    limit = min(6., max(2., min(widths)))
    matches = []
    for a in ends[0]:
        for b in ends[1]:
            delta = np.asarray(b) - a
            gap = float(np.linalg.norm(delta))
            if not 1 < gap <= limit:
                continue
            outward = [np.asarray(p)-next(iter(g[p])) for p, g in zip((a, b), graphs)]
            if all(float(np.dot(v, d)/(np.linalg.norm(v)*gap)) >= .7
                   for v, d in zip(outward, (delta, -delta))):
                matches.append([a, b])
    return [offset_path(matches[0], shift)] if len(matches) == 1 else []


def trace_v63(bbox, masks):
    """Trace the unique route attached to the requested fruit in source coordinates."""
    fruits, calyces, stems = (masks.get(kind, {}) for kind in ('fruit', 'calyx', 'pedicel'))
    trace = dict(status='NEEDS_REOBSERVATION', reason_codes=[], attachment_xy=None, centerline_xy=[],
                 competing_paths_xy=[], hypothesized_gaps_xy=[], related_ids=[], contacts=[],
                 observed_width_px=None, geodesic_px=None, pedicel_id=None, fruit_id=None, calyx_id=None,
                 ignored_spurs_xy=[], detached_calyx_parts=0, **FLAGS)

    def refuse(code):
        trace['reason_codes'] = [code]
        return trace

    matched = [key for key, mask in fruits.items() if iou(bbox, bounds(mask)) >= .5]
    if len(matched) != 1:
        return refuse('FRUIT_MASK_MATCH_AMBIGUOUS' if matched else 'TARGET_FRUIT_MASK_MISSING')
    fid, = matched
    fruit = fruits[fid].astype(bool, copy=False)
    calyx_ids = [key for key, mask in calyces.items() if touches(fruit, mask)]
    contact_pairs = [(cid, pid) for cid in calyx_ids for pid, mask in stems.items()
                     if touches(calyces[cid], mask)]
    trace.update(fruit_id=fid, related_ids=[fid, *calyx_ids, *(pid for _, pid in contact_pairs)],
                 contacts=[list(pair) for pair in contact_pairs])
    if len(contact_pairs) != 1:
        for _, pid in contact_pairs[:4]:
            rect = bounds(stems[pid])
            graph = graph_for(local(stems[pid], rect))
            # Mark measured pixels of competing instances even if a complete route is unavailable.
            trace['competing_paths_xy'].append(offset_path(graph, rect[:2]))
        return refuse('COMPETING_ATTACHMENT_PATHS' if contact_pairs else 'ATTACHMENT_NOT_VISIBLE')
    cid, pid = contact_pairs[0]
    stem = stems[pid].astype(bool, copy=False)
    calyx = calyces[cid].astype(bool, copy=False)
    for key, other in fruits.items():
        if key != fid and (touches(stem, other) or any(touches(other, mask) and touches(mask, stem)
                                                     for mask in calyces.values())):
            return refuse('PEDICEL_CLAIMED_BY_MULTIPLE_FRUITS')
    if any(key != pid and touches(stem, other) for key, other in stems.items()):
        return refuse('CROSSING_PEDICEL_INSTANCES')
    if any((stem & branch).any() for branch in masks.get('supporting_branch', {}).values()):
        return refuse('SUPPORTING_BRANCH_OVERLAP')

    x, y, r, b = bounds(calyx | stem)
    rect = (x, y, r, b)
    calyx_tile, stem_tile = local(calyx, rect), local(stem, rect)
    fruit_border = local(neighbors(fruit), rect)
    stem_border = neighbors(stem_tile)
    calyx_parts = partition(calyx_tile)
    attached = [part for part in calyx_parts if (part & fruit_border).any() and (part & stem_border).any()]
    if len(attached) != 1:
        return refuse('CALYX_COMPONENTS_COMPETE' if attached else 'DISCONNECTED_CALYX')
    bridge, = attached
    if any((part & stem_border).any() for part in calyx_parts if part is not bridge):
        return refuse('CALYX_COMPONENTS_COMPETE')
    trace.update(calyx_id=cid, detached_calyx_parts=len(calyx_parts)-1)
    contact = neighbors(bridge) & stem_tile
    parts = partition(stem_tile)
    if len(parts) != 1:
        trace['hypothesized_gaps_xy'] = gap_proposal(parts, contact, (x, y))
        return refuse('DISCONNECTED_PEDICEL')

    graph = graph_for(stem_tile)
    if not graph:
        return refuse('THINNING_INCONCLUSIVE')
    ends = [node for node, edges in graph.items() if len(edges) == 1]
    if len(ends) < 2:
        return refuse('BRANCHED_OR_CYCLIC_SKELETON')
    contact_points = np.argwhere(contact)[:, ::-1]
    radii = cv2.distanceTransform(np.pad(stem_tile.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    typical_width = float(stem_tile.sum()/len(graph))
    root, anchor, anchor_gap = shortest_contact(ends, contact_points)
    contact_width = max(1., typical_width, 2*float(radii[root[1], root[0]])-1)
    if anchor_gap > contact_width:
        return refuse('PEDICEL_ENDPOINT_CONTACT_UNRESOLVED')
    walk, parent = distances(graph, root)
    if len(walk) != len(graph):
        return refuse('DISCONNECTED_SKELETON')
    if sum(map(len, graph.values())) != 2*(len(graph)-1):
        return refuse('BRANCHED_OR_CYCLIC_SKELETON')

    distal = [node for node in ends if node != root]
    routes = [route_to(parent, root, node) for node in distal]
    farthest = max(walk[node] for node in distal)
    ignored, viable = [], []
    for node, route in zip(distal, routes):
        junctions = [point for point in route[:-1] if len(graph[point]) > 2]
        if junctions:
            jx, jy = junction = junctions[-1]
            cap = min(10., .12*farthest, max(2., 2*float(radii[jy, jx])))
            if walk[node]-walk[junction] <= cap:
                ignored.append(offset_path(route[route.index(junction):], (x, y)))
                continue
        viable.append(route)
    trace['ignored_spurs_xy'] = ignored
    if len(viable) != 1:
        trace['competing_paths_xy'] = [offset_path(p, (x, y)) for p in viable[:4]]
        return refuse('COMPETING_GEODESIC_PATHS')
    route, = viable
    endpoint = route[-1]
    distal_run = route[len(route)//2:]
    if (stem_tile & calyx_tile).sum() > .6*stem_tile.sum() and sum(calyx_tile[v, u] for u, v in distal_run) >= .8*len(distal_run):
        return refuse('STEM_CALYX_LOBE_AMBIGUOUS')
    if shortest_contact([endpoint], contact_points)[2] <= contact_width:
        trace['competing_paths_xy'] = [offset_path(route, (x, y))]
        return refuse('PEDICEL_ENDPOINT_CONTACT_UNRESOLVED')
    trace.update(status='TRACED_2D', pedicel_id=pid, attachment_xy=offset_path([anchor], (x, y))[0],
                 centerline_xy=offset_path(route, (x, y)), geodesic_px=walk[endpoint],
                 observed_width_px=typical_width,
                 local_width_px=[round(2*float(radii[v, u])-1, 2) for u, v in route])
    return trace


def area(rect):
    l, t, r, b = rect
    return (r-l)*(b-t)


def capped_roi(box, preferred, cap):
    if area(preferred) <= cap:
        return preferred
    if area(box) > cap:
        return None
    low, high, result = 0., 1., box
    for _ in range(16):
        weight = (low+high)/2
        proposal = tuple(round(inner+(outer-inner)*weight) for inner, outer in zip(box, preferred))
        if area(proposal) <= cap:
            low, result = weight, proposal
        else:
            high = weight
    return result


def context_edges(trace, masks, roi, shape):
    l, t, r, b = roi
    h, w = shape
    related = set(trace['related_ids']) - {trace['fruit_id']}
    signals = set()
    for kind in ('calyx', 'pedicel'):
        for key, mask in masks.get(kind, {}).items():
            if key not in related:
                continue
            x, y, right, bottom = bounds(mask)
            if l > 0 and x <= l+1:
                signals.add('left')
            if t > 0 and y <= t+1:
                signals.add('top')
            if r < w and right >= r-1:
                signals.add('right')
            if b < h and bottom >= b-1:
                signals.add('bottom')
    return [side for side in SIDES if side in signals]


def expand(roi, signals, bbox, shape, cap):
    h, w = shape
    dx, dy = (max(8, ceil(.35*max(b-a, d-c))) for a, b, c, d in
              ((bbox[0], bbox[2], roi[0], roi[2]), (bbox[1], bbox[3], roi[1], roi[3])))
    l, t, r, b = roi
    proposed = (max(0, l-dx) if 'left' in signals else l, max(0, t-dy) if 'top' in signals else t,
                min(w, r+dx) if 'right' in signals else r, min(h, b+dy) if 'bottom' in signals else b)
    return capped_roi(roi, proposed, cap)


def conflicts(roi_trace, roi_masks, full_trace, full_masks, window):
    if set(roi_trace['reason_codes']) & AMBIGUOUS or set(full_trace['reason_codes']) & AMBIGUOUS:
        return True
    if roi_trace['status'] != 'TRACED_2D' or full_trace['status'] != 'TRACED_2D':
        return False
    a = local(roi_masks['pedicel'][roi_trace['pedicel_id']], window).astype(bool, copy=False)
    b = local(full_masks['pedicel'][full_trace['pedicel_id']], window).astype(bool, copy=False)
    return int((a & b).sum()) < .35*int((a | b).sum())


def adaptive_search(bbox, rgb, predict, *, fallback=False, budget=CropBudget(), clock=perf_counter):
    """Return a JSON report plus native-resolution masks for the final invocation of each model."""
    h, w = rgb.shape[:2]
    x, y, r, b = bbox
    if not 0 <= x < r <= w or not 0 <= y < b <= h:
        raise ValueError('Expected a source-bound target box')
    full = (0, 0, w, h)
    target = (int(x), int(y), ceil(r), ceil(b))
    cap = int(w*h*budget.max_area_fraction)
    initial = tuple(research_roi(bbox, w, h))
    roi = capped_roi(target, initial, cap)
    first_roi = roi
    started = clock()
    history, outputs = [], {}

    def elapsed():
        return (clock()-started)*1000

    def run(key, window, trigger):
        start = elapsed()
        masks, scores = predict(key, rgb, window)
        legacy = trace_pedicel(bbox, masks)
        trace = trace_v63(bbox, masks)
        signals = context_edges(trace, masks, window, (h, w)) if key == 'a_roi' else []
        row = dict(model=key, window=window, trigger=trigger, edge_sides=signals, trace=trace,
                   legacy=legacy, elapsed_ms=elapsed()-start)
        outputs[key] = (masks, scores)
        history.append(row)
        return row

    roi_result = None
    trigger = 'INITIAL_FRUIT_CONTEXT'
    stop_reason = 'ROI_AREA_BUDGET' if roi is None else None
    for step in range(budget.expansions+1):
        if roi is None or elapsed() >= budget.launch_deadline_ms:
            stop_reason = stop_reason or 'LATENCY_BUDGET'
            break
        roi_result = run('a_roi', roi, trigger)
        signals = roi_result['edge_sides']
        reasons = roi_result['trace']['reason_codes']
        if not signals and step == 0 and reasons in (['TARGET_FRUIT_MASK_MISSING'], ['ATTACHMENT_NOT_VISIBLE']):
            signals = SIDES
            trigger = 'TARGET_CHAIN_MISSING_ADD_CONTEXT'
        else:
            trigger = 'MASK_NEAR_CROP_EDGE'
        if not signals:
            break
        if step == budget.expansions:
            stop_reason = 'EXPANSION_LIMIT'
            break
        larger = expand(roi, signals, bbox, (h, w), cap)
        if larger == roi:
            stop_reason = 'ROI_AREA_OR_IMAGE_LIMIT'
            break
        roi = larger
    final_roi = roi_result['window'] if roi_result else None
    needs_full = (roi_result is None or roi_result['trace']['status'] != 'TRACED_2D'
                  or bool(roi_result['edge_sides']) or stop_reason is not None)
    selected = roi_result
    block = 'ROI_CONTEXT_INCOMPLETE' if roi_result and roi_result['edge_sides'] else stop_reason
    fallback_disposition = 'DISABLED'
    ambiguous = bool(roi_result and set(roi_result['trace']['reason_codes']) & AMBIGUOUS
                     and not roi_result['edge_sides'])
    if fallback:
        fallback_disposition = ('ROI_ALREADY_RESOLVED' if not needs_full else
                                'AMBIGUITY_REQUIRES_REOBSERVATION' if ambiguous else 'LATENCY_BUDGET')
    if fallback and needs_full and not ambiguous and elapsed() < budget.launch_deadline_ms:
        context = run('a_full', full, 'ROI_CONTEXT_OR_TRACE_UNRESOLVED')
        fallback_disposition = 'RAN_FULL_FRAME'
        if roi_result and conflicts(roi_result['trace'], outputs['a_roi'][0], context['trace'], outputs['a_full'][0], final_roi):
            block = 'MODEL_CONTEXT_CONFLICT'
        elif context['trace']['status'] == 'TRACED_2D':
            selected, block = context, None
        elif selected is None:
            selected = context
    total_ms = elapsed()
    outcome = selected['trace'] if selected else dict(status='NEEDS_REOBSERVATION', reason_codes=[])
    if total_ms >= budget.launch_deadline_ms and outcome['status'] == 'TRACED_2D':
        block = 'LATENCY_BUDGET_OVERRUN'
    if block:
        outcome = dict(outcome, status='NEEDS_REOBSERVATION',
                       reason_codes=list(dict.fromkeys([block, *outcome['reason_codes']])))
    return dict(input_kind='DIGITAL_CROP_SOURCE_PIXELS', initial_roi=first_roi, final_roi=final_roi,
                requested_initial_roi=initial, history=history, outcome=outcome,
                selected_model=selected['model'] if selected else None,
                expansions=max(0, len([row for row in history if row['model']=='a_roi'])-1),
                fallback_used='a_full' in outputs, elapsed_ms=total_ms,
                fallback_disposition=fallback_disposition,
                launch_deadline_ms=budget.launch_deadline_ms, max_area_fraction=budget.max_area_fraction,
                deadline_exceeded=total_ms >= budget.launch_deadline_ms, **FLAGS), outputs
