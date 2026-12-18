"""Associate real detections across short occlusions without inventing boxes.

Call update once per inference. IDs are local to a session, not team numbers.
Only primary tracks supply evidence to the referee. Overflow boxes remain visible.
"""
from __future__ import annotations

import math


RECOVERY_SECONDS = 1.5
PREDICTION_SECONDS = 0.7


def _iou(a, b):
    x1 = max(float(a['x1']), float(b['x1']))
    y1 = max(float(a['y1']), float(b['y1']))
    x2 = min(float(a['x2']), float(b['x2']))
    y2 = min(float(a['y2']), float(b['y2']))
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    aa = max(0, float(a['x2']) - a['x1']) * max(0, float(a['y2']) - a['y1'])
    bb = max(0, float(b['x2']) - b['x1']) * max(0, float(b['y2']) - b['y1'])
    return inter / max(1.0, aa + bb - inter)


def _appearance_distance(track, det):
    a, b = track.get('appearance'), det.get('appearance')
    if a is None or b is None:
        return 0.0
    # Total variation between normalized color histograms.
    return 0.5 * sum(abs(x - y) for x, y in zip(a, b))


class StableRobotTracker:
    def __init__(self, class_limits):
        self.class_limits = dict(class_limits)
        self.reset()

    def reset(self):
        self.tracks = {}
        self.next_id = 0
        self.last_frame = -1
        self.last_time = None

    @staticmethod
    def _prediction(track, now):
        horizon = min(max(0, now - track['time']), PREDICTION_SECONDS)
        return (track['cx'] + track['vx'] * horizon,
                track['cy'] + track['vy'] * horizon)

    @staticmethod
    def _match_cost(track, det, now):
        age = max(0, now - track['time'])
        px, py = StableRobotTracker._prediction(track, now)
        dist = math.hypot(det['cx'] - px, det['cy'] - py)
        scale = max(32, math.hypot(track['w'], track['h']))
        gate = scale * (0.65 + min(2.0, 2.5 * age))
        if dist > gate:
            return None
        dx, dy = px - track['cx'], py - track['cy']
        predicted = {k: track['box'][k] + (dx if k[0] == 'x' else dy)
                     for k in ('x1', 'x2', 'y1', 'y2')}
        area = max(1, (det['x2'] - det['x1']) * (det['y2'] - det['y1']))
        ratio = area / max(1, track['w'] * track['h'])
        if ratio < 0.22 or ratio > 4.5:
            return None
        return (dist / gate + 0.20 * (1 - _iou(predicted, det))
                + 0.12 * abs(math.log(ratio)) + 0.40 * _appearance_distance(track, det)
                + 0.15 * age)

    def _record_observation(self, tid, det, now):
        data = self.tracks[tid]
        elapsed = now - data['time']
        if elapsed > 0:
            # Initialize from the first displacement, then damp noisy boxes.
            alpha = 1.0 if data['hits'] == 1 else 0.55
            for axis in ('x', 'y'):
                velocity = (det['c' + axis] - data['c' + axis]) / elapsed
                v = 'v' + axis
                data[v] = alpha * max(-1000, min(1000, velocity)) + (1 - alpha) * data[v]
        signature = det.get('appearance')
        if signature is not None:
            previous = data.get('appearance')
            data['appearance'] = signature if previous is None else tuple(
                0.8 * a + 0.2 * b for a, b in zip(previous, signature)
            )
        data.update(cx=det['cx'], cy=det['cy'], w=det['x2'] - det['x1'],
                    h=det['y2'] - det['y1'], box=dict(det), time=now,
                    hits=data['hits'] + 1)

    def _create(self, det, now, overflow):
        tid = self.next_id
        self.next_id += 1
        self.tracks[tid] = dict(label=det['label'], time=now, hits=0,
                                vx=0.0, vy=0.0, overflow=overflow)
        self._record_observation(tid, det, now)
        return tid

    def _likely_merge(self, det, tracks, now, fewer_boxes):
        """Don't steer either trajectory toward the center of a combined box."""
        covered = 0
        costs = []
        for _, track in tracks:
            x, y = self._prediction(track, now)
            if not (det['x1'] <= x <= det['x2'] and det['y1'] <= y <= det['y2']):
                continue
            if fewer_boxes and track['hits'] >= 2:
                cost = self._match_cost(track, det, now)
                if cost is not None:
                    costs.append(cost)
            if (det['x2'] - det['x1'] > 1.3 * track['w']
                    or det['y2'] - det['y1'] > 1.3 * track['h']):
                covered += 1
        # Two robots may also line up exactly. Hold both identities when
        # one box is missing and neither trajectory is a clear match.
        costs.sort()
        return covered >= 2 or (len(costs) >= 2 and costs[1] - costs[0] < 0.12)

    def update(self, detections, frame_index, timestamp=None):
        """Assign one ID per box. Legacy callers default to 30 FPS."""
        now = frame_index / 30.0 if timestamp is None else float(timestamp)
        if frame_index <= self.last_frame or (self.last_time is not None and now < self.last_time):
            self.reset()
        self.last_frame = frame_index
        self.last_time = now
        ids = [None] * len(detections)
        for tid, track in list(self.tracks.items()):
            if now - track['time'] > RECOVERY_SECONDS:
                del self.tracks[tid]

        for label, limit in self.class_limits.items():
            all_indices = [i for i, det in enumerate(detections) if det['label'] == label]
            if not all_indices:
                continue
            tracks = [(tid, data) for tid, data in self.tracks.items()
                      if data['label'] == label and not data.get('overflow')]
            # Consider the eight strongest candidates for the three primary
            # identities. All remaining detections still receive an auxiliary ID.
            indices = list(all_indices)
            indices.sort(key=lambda i: -float(detections[i].get('confidence', 0.0)))
            indices = indices[:8]
            filtered = []
            for i in indices:
                if all(_iou(detections[i], detections[j]) < 0.86 for j in filtered):
                    filtered.append(i)
            fewer_boxes = len(filtered) < len(tracks)
            indices = [i for i in filtered
                       if not self._likely_merge(detections[i], tracks, now, fewer_boxes)]

            # Precompute each edge once before considering global assignments.
            costs = {(tid, i): self._match_cost(data, detections[i], now)
                     for tid, data in tracks for i in indices}
            # Brute force the globally best assignment for up to three old tracks.
            # This avoids the greedy swap where the first processed box steals an ID.
            best_score = 0.0
            best_matches = []
            if tracks:
                def search(k, taken, score, matches):
                    nonlocal best_score, best_matches
                    if k >= len(tracks):
                        if score > best_score:
                            best_score, best_matches = score, list(matches)
                        return
                    tid, data = tracks[k]
                    search(k + 1, taken, score, matches)
                    for i in indices:
                        if i in taken:
                            continue
                        cost = costs[tid, i]
                        if cost is None:
                            continue
                        # Favors confident, low-displacement links and recent tracks.
                        utility = 1.55 - cost + 0.1 * detections[i].get('confidence', 0.0)
                        search(k + 1, taken | {i}, score + utility, matches + [(tid, i)])
                search(0, set(), 0.0, [])

            for tid, i in best_matches:
                ids[i] = tid
                self._record_observation(tid, detections[i], now)

            available = limit - len(tracks)
            for i in indices:
                if available and ids[i] is None:
                    ids[i] = self._create(detections[i], now, overflow=False)
                    available -= 1

            # Give duplicates and ambiguous boxes display IDs only.
            extras = [(tid, t) for tid, t in self.tracks.items()
                      if t['label'] == label and t['overflow']]
            remaining = [i for i in all_indices if ids[i] is None]
            edges = []
            for tid, track in extras:
                for i in remaining:
                    cost = self._match_cost(track, detections[i], now)
                    if cost is not None:
                        edges.append((cost, tid, i))
            used = set()
            for _, tid, i in sorted(edges):
                if tid not in used and ids[i] is None:
                    ids[i] = tid
                    used.add(tid)
                    self._record_observation(tid, detections[i], now)
            for i in remaining:
                if ids[i] is None:
                    ids[i] = self._create(detections[i], now, overflow=True)

        if None in ids:
            raise ValueError("Unknown robot label in detections")
        return ids
