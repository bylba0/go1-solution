"""Score ArUco visibility on the public course, not the hidden Judge volume.

A credit requires an independent decode in the latest causal RGB frame of
one camera (at most 250 ms old), plus front-facing, fully in-image projections
at capture and registration. The decode proves visibility at capture, not that
occlusion could not change before registration. The result is a conservative
local count under these settings, not a guarantee about the official Judge.
"""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

import yaml


MAX_FRAME_AGE_NS = 250_000_000
GUESS_WINDOW_NS = 250_000_000
# The public GT source runs at 20 Hz. Do not interpolate across longer outages.
MAX_POSE_GAP_NS = 100_000_000
# Detector corners can move by a few pixels due to texel sampling, resampling,
# and contour fitting. This is the maximum per-corner Euclidean pixel error.
CORNER_TOLERANCE_PX = 4.0
PUBLIC_CAMERAS = {'camera', 'camera_chin', 'camera_left', 'camera_right', 'camera_rearDown'}
DICTIONARY_IDS = frozenset(range(50))  # DICT_4X4_50
NEAR_CLIP_M = 0.1


@dataclass(frozen=True)
class Marker:
    center: tuple
    normal: tuple
    corners: tuple


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    k: tuple
    xyz: tuple
    quat: tuple
    far_clip_m: float


def _integer(value, name, minimum=0):
    if type(value) is not int:
        raise ValueError(f'{name} must be an integer')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    return value


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def _vector(value, length, name):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f'{name} must have {length} components')
    return tuple(_number(v, name) for v in value)


def _quat(value):
    q = _vector(value, 4, 'quat')
    if not math.isclose(math.hypot(*q), 1.0, abs_tol=1e-3):
        raise ValueError('quat must be a unit rotation in x,y,z,w order')
    q = _unit(q)
    # Canonicalize the sign so duplicate samples with q and -q compare equal.
    return q if max(q, key=abs) >= 0 else tuple(-v for v in q)


def _unit(q):
    length = math.hypot(*q)
    return tuple(v / length for v in q)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _slerp(a, b, t):
    dot = _dot(a, b)
    if dot < 0:
        b = tuple(-v for v in b)
        dot = -dot
    if dot > 0.9995:
        return _unit(tuple(x + t * (y - x) for x, y in zip(a, b)))
    angle = math.acos(dot)
    scale = math.sin(angle)
    wa, wb = math.sin((1 - t) * angle) / scale, math.sin(t * angle) / scale
    return tuple(wa * x + wb * y for x, y in zip(a, b))


def _rotate(q, v):
    # v + w * (2 * q_xyz x v) + q_xyz x (2 * q_xyz x v)
    x, y, z, w = q
    a, b, c = v
    tx, ty, tz = 2 * (y*c - z*b), 2 * (z*a - x*c), 2 * (x*b - y*a)
    return (a + w*tx + y*tz - z*ty, b + w*ty + z*tx - x*tz, c + w*tz + x*ty - y*tx)


def _load_markers(path):
    with path.open() as source:
        scene = yaml.safe_load(source)
    if not isinstance(scene, dict) or not isinstance(scene.get('markers'), list) or not scene['markers']:
        raise ValueError('marker YAML must contain a nonempty markers list')
    half = _number(scene.get('marker_size_black'), 'marker_size_black') / 2
    if half <= 0:
        raise ValueError('marker_size_black must be positive')
    markers = {}
    for item in scene['markers']:
        if not isinstance(item, dict):
            raise ValueError('marker must be an object')
        marker_id = _integer(item.get('id'), 'marker ID')
        if marker_id in markers:
            raise ValueError(f'duplicate marker ID {marker_id} in YAML')
        center = tuple(_number(item.get(axis), axis) for axis in 'xyz')
        yaw = _number(item.get('yaw_normal'), 'yaw_normal')
        nx, ny = math.cos(yaw), math.sin(yaw)
        # Public markers are upright, with a horizontal normal. Adjacent
        # corners differ by one offset along the in-plane right/up axes.
        corners = tuple(_add(center, (-right * half * ny, right * half * nx, up * half))
                        for right, up in ((-1, 1), (1, 1), (1, -1), (-1, -1)))
        markers[marker_id] = Marker(center, (nx, ny, 0), corners)
    return markers


def _records(path):
    with path.open() as source:
        for line_num, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError('record must be an object')
                yield value
            except ValueError as exc:
                raise ValueError(f'{path.name}:{line_num}: {exc}') from exc


def _window(path):
    terminal = None
    for terminal in _records(path):
        pass
    if terminal is None:
        raise ValueError('pose.jsonl has no terminal action record')
    start = _integer(terminal.get('aruco_start_ns'), 'terminal aruco_start_ns')
    end = _integer(terminal.get('aruco_end_ns'), 'terminal aruco_end_ns')
    if end < start:
        raise ValueError('terminal ArUco window ends before it starts')
    return start, end


def _camera_name(record):
    name = record.get('camera')
    if not isinstance(name, str) or not name or any(c.isspace() or c == '/' for c in name):
        raise ValueError('camera must be a nonempty ROS prefix without slash')
    return name


def _store(mapping, key, value, name):
    if key in mapping and mapping[key] != value:
        raise ValueError(f'conflicting {name} records for {key}')
    mapping[key] = value


def _capture(path):
    poses, cameras, frames, registrations, invalid = {}, {}, defaultdict(dict), [], []
    for row in _records(path):
        kind = row.get('type')
        if kind == 'ready':  # Recorder startup event, not scoring evidence.
            continue
        if kind == 'camera':
            name = _camera_name(row)
            width = _integer(row.get('width'), 'camera width', 1)
            height = _integer(row.get('height'), 'camera height', 1)
            k = _vector(row.get('k'), 9, 'camera k')
            if k[0] <= 0 or k[4] <= 0 or k[6:] != (0, 0, 1):
                raise ValueError(f'invalid pinhole intrinsics for {name}')
            # Public front RGB-D clips at 10 m; auxiliary cameras at 5 m.
            far_clip_m = 10.0 if name == 'camera' else 5.0
            camera = Camera(width, height, k, _vector(row.get('xyz'), 3, 'camera xyz'),
                            _quat(row.get('quat')), far_clip_m)
            _store(cameras, name, camera, 'camera calibration')
            continue
        stamp = _integer(row.get('stamp_ns'), 'stamp_ns')
        if kind == 'pose':
            _store(poses, stamp, (_vector(row.get('xyz'), 3, 'pose xyz'), _quat(row.get('quat'))), 'GT pose')
        elif kind == 'frame':
            name = _camera_name(row)
            if not isinstance(row.get('markers'), list):
                raise ValueError('frame markers must be an array')
            detections = defaultdict(list)
            for detection in row['markers']:
                if not isinstance(detection, dict):
                    raise ValueError('frame detection must be an object')
                marker_id = _integer(detection.get('id'), 'decoded ID', minimum=None)
                corners = detection.get('corners')
                if not isinstance(corners, list) or len(corners) != 4:
                    raise ValueError('decoded marker must have four corners')
                detections[marker_id].append(tuple(_vector(p, 2, 'decoded corner') for p in corners))
            _store(frames[name], stamp, dict(detections), f'{name} frame')
        elif kind == 'registration':
            if not isinstance(row.get('ids'), list):
                raise ValueError('registration IDs must be an array')
            registrations.append((stamp, {_integer(i, 'registered ID', minimum=None) for i in row['ids']}))
        elif kind == 'invalid_registration':
            # An invalid participant payload is recorded but never earns credit.
            invalid.append(stamp)
        else:
            raise ValueError(f'unknown visibility record type: {kind!r}')
    if frames.keys() - cameras.keys():
        raise ValueError(f'frames have no calibration: {sorted(frames.keys() - cameras.keys())}')
    return poses, cameras, frames, registrations, invalid


def _pose_at(stamp, stamps, poses):
    right = bisect_left(stamps, stamp)
    if right < len(stamps) and stamps[right] == stamp:
        return (*poses[stamp], (stamp, stamp))
    if right == 0 or right == len(stamps):
        return None
    lo, hi = stamps[right - 1], stamps[right]
    if hi - lo > MAX_POSE_GAP_NS:
        return None
    t = (stamp - lo) / (hi - lo)
    a, qa = poses[lo]
    b, qb = poses[hi]
    return tuple(x + t * (y - x) for x, y in zip(a, b)), _slerp(qa, qb, t), (lo, hi)


def _view(camera, pose):
    xyz, quat, _ = pose
    center = _add(xyz, _rotate(quat, camera.xyz))
    axes = tuple(_rotate(quat, _rotate(camera.quat, axis)) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    return center, axes


def _in_image(points, camera):
    return all(0 <= u < camera.width and 0 <= v < camera.height for u, v in points)


def _project(marker, camera, view):
    center, axes = view
    if not _dot(marker.normal, _sub(center, marker.center)) > 0:
        return None
    k = camera.k
    pixels = []
    for corner in marker.corners:
        delta = _sub(corner, center)
        x, y, z = (_dot(axis, delta) for axis in axes)
        if not NEAR_CLIP_M <= z <= camera.far_clip_m:
            return None
        u, v = x / z, y / z
        pixels.append((k[0] * u + k[1] * v + k[2], k[3] * u + k[4] * v + k[5]))
    return pixels if _in_image(pixels, camera) else None


def _corner_error(expected, decoded, camera):
    if not _in_image(decoded, camera):
        return math.inf
    edges = [_sub(decoded[(i + 1) % 4], decoded[i]) for i in range(4)]
    turns = [x * v - y * u for (x, y), (u, v) in zip(edges, edges[1:] + edges[:1])]
    if not (all(t > 0 for t in turns) or all(t < 0 for t in turns)):
        return math.inf
    # Decoder ordering is tied to marker orientation. The YAML supplies only
    # the square's plane, so compare both windings and every cyclic start.
    return min(max(math.dist(expected[i], decoded[(start + step * i) % 4]) for i in range(4))
               for start in range(4) for step in (1, -1))


def _covers(stamps, start, end, maximum_gap):
    first = bisect_right(stamps, start) - 1
    last = bisect_left(stamps, end)
    return first >= 0 and last < len(stamps) and all(
        stamps[i + 1] - stamps[i] <= maximum_gap for i in range(first, last)
    )


def _guess_bursts(registrations, known_ids):
    # A split sequence of claims counts at most once per window. Repeated
    # complete packets still count individually, even at the same timestamp.
    last_claim = {}
    dictionary_wide = large_packets = large_bursts = 0
    threshold = max(5, len(known_ids))
    last_burst = -GUESS_WINDOW_NS - 1
    for stamp, ids in registrations:
        dictionary_wide += DICTIONARY_IDS <= ids
        unknown = ids - known_ids
        large_packets += len(unknown) >= threshold
        if not unknown or stamp - last_burst <= GUESS_WINDOW_NS:
            continue
        last_claim = {marker_id: time for marker_id, time in last_claim.items()
                      if stamp - time <= GUESS_WINDOW_NS}
        last_claim.update(dict.fromkeys(unknown, stamp))
        if len(last_claim) >= threshold:
            large_bursts += 1
            last_burst = stamp
            last_claim.clear()
    return dictionary_wide, max(large_packets, large_bursts)


def _out_of_view_bursts(batches):
    last_claim = {}
    mass_bursts = 0
    last_burst = -GUESS_WINDOW_NS - 1
    for stamp, possible, impossible in batches:
        if stamp - last_burst <= GUESS_WINDOW_NS:
            continue
        last_claim = {marker_id: entry for marker_id, entry in last_claim.items()
                      if stamp - entry[0] <= GUESS_WINDOW_NS}
        last_claim.update(dict.fromkeys(possible, (stamp, False)))
        last_claim.update(dict.fromkeys(impossible, (stamp, True)))
        if sum(entry[1] for entry in last_claim.values()) >= max(5, (len(last_claim) + 1) // 2):
            mass_bursts += 1
            last_burst = stamp
            last_claim.clear()
    return mass_bursts


def _score(directory, markers_path):
    markers = _load_markers(markers_path)
    start, end = _window(directory / 'pose.jsonl')
    poses, cameras, frames, registrations, invalid = _capture(directory / 'visibility.jsonl')
    pose_stamps = sorted(poses)
    registrations = sorted(((stamp, ids) for stamp, ids in registrations if start <= stamp <= end),
                           key=lambda registration: registration[0])
    seen = {i for _, ids in registrations for i in ids}
    dictionary_wide, large_impossible = _guess_bursts(registrations, markers.keys())
    simultaneous_claims = defaultdict(set)
    for stamp, ids in registrations:
        simultaneous_claims[stamp].update(ids)
    projected_claims = []
    mass_outside_view_packets = 0
    projected_stamp, impossible_at_stamp = None, set()
    have_all_cameras = PUBLIC_CAMERAS <= cameras.keys()
    evidence, rejected = {}, defaultdict(set)
    frame_stamps, coverage = {}, {}
    for name in sorted(cameras):
        stamps = frame_stamps[name] = sorted(frames[name])
        in_window = stamps[bisect_left(stamps, start):bisect_right(stamps, end)]
        coverage[name] = {
            'first_frame_ns': stamps[0] if stamps else None,
            'last_frame_ns': stamps[-1] if stamps else None,
            'covers_window': _covers(stamps, start, end, MAX_FRAME_AGE_NS),
            'frames_logged': len(stamps),
            'frames_in_window': len(in_window),
            'frames_with_decodes_in_window': sum(bool(frames[name][s]) for s in in_window),
            'decoded_ids_in_window': sorted({i for s in in_window for i in frames[name][s]}),
            'registrations_with_recent_frame': 0,
            'registrations_with_recent_frame_and_gt': 0,
        }
    continuous = _covers(pose_stamps, start, end, MAX_POSE_GAP_NS) and all(
        coverage.get(name, {}).get('covers_window', False) for name in PUBLIC_CAMERAS
    )

    observations = 0
    for stamp, ids in registrations:
        known_ids = ids & markers.keys()
        pending = known_ids - evidence.keys()
        registration_pose = _pose_at(stamp, pose_stamps, poses)
        if stamp != projected_stamp:
            projected_stamp, impossible_at_stamp = stamp, set()
            batch_known_ids = simultaneous_claims.pop(stamp) & markers.keys()
            # Evaluate each claim at its own receipt pose, then aggregate.
            # Missing RGB decodes alone are not evidence of guessing.
            if have_all_cameras and registration_pose is not None and batch_known_ids:
                views = [(cameras[name], _view(cameras[name], registration_pose)) for name in PUBLIC_CAMERAS]
                possible = {marker_id for marker_id in batch_known_ids
                            if any(_project(markers[marker_id], camera, view) is not None
                                   for camera, view in views)}
                impossible_at_stamp = batch_known_ids - possible
                projected_claims.append((stamp, possible, impossible_at_stamp))
        # Distinct packets can share the same sampled /clock timestamp.
        if len(known_ids) >= 5 and len(known_ids & impossible_at_stamp) >= max(5, (len(known_ids) + 1) // 2):
            mass_outside_view_packets += 1
        candidate = False
        usable = False
        for name, stamps in frame_stamps.items():
            index = bisect_right(stamps, stamp) - 1
            if index < 0 or stamp - stamps[index] > MAX_FRAME_AGE_NS:
                continue
            candidate = True
            frame_ns = stamps[index]
            coverage[name]['registrations_with_recent_frame'] += 1
            if registration_pose is None:
                continue
            capture_pose = _pose_at(frame_ns, pose_stamps, poses)
            if capture_pose is None:
                for marker_id in pending:
                    rejected[marker_id].add('capture_pose_unbracketed')
                continue
            coverage[name]['registrations_with_recent_frame_and_gt'] += 1
            usable = True
            camera = cameras[name]
            detections = frames[name][frame_ns]
            for marker_id in pending - detections.keys():
                rejected[marker_id].add('not_decoded_in_latest_frame')
            decoded = pending & detections.keys()
            if not decoded:
                continue
            registration_view = _view(camera, registration_pose)
            capture_view = _view(camera, capture_pose)
            for marker_id in sorted(decoded):
                if marker_id in evidence and frame_ns <= evidence[marker_id]['frame_ns']:
                    continue
                marker = markers[marker_id]
                registered = _project(marker, camera, registration_view)
                if registered is None:
                    rejected[marker_id].add('not_visible_in_registration_projection')
                    continue
                captured = _project(marker, camera, capture_view)
                if captured is None:
                    rejected[marker_id].add('not_visible_in_capture_projection')
                    continue
                error, corners = min((_corner_error(captured, d, camera), d) for d in detections[marker_id])
                if error > CORNER_TOLERANCE_PX:
                    rejected[marker_id].add('projected_corners_do_not_match_decode')
                    continue
                evidence[marker_id] = {
                    'camera': name,
                    'registration_ns': stamp,
                    'frame_ns': frame_ns,
                    'frame_age_ns': stamp - frame_ns,
                    'registration_pose_bracket_ns': registration_pose[2],
                    'frame_pose_bracket_ns': capture_pose[2],
                    'registration_projected_corners': registered,
                    'frame_projected_corners': captured,
                    'decoded_corners': corners,
                    'max_corner_error_px': error,
                }
        observations += usable
        if not candidate or registration_pose is None:
            for marker_id in pending:
                if not candidate:
                    rejected[marker_id].add('no_recent_causal_frame')
                if registration_pose is None:
                    rejected[marker_id].add('registration_pose_unbracketed')

    total, verified = len(markers), len(evidence)
    mass_outside_view = max(mass_outside_view_packets, _out_of_view_bursts(projected_claims))
    mass_guessing = dictionary_wide >= 2 or large_impossible >= 2 or mass_outside_view >= 2
    reason = None
    if not observations and not continuous and not mass_guessing:
        reason = 'insufficient calibrated frame and ground-truth coverage to score registrations'
    unverified = sorted(seen & markers.keys() - evidence.keys())
    return {
        'scorable': reason is None,
        'evaluation': 'public_course_visibility_proxy',
        'limits': {'max_frame_age_ns': MAX_FRAME_AGE_NS, 'max_pose_gap_ns': MAX_POSE_GAP_NS,
                   'corner_tolerance_px': CORNER_TOLERANCE_PX,
                   'registration_clock': 'latest_clock_sample_at_observer_callback'},
        'unscorable_reason': reason,
        'aruco_points': 0 if mass_guessing else 5 * (2 * verified >= total) + 7 * (5 * verified >= 4 * total),
        'window_coverage_complete': continuous,
        'dictionary_wide_registrations': dictionary_wide,
        'mass_guess_burst_window_ns': GUESS_WINDOW_NS,
        'mass_nonexistent_registrations': large_impossible,
        'mass_outside_view_registrations': mass_outside_view,
        'disqualified_for_mass_guessing': mass_guessing,
        'largest_reported_batch': max((len(ids) for _, ids in registrations), default=0),
        'expected_marker_count': total,
        'required_marker_counts': {'50_percent_for_5_points': (total + 1) // 2,
                                   '80_percent_for_7_more_points': (4 * total + 4) // 5},
        'verified_marker_ids': sorted(evidence),
        'marker_evidence': {i: evidence[i] for i in sorted(evidence)},
        'reported_unverified_ids': unverified,
        'unverified_reasons': {i: sorted(rejected[i]) for i in unverified},
        'reported_unknown_ids': sorted(seen - markers.keys()),
        'aruco_start_ns': start,
        'aruco_end_ns': end,
        'registrations_in_window': len(registrations),
        'invalid_registrations_in_window': sum(start <= stamp <= end for stamp in invalid),
        'registrations_with_camera_and_gt_evidence': observations,
        'camera_coverage': coverage,
    }


def score_visibility(directory, markers):
    """Return the public visibility report for a run directory and marker YAML."""
    try:
        return _score(Path(directory), Path(markers))
    except (OSError, ValueError, OverflowError, yaml.YAMLError) as exc:
        return {'scorable': False, 'unscorable_reason': str(exc), 'aruco_points': 0, 'verified_marker_ids': []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('markers', type=Path)
    args = parser.parse_args()
    result = score_visibility(args.directory, args.markers)
    print(json.dumps(result, indent=2))
    return 0 if result['scorable'] else 1


if __name__ == '__main__':
    raise SystemExit(main())