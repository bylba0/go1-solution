"""Summarize one recorded public run; reported IDs are not Judge visibility evidence."""

import argparse
import json
import re
from pathlib import Path


def summarize(directory, markers):
    with (directory / 'pose.jsonl').open() as log:
        samples = [json.loads(line) for line in log if line.strip()]
    if not samples:
        return {'result': 'no action accepted; no pose samples'}
    end = samples[-1]
    known_ids = {int(marker) for marker in re.findall(r'^- id:\s*(\d+)\s*$', markers.read_text(), re.M)}
    reported = set(end['ids_reported'])
    contact_log = (directory / 'contacts.log').read_text()
    truth_ns = round(end['sim_time'] * 1e9)
    action_start, action_end = end.get('aruco_start_ns'), end.get('aruco_end_ns')
    start_ns = round(end.get('action_start_sim_time', samples[0]['sim_time']) * 1e9)
    if action_start is not None:
        start_ns = min(start_ns, action_start)
    end_ns = max(truth_ns, action_end) if action_end is not None else truth_ns
    terminal_truth = end.get('fresh_terminal_ground_truth', True) and (
        action_end is None or truth_ns >= action_end
    )
    physical_finish = bool(end.get('physical_finish') and end.get('action_status') is not None and terminal_truth)
    totals = None
    for footer in re.finditer(
        r'^physics_frames=(\d+) missed_steps=(\d+) first_ns=(\d+) last_ns=(\d+) violations=\d+( span_ends=1)?$',
        contact_log, re.M,
    ):
        totals = footer
    coverage = bool(totals and int(totals[3]) <= start_ns and int(totals[4]) >= end_ns)
    complete = bool(coverage and int(totals[2]) == 0)
    have_span_ends = bool(totals and totals[5])
    confirmed = re.findall(r'^contact start_ns=(\d+) confirmed_ns=(\d+) force_N=\S+ pair=(.+)$', contact_log, re.M)
    if have_span_ends:
        span_ends = {(int(start), pair): int(end) for start, end, pair in re.findall(
            r'^contact_end start_ns=(\d+) end_ns=(\d+) pair=(.+)$', contact_log, re.M,
        )}
        contacts = sum(min(end_ns, span_ends.get((int(start), pair), int(totals[4])))
                       - max(start_ns, int(start)) >= 20_000_000 for start, _, pair in confirmed)
    else:
        # Historical transport logs record confirmation, not the full span.
        contacts = sum(start_ns <= int(stamp) <= end_ns for _, stamp, _ in confirmed)
    return {
        'action_status': end.get('action_status'),
        'physical_finish': physical_finish,
        'final_xy_error_m': end['xy_error'],
        'final_yaw_error_deg': end['yaw_error_deg'],
        'forbidden_contact_events': contacts,
        'contact_log_complete': complete,
        'contact_span_ends': have_span_ends,
        'collision_free_finish': bool(physical_finish and complete and not contacts),
        'missed_physics_steps': int(totals[2]) if totals else None,
        'expected_marker_count': len(known_ids),
        'reported_known_ids': sorted(reported & known_ids),
        'reported_unknown_ids': sorted(reported - known_ids),
        'marker_coverage_proxy': len(reported & known_ids) / len(known_ids) if known_ids else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('markers', type=Path)
    parser.add_argument('--require-clean-finish', action='store_true',
                        help='fail unless the Action succeeds, the robot reaches the goal and contacts are ruled out')
    parser.add_argument('--require-full-score', action='store_true',
                        help='require a clean finish and 12 points in the local visibility assessment')
    args = parser.parse_args()
    result = summarize(args.directory, args.markers)
    if args.require_full_score:
        from visibility_score import score_visibility

        visibility = score_visibility(args.directory, args.markers)
        (args.directory / 'visibility-summary.json').write_text(json.dumps(visibility, indent=2) + '\n')
        visible_interval = visibility.get('window_coverage_complete', False)
        aruco = visibility['aruco_points'] if visibility['scorable'] and visible_interval else None
        finish_points = 15 if result.get('physical_finish') else 0
        safety_points = 8 if result.get('collision_free_finish') and result.get('contact_span_ends') else 0
        result['local_score'] = {
            'basis': 'public_course_with_local_visibility_check',
            'physical_finish_points': finish_points,
            'collision_free_points': safety_points,
            'visibility_interval_covered': visible_interval,
            'aruco_points': aruco,
            'verified_marker_ids': visibility['verified_marker_ids'],
            'total_points': finish_points + safety_points + aruco if aruco is not None else None,
        }
    print(json.dumps(result, indent=2))
    if args.require_full_score:
        return 0 if result.get('action_status') == 4 and result['local_score']['total_points'] == 35 else 1
    if args.require_clean_finish:
        return 0 if result.get('action_status') == 4 and result.get('collision_free_finish') else 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
