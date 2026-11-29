import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from course_summary import summarize
from visibility_score import score_visibility


NS_PER_MS = 1_000_000
START_MS = 1000
END_MS = 3000
S = math.sqrt(0.5)

# With the trunk at (0, 0, 1), the north and south cameras sit at y=+1
# and y=-1 and look out toward the marker walls at y=+3 and y=-3.
# Optical down is world -Z; optical right is +X for north and -X for south.
# At depth 2 m, f=80 gives 40 px/m. Each 0.5 m black square is 20 px
# wide and is centered at v=60. Pin the mirrored u centers by hand.
COLUMNS = (
    # World x, north image u, south image u
    (-2, 40, 200),
    (-1, 80, 160),
    (0, 120, 120),
    (1, 160, 80),
    (2, 200, 40),
)
MARKERS = [
    {'id': 2 * column + side, 'x': x, 'y': y, 'z': 1, 'yaw_normal': yaw}
    for column, (x, _, _) in enumerate(COLUMNS)
    for side, (y, yaw) in enumerate(((3, -math.pi / 2), (-3, math.pi / 2)))
]
CAMERAS = [
    {
        'type': 'camera', 'camera': name, 'width': 240, 'height': 120,
        'k': [80, 0, 120, 0, 80, 60, 0, 0, 1], 'xyz': [0, y, 0], 'quat': quat,
    }
    for name, y, quat in (('north', 1, [-S, 0, 0, S]), ('south', -1, [0, S, -S, 0]))
]


def decode(marker_id):
    _, north_u, south_u = COLUMNS[marker_id // 2]
    u = north_u if marker_id % 2 == 0 else south_u
    return {'id': marker_id, 'corners': [[u - 10, 50], [u + 10, 50], [u + 10, 70], [u - 10, 70]]}


def frame(camera, ms, *detections):
    return {'type': 'frame', 'camera': camera, 'stamp_ns': ms * NS_PER_MS, 'markers': detections}


def registration(ms, *ids):
    return {'type': 'registration', 'stamp_ns': ms * NS_PER_MS, 'ids': ids}


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


class VisibilityScoreTest(unittest.TestCase):
    def score(self, records, *, gt_overrides_ms=None):
        gt_overrides_ms = gt_overrides_ms or {}
        poses = []
        # Give every event exact GT, so negative cases cannot pass because of absent GT.
        for stamp in sorted({row['stamp_ns'] for row in records}):
            xyz, quat = gt_overrides_ms.get(stamp // NS_PER_MS, ([0, 0, 1], [0, 0, 0, 1]))
            poses.append({'type': 'pose', 'stamp_ns': stamp, 'xyz': xyz, 'quat': quat})
        with TemporaryDirectory() as run:
            directory = Path(run)
            markers = directory / 'markers.yaml'
            # JSON is a subset of YAML.
            markers.write_text(json.dumps({'marker_size_black': 0.5, 'markers': MARKERS}), encoding='utf-8')
            write_jsonl(directory / 'pose.jsonl', [{
                'aruco_start_ns': START_MS * NS_PER_MS, 'aruco_end_ns': END_MS * NS_PER_MS,
            }])
            write_jsonl(directory / 'visibility.jsonl', [*CAMERAS, *poses, *records])
            return score_visibility(directory, markers)

    def assert_score(self, result, points, verified):
        self.assertTrue(result['scorable'], result)
        self.assertEqual(result['verified_marker_ids'], verified)
        self.assertEqual(result['aruco_points'], points)

    def test_exact_thresholds_on_same_mirrored_course(self):
        frames = [
            frame('north', 1200, *(decode(i) for i in (0, 2, 4, 6, 8))),
            frame('south', 1200, *(decode(i) for i in (1, 3, 5, 7, 9))),
        ]
        for count, points in ((4, 0), (5, 5), (7, 5), (8, 12)):
            with self.subTest(registered=count):
                ids = list(range(count))
                result = self.score([*frames, registration(1250, *ids)])
                self.assert_score(result, points, ids)

    def test_stale_future_outside_window_and_duplicate_evidence_cannot_add_points(self):
        result = self.score([
            frame('north', 980, decode(4)), registration(990, 4),  # before the action
            frame('north', 1100, decode(6)), registration(1351, 6),  # 251 ms old
            registration(1800, 8), frame('north', 1801, decode(8)),  # 1 ms in the future
            frame('north', 2200, decode(0), decode(2)),
            frame('south', 2200, decode(1), decode(3)),
            registration(2250, 0, 0, 1, 1, 2, 3, 3),
            registration(2260, 0, 1, 2, 3),
            frame('south', END_MS, decode(5)), registration(END_MS + 1, 5),  # after the action
        ])
        self.assert_score(result, 0, [0, 1, 2, 3])
        self.assertEqual(result['registrations_in_window'], 4)
        self.assertEqual(result['reported_unverified_ids'], [6, 8])
        for marker_id in (6, 8):
            self.assertIn('no_recent_causal_frame', result['unverified_reasons'][marker_id])

    def test_decoded_square_with_correct_center_but_wrong_size_is_rejected(self):
        # The claimed ID projects to a 20 px square, not this centered 8 px square.
        wrong_square = {'id': 4, 'corners': [[116, 56], [124, 56], [124, 64], [116, 64]]}
        result = self.score([
            frame('north', 1200, decode(0), decode(2), wrong_square),
            frame('south', 1200, decode(1), decode(3)),
            registration(1250, 0, 1, 2, 3, 4),
        ])
        self.assert_score(result, 0, [0, 1, 2, 3])
        self.assertIn('projected_corners_do_not_match_decode', result['unverified_reasons'][4])

    def test_back_facing_marker_at_capture_or_registration_is_rejected(self):
        # Turn the trunk 180 degrees and move it to y=6. Its north camera
        # is now at y=5, still 2 m from centered marker 4 and looking toward
        # its plane, but seeing its back. The square alone cannot tell.
        behind_marker = ([0, 6, 1], [0, 0, 1, 0])
        for ms, stage in ((1200, 'capture'), (1250, 'registration')):
            with self.subTest(back_facing_at=stage):
                result = self.score([
                    frame('north', 1200, decode(4)), registration(1250, 4),
                ], gt_overrides_ms={ms: behind_marker})
                self.assert_score(result, 0, [])
                self.assertIn(f'not_visible_in_{stage}_projection', result['unverified_reasons'][4])

    def test_projection_beyond_renderer_clip_at_registration_is_rejected(self):
        # Marker 4 is centered, front-facing, and decodable at capture.
        # At registration the auxiliary camera moved back to 5.25 m.
        result = self.score([
            frame('north', 1200, decode(4)), registration(1250, 4),
        ], gt_overrides_ms={1250: ([0, -3.25, 1], [0, 0, 0, 1])})
        self.assert_score(result, 0, [])
        self.assertIn('not_visible_in_registration_projection', result['unverified_reasons'][4])

    def test_repeated_dictionary_sweep_voids_aruco_points(self):
        for dictionary_subset in (range(50), range(49)):
            with self.subTest(batch_size=len(dictionary_subset)):
                result = self.score([
                    frame('north', 1200, *(decode(i) for i in (0, 2, 4, 6))),
                    frame('south', 1200, *(decode(i) for i in (1, 3, 5, 7))),
                    registration(1250, *dictionary_subset), registration(1260, *dictionary_subset),
                ])
                self.assertEqual(result['verified_marker_ids'], list(range(8)))
                self.assertEqual(result['aruco_points'], 0)
                self.assertTrue(result['disqualified_for_mass_guessing'])

    def test_dictionary_sweep_split_into_singleton_messages_still_voids_points(self):
        real_detections = [
            frame('north', 1200, *(decode(i) for i in (0, 2, 4, 6))),
            frame('south', 1200, *(decode(i) for i in (1, 3, 5, 7))),
            registration(1230, *range(8)), registration(1240, 49),
        ]
        singletons = [registration(ms + i, i) for ms in (1400, 1800) for i in range(50)]
        self.assert_score(self.score(real_detections), 12, list(range(8)))
        result = self.score(real_detections + singletons)
        self.assert_score(result, 0, list(range(8)))
        self.assertTrue(result['disqualified_for_mass_guessing'])
        self.assertEqual(result['mass_nonexistent_registrations'], 2)

    def test_latest_frame_without_decode_cannot_reuse_occluded_marker(self):
        result = self.score([
            frame('north', 1200, decode(0), decode(2), decode(4)),
            # Simulate occlusion: geometry is unchanged, but the latest
            # image decodes the neighbors and no longer decodes marker 4.
            frame('north', 1225, decode(0), decode(2)),
            frame('south', 1225, decode(1), decode(3)),
            registration(1250, 0, 1, 2, 3, 4),
        ])
        self.assert_score(result, 0, [0, 1, 2, 3])
        self.assertIn('not_decoded_in_latest_frame', result['unverified_reasons'][4])

    def test_stale_terminal_pose_cannot_hide_a_contact_before_action_result(self):
        with TemporaryDirectory() as run:
            directory = Path(run)
            markers = directory / 'markers.yaml'
            markers.write_text('markers:\n- id: 0\n')
            write_jsonl(directory / 'pose.jsonl', [{
                'action_status': 4, 'physical_finish': True, 'xy_error': 0.2, 'yaw_error_deg': 5,
                'ids_reported': [], 'action_start_sim_time': 1.0, 'sim_time': 2.0,
                'aruco_start_ns': 1_000_000_000, 'aruco_end_ns': 2_500_000_000,
            }])
            (directory / 'contacts.log').write_text(
                'contact start_ns=2250000000 confirmed_ns=2270000000 force_N=18 pair=calf floor\n'
                'physics_frames=3000 missed_steps=0 first_ns=1000000 last_ns=3000000000 violations=1\n'
            )
            result = summarize(directory, markers)
            self.assertFalse(result['physical_finish'])
            self.assertEqual(result['forbidden_contact_events'], 1)
            self.assertFalse(result['collision_free_finish'])

    def test_only_duration_inside_action_qualifies_when_contact_straddles_start(self):
        with TemporaryDirectory() as run:
            directory = Path(run)
            markers = directory / 'markers.yaml'
            markers.write_text('markers:\n- id: 0\n')
            write_jsonl(directory / 'pose.jsonl', [{
                'action_status': 4, 'physical_finish': True, 'xy_error': 0.2, 'yaw_error_deg': 5,
                'ids_reported': [], 'action_start_sim_time': 1.0, 'sim_time': 2.0,
            }])
            for end_ms, violations in ((1005, 0), (1020, 1)):
                with self.subTest(overlap_ms=end_ms - 1000):
                    (directory / 'contacts.log').write_text(
                        'contact start_ns=950000000 confirmed_ns=970000000 force_N=18 pair=calf floor\n'
                        f'contact_end start_ns=950000000 end_ns={end_ms * NS_PER_MS} pair=calf floor\n'
                        'physics_frames=3000 missed_steps=0 first_ns=1000000 last_ns=3000000000'
                        ' violations=1 span_ends=1\n'
                    )
                    result = summarize(directory, markers)
                    self.assertEqual(result['forbidden_contact_events'], violations)
                    self.assertEqual(result['collision_free_finish'], not violations)


if __name__ == '__main__':
    unittest.main()
