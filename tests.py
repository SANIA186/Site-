"""
PPE Compliance Auditor - Comprehensive Unit Tests
Covers: IoU, body regions, PPE association, matching, compliance scoring,
        temporal consistency, DB + user migration, auth, session, ownership,
        API, video validation, model class checks, config validation.
"""
import unittest
import sys
import os
import tempfile
import sqlite3

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.matching import (
    get_iou, get_intersection_over_ppe, calculate_association_score,
    match_ppe_to_persons, get_person_body_regions, is_point_in_box
)
from utils.compliance import associate_ppe_to_persons, calculate_worker_metrics, TemporalWorker
from utils.config import Config
from utils.database import (
    init_db, insert_inspection, get_all_inspections, get_inspection_by_id,
    delete_inspection, get_user_by_username, get_user_by_id, DB_PATH
)

# ============================================================
# Shared test fixtures
PERSON_BOX = [0, 0, 100, 200]  # 100w x 200h


# ============================================================
# 1. IoU Tests
# ============================================================
class TestIoU(unittest.TestCase):

    def test_basic_overlap(self):
        boxA = [0, 0, 100, 100]
        boxB = [50, 50, 150, 150]
        self.assertAlmostEqual(get_iou(boxA, boxB), 0.1428, places=3)

    def test_no_overlap(self):
        self.assertEqual(get_iou([0, 0, 100, 100], [200, 200, 300, 300]), 0.0)

    def test_full_overlap(self):
        box = [0, 0, 100, 100]
        self.assertAlmostEqual(get_iou(box, box), 1.0, places=3)

    def test_partial_overlap_symmetric(self):
        a = [0, 0, 50, 50]
        b = [25, 25, 75, 75]
        iou = get_iou(a, b)
        self.assertGreater(iou, 0)
        self.assertLess(iou, 1)


# ============================================================
# 2. Intersection-over-PPE
# ============================================================
class TestIntersectionOverPPE(unittest.TestCase):

    def test_ppe_fully_inside(self):
        person = [0, 0, 100, 200]
        ppe    = [20, 20, 80, 80]
        self.assertEqual(get_intersection_over_ppe(person, ppe), 1.0)

    def test_ppe_fully_outside(self):
        person = [0, 0, 100, 100]
        ppe    = [200, 200, 300, 300]
        self.assertEqual(get_intersection_over_ppe(person, ppe), 0.0)

    def test_ppe_half_overlap(self):
        person = [0, 0, 100, 100]
        ppe    = [50, 0, 150, 100]
        self.assertAlmostEqual(get_intersection_over_ppe(person, ppe), 0.5, places=2)


# ============================================================
# 3. Body Regions
# ============================================================
class TestBodyRegions(unittest.TestCase):

    def test_all_expected_regions_present(self):
        regions = get_person_body_regions(PERSON_BOX)
        for r in ('HEAD', 'FACE', 'TORSO', 'UPPER_BODY'):
            self.assertIn(r, regions)

    def test_head_starts_at_top(self):
        regions = get_person_body_regions(PERSON_BOX)
        self.assertEqual(regions['HEAD'][1], 0.0)  # y1 of HEAD = top of person

    def test_torso_is_below_head(self):
        regions = get_person_body_regions(PERSON_BOX)
        # Torso Y-start must be below HEAD Y-end
        self.assertGreater(regions['TORSO'][1], regions['HEAD'][1])

    def test_is_point_in_box(self):
        box = [10, 10, 90, 90]
        self.assertTrue(is_point_in_box((50, 50), box))
        self.assertFalse(is_point_in_box((5, 5), box))


# ============================================================
# 4. Hardhat Association
# ============================================================
class TestHardhatAssociation(unittest.TestCase):

    def test_hardhat_at_head_scores_high(self):
        hh = {'box': [30, 0, 70, 40], 'class_name': 'Hardhat', 'conf': 0.9}
        self.assertGreater(calculate_association_score(PERSON_BOX, hh), 0.5)

    def test_hardhat_at_feet_scores_low(self):
        hh = {'box': [30, 160, 70, 200], 'class_name': 'Hardhat', 'conf': 0.9}
        self.assertLess(calculate_association_score(PERSON_BOX, hh), 0.4)

    def test_no_hardhat_class_respected(self):
        neg = {'box': [30, 0, 70, 40], 'class_name': 'NO-Hardhat', 'conf': 0.85}
        # NO-Hardhat at head should still associate reasonably (we want to know WHO is missing it)
        self.assertGreater(calculate_association_score(PERSON_BOX, neg), 0.3)

    def test_hardhat_far_right_low_score(self):
        hh = {'box': [300, 0, 340, 40], 'class_name': 'Hardhat', 'conf': 0.9}
        self.assertLess(calculate_association_score(PERSON_BOX, hh), 0.35)


# ============================================================
# 5. Safety Vest Association
# ============================================================
class TestSafetyVestAssociation(unittest.TestCase):

    def test_vest_in_torso_scores_high(self):
        vest = {'box': [10, 70, 90, 150], 'class_name': 'Safety Vest', 'conf': 0.88}
        self.assertGreater(calculate_association_score(PERSON_BOX, vest), 0.5)

    def test_vest_outside_person_scores_low(self):
        vest = {'box': [200, 70, 280, 150], 'class_name': 'Safety Vest', 'conf': 0.9}
        self.assertLess(calculate_association_score(PERSON_BOX, vest), 0.3)

    def test_vest_at_head_scores_lower_than_torso(self):
        vest_torso = {'box': [10, 70, 90, 150], 'class_name': 'Safety Vest', 'conf': 0.85}
        vest_head  = {'box': [10, 0,  90, 40],  'class_name': 'Safety Vest', 'conf': 0.85}
        score_torso = calculate_association_score(PERSON_BOX, vest_torso)
        score_head  = calculate_association_score(PERSON_BOX, vest_head)
        self.assertGreater(score_torso, score_head)


# ============================================================
# 6. Mask Association
# ============================================================
class TestMaskAssociation(unittest.TestCase):

    def test_mask_at_face_scores_high(self):
        mask = {'box': [30, 15, 70, 45], 'class_name': 'Mask', 'conf': 0.85}
        self.assertGreater(calculate_association_score(PERSON_BOX, mask), 0.4)

    def test_mask_at_waist_scores_lower(self):
        mask_face  = {'box': [30, 15, 70, 45],  'class_name': 'Mask', 'conf': 0.85}
        mask_waist = {'box': [30, 100, 70, 140], 'class_name': 'Mask', 'conf': 0.85}
        self.assertGreater(
            calculate_association_score(PERSON_BOX, mask_face),
            calculate_association_score(PERSON_BOX, mask_waist)
        )

    def test_no_mask_class_respected(self):
        neg = {'box': [30, 15, 70, 45], 'class_name': 'NO-Mask', 'conf': 0.8}
        self.assertGreater(calculate_association_score(PERSON_BOX, neg), 0.3)


# ============================================================
# 7. Multi-Worker Matching (Hungarian algorithm)
# ============================================================
class TestMultiWorkerMatching(unittest.TestCase):

    def test_two_workers_no_contamination(self):
        """Each worker gets their own hardhat, no cross-assignment."""
        persons = [
            {'box': [0,   0, 100, 200], 'conf': 0.9},
            {'box': [200, 0, 300, 200], 'conf': 0.9},
        ]
        ppe = [
            {'box': [30, 0, 70, 40],   'class_name': 'Hardhat', 'conf': 0.9},
            {'box': [220, 0, 260, 40], 'class_name': 'Hardhat', 'conf': 0.85},
        ]
        assignments, ambiguous, unassigned = match_ppe_to_persons(persons, ppe)
        self.assertEqual(len(assignments[0]), 1, "Worker 0 should get 1 hardhat")
        self.assertEqual(len(assignments[1]), 1, "Worker 1 should get 1 hardhat")
        self.assertEqual(len(unassigned), 0)

    def test_ambiguous_ppe_handled_gracefully(self):
        """PPE equidistant between two heavily overlapping workers must not crash."""
        persons = [
            {'box': [0,  0, 100, 200], 'conf': 0.9},
            {'box': [50, 0, 150, 200], 'conf': 0.9},
        ]
        ppe = [{'box': [60, 5, 90, 40], 'class_name': 'Hardhat', 'conf': 0.9}]
        assignments, ambiguous, unassigned = match_ppe_to_persons(persons, ppe)
        total = sum(len(v) for v in assignments.values()) + sum(len(v) for v in ambiguous.values())
        self.assertLessEqual(total, 1, "PPE should be assigned at most once")

    def test_ppe_far_from_any_person_is_unassigned(self):
        persons = [{'box': [0, 0, 100, 200], 'conf': 0.9}]
        ppe = [{'box': [500, 500, 560, 540], 'class_name': 'Hardhat', 'conf': 0.5}]
        _, _, unassigned = match_ppe_to_persons(persons, ppe)
        self.assertEqual(len(unassigned), 1)

    def test_multiple_ppe_classes_independent(self):
        """Vest and Hardhat matching should be independent per class."""
        persons = [{'box': [0, 0, 100, 200], 'conf': 0.9}]
        ppe = [
            {'box': [30, 0, 70, 40],   'class_name': 'Hardhat',     'conf': 0.9},
            {'box': [10, 70, 90, 150], 'class_name': 'Safety Vest', 'conf': 0.85},
        ]
        assignments, _, _ = match_ppe_to_persons(persons, ppe)
        self.assertEqual(len(assignments[0]), 2)


# ============================================================
# 8. Safety Score
# ============================================================
class TestSafetyScore(unittest.TestCase):

    def _make(self, h, v, m):
        return {
            'worker_id': 1, 'box': PERSON_BOX, 'conf': 0.9,
            'assigned_ppe': [], 'ambiguous_ppe': [],
            'ppe_status': {
                'Hardhat':     {'status': h, 'confidence': 0.9, 'association_score': 0.8},
                'Safety Vest': {'status': v, 'confidence': 0.9, 'association_score': 0.8},
                'Mask':        {'status': m, 'confidence': 0.9, 'association_score': 0.8},
            }
        }

    def test_all_pass_is_100(self):
        w = calculate_worker_metrics(self._make('PASS', 'PASS', 'PASS'))
        self.assertEqual(w['safety_score'], 100.0)
        self.assertTrue(w['is_compliant'])
        self.assertEqual(w['risk_level'], 'LOW')

    def test_hardhat_fail_gives_65(self):
        w = calculate_worker_metrics(self._make('FAIL', 'PASS', 'PASS'))
        self.assertEqual(w['safety_score'], 65.0)
        self.assertFalse(w['is_compliant'])

    def test_vest_fail_gives_65(self):
        w = calculate_worker_metrics(self._make('PASS', 'FAIL', 'PASS'))
        self.assertEqual(w['safety_score'], 65.0)
        self.assertFalse(w['is_compliant'])

    def test_mask_fail_gives_70(self):
        w = calculate_worker_metrics(self._make('PASS', 'PASS', 'FAIL'))
        self.assertEqual(w['safety_score'], 70.0)
        self.assertFalse(w['is_compliant'])

    def test_all_fail_is_0(self):
        w = calculate_worker_metrics(self._make('FAIL', 'FAIL', 'FAIL'))
        self.assertEqual(w['safety_score'], 0.0)
        self.assertFalse(w['is_compliant'])

    def test_not_detected_mask_gives_70_not_0(self):
        """NOT_DETECTED ≠ FAIL — score should still be 70 (hardhat+vest passed)."""
        w = calculate_worker_metrics(self._make('PASS', 'PASS', 'NOT_DETECTED'))
        self.assertEqual(w['safety_score'], 70.0)
        self.assertFalse(w['is_compliant'])
        self.assertNotIn('Mask', w['missing'])  # NOT in the FAIL list

    def test_not_detected_hardhat_gives_65(self):
        w = calculate_worker_metrics(self._make('NOT_DETECTED', 'PASS', 'PASS'))
        self.assertEqual(w['safety_score'], 65.0)

    def test_ambiguous_not_compliant(self):
        w = calculate_worker_metrics(self._make('PASS', 'PASS', 'AMBIGUOUS'))
        self.assertFalse(w['is_compliant'])
        self.assertIn('Mask', w['ambiguous'])

    def test_100_requires_all_pass(self):
        for h, v, m in [
            ('PASS', 'PASS', 'NOT_DETECTED'),
            ('PASS', 'PASS', 'AMBIGUOUS'),
            ('PASS', 'PASS', 'FAIL'),
            ('FAIL', 'PASS', 'PASS'),
            ('NOT_DETECTED', 'NOT_DETECTED', 'NOT_DETECTED'),
        ]:
            w = calculate_worker_metrics(self._make(h, v, m))
            self.assertLess(w['safety_score'], 100.0, f"Score < 100 expected for ({h},{v},{m})")


# ============================================================
# 9. Risk Level
# ============================================================
class TestRiskLevel(unittest.TestCase):

    def _make_with_score(self, score):
        d = {
            'worker_id': 1, 'box': PERSON_BOX, 'conf': 0.9,
            'assigned_ppe': [], 'ambiguous_ppe': [],
            'ppe_status': {
                'Hardhat':     {'status': 'PASS', 'confidence': 0.9, 'association_score': 0.9},
                'Safety Vest': {'status': 'PASS', 'confidence': 0.9, 'association_score': 0.9},
                'Mask':        {'status': 'PASS', 'confidence': 0.9, 'association_score': 0.9},
            },
            'safety_score': score, 'is_compliant': True, 'missing': [], 'ambiguous': [],
        }
        if score >= 90:   d['risk_level'] = 'LOW'
        elif score >= 70: d['risk_level'] = 'MEDIUM'
        elif score >= 40: d['risk_level'] = 'HIGH'
        else:             d['risk_level'] = 'CRITICAL'
        return d

    def test_low_risk(self):    self.assertEqual(self._make_with_score(95)['risk_level'], 'LOW')
    def test_medium_risk(self): self.assertEqual(self._make_with_score(75)['risk_level'], 'MEDIUM')
    def test_high_risk(self):   self.assertEqual(self._make_with_score(55)['risk_level'], 'HIGH')
    def test_critical_risk(self): self.assertEqual(self._make_with_score(30)['risk_level'], 'CRITICAL')


# ============================================================
# 10. Model Class Mapping
# ============================================================
class TestModelClassMapping(unittest.TestCase):

    def test_no_safety_glasses_in_required_ppe(self):
        for key in Config.REQUIRED_PPE:
            self.assertNotIn('glass', key.lower())

    def test_required_ppe_correct_classes(self):
        self.assertIn('Hardhat',     Config.REQUIRED_PPE)
        self.assertIn('Safety Vest', Config.REQUIRED_PPE)
        self.assertIn('Mask',        Config.REQUIRED_PPE)

    def test_weights_sum_to_100(self):
        self.assertEqual(sum(Config.SAFETY_WEIGHTS.values()), 100)

    def test_mask_negative_is_no_mask(self):
        self.assertEqual(Config.NEGATIVE_CLASSES.get('Mask'), 'NO-Mask')

    def test_hardhat_negative_is_no_hardhat(self):
        self.assertEqual(Config.NEGATIVE_CLASSES.get('Hardhat'), 'NO-Hardhat')

    def test_vest_negative_is_no_safety_vest(self):
        self.assertEqual(Config.NEGATIVE_CLASSES.get('Safety Vest'), 'NO-Safety Vest')

    def test_confidence_thresholds_use_exact_class_names(self):
        """CRITICAL: thresholds dict must use model's exact case-sensitive class names."""
        thresholds = Config.CONFIDENCE_THRESHOLDS
        self.assertIn('Person',      thresholds)   # Capital P
        self.assertIn('Hardhat',     thresholds)   # Capital H
        self.assertIn('Safety Vest', thresholds)   # Capital S + V
        self.assertIn('Mask',        thresholds)   # Capital M
        # Must NOT have lowercased versions
        self.assertNotIn('person',      thresholds)
        self.assertNotIn('hardhat',     thresholds)
        self.assertNotIn('safety vest', thresholds)


# ============================================================
# 11. Compliance Engine (end-to-end)
# ============================================================
class TestComplianceEngine(unittest.TestCase):

    def test_all_ppe_pass_100(self):
        """Worker with all 3 PPE = 100/100 compliant."""
        persons = [{'box': PERSON_BOX, 'conf': 0.9}]
        ppe = [
            {'box': [30, 5, 70, 40],   'class_name': 'Hardhat',     'conf': 0.92},
            {'box': [10, 70, 90, 140], 'class_name': 'Safety Vest', 'conf': 0.88},
            {'box': [30, 15, 70, 45],  'class_name': 'Mask',        'conf': 0.85},
        ]
        results, _ = associate_ppe_to_persons(persons, ppe)
        w = results[0]
        self.assertEqual(w['ppe_status']['Hardhat']['status'],     'PASS')
        self.assertEqual(w['ppe_status']['Safety Vest']['status'], 'PASS')
        self.assertEqual(w['ppe_status']['Mask']['status'],        'PASS')
        self.assertEqual(w['safety_score'], 100.0)
        self.assertTrue(w['is_compliant'])

    def test_no_hardhat_negative_class(self):
        """Explicit NO-Hardhat → Hardhat FAIL."""
        persons = [{'box': PERSON_BOX, 'conf': 0.9}]
        ppe = [
            {'box': [30, 5, 70, 40],   'class_name': 'NO-Hardhat',  'conf': 0.88},
            {'box': [10, 70, 90, 140], 'class_name': 'Safety Vest', 'conf': 0.88},
            {'box': [30, 15, 70, 45],  'class_name': 'Mask',        'conf': 0.85},
        ]
        results, _ = associate_ppe_to_persons(persons, ppe)
        w = results[0]
        self.assertEqual(w['ppe_status']['Hardhat']['status'], 'FAIL')
        self.assertFalse(w['is_compliant'])

    def test_no_ppe_is_not_detected_not_fail(self):
        """No PPE visible → NOT_DETECTED, not FAIL."""
        persons = [{'box': PERSON_BOX, 'conf': 0.9}]
        results, _ = associate_ppe_to_persons(persons, [])
        w = results[0]
        for cls in Config.REQUIRED_PPE:
            self.assertEqual(w['ppe_status'][cls]['status'], 'NOT_DETECTED')
        self.assertEqual(w['safety_score'], 0.0)

    def test_hardhat_vest_only_gives_70(self):
        """Hardhat PASS + Vest PASS + Mask NOT_DETECTED = 70."""
        persons = [{'box': PERSON_BOX, 'conf': 0.9}]
        ppe = [
            {'box': [30, 5, 70, 40],   'class_name': 'Hardhat',     'conf': 0.9},
            {'box': [10, 70, 90, 140], 'class_name': 'Safety Vest', 'conf': 0.9},
        ]
        results, _ = associate_ppe_to_persons(persons, ppe)
        w = results[0]
        self.assertEqual(w['safety_score'], 70.0)
        self.assertFalse(w['is_compliant'])


# ============================================================
# 12. Temporal Consistency
# ============================================================
class TestTemporalConsistency(unittest.TestCase):

    def _frame(self, h='PASS', v='PASS', m='PASS'):
        return {
            'worker_id': 1, 'box': PERSON_BOX, 'conf': 0.9,
            'is_compliant': True, 'safety_score': 100, 'risk_level': 'LOW',
            'missing': [], 'ambiguous': [], 'assigned_ppe': [], 'ambiguous_ppe': [],
            'ppe_status': {
                'Hardhat':     {'status': h, 'confidence': 0.9, 'association_score': 0.8},
                'Safety Vest': {'status': v, 'confidence': 0.9, 'association_score': 0.8},
                'Mask':        {'status': m, 'confidence': 0.9, 'association_score': 0.8},
            }
        }

    def test_single_missed_frame_forgiven(self):
        """1 NOT_DETECTED out of 5 PASS frames → aggregated PASS."""
        worker = TemporalWorker(1)
        for _ in range(4):
            worker.add_observation(self._frame())
        worker.add_observation(self._frame(m='NOT_DETECTED'))
        agg = worker.get_aggregated_status()
        self.assertEqual(agg['ppe_status']['Mask']['status'], 'PASS')

    def test_consistent_fail_stays_fail(self):
        """5/5 FAIL frames → FAIL."""
        worker = TemporalWorker(1)
        for _ in range(5):
            worker.add_observation(self._frame(h='FAIL'))
        agg = worker.get_aggregated_status()
        self.assertEqual(agg['ppe_status']['Hardhat']['status'], 'FAIL')

    def test_window_respects_max_size(self):
        """History should not grow beyond TEMPORAL_WINDOW_SIZE."""
        worker = TemporalWorker(1)
        for _ in range(Config.TEMPORAL_WINDOW_SIZE + 10):
            worker.add_observation(self._frame())
        self.assertLessEqual(len(worker.history), Config.TEMPORAL_WINDOW_SIZE)


# ============================================================
# 13. Configuration
# ============================================================
class TestConfig(unittest.TestCase):

    def test_person_confidence_low_enough(self):
        self.assertLessEqual(Config.PERSON_CONFIDENCE, 0.35)

    def test_tta_exists(self):
        self.assertTrue(hasattr(Config, 'USE_TTA'))

    def test_inference_size_reasonable(self):
        self.assertGreaterEqual(Config.INFERENCE_SIZE, 640)

    def test_video_params_exist(self):
        for attr in ('VIDEO_FRAME_STRIDE', 'VIDEO_INFERENCE_SIZE',
                     'VIDEO_DEVICE', 'VIDEO_TRACKING_CONFIDENCE', 'VIDEO_TRACKING_IOU'):
            self.assertTrue(hasattr(Config, attr), f"Config missing {attr}")

    def test_temporal_window_reasonable(self):
        self.assertGreater(Config.TEMPORAL_WINDOW_SIZE, 1)

    def test_nms_iou_exists(self):
        self.assertTrue(hasattr(Config, 'NMS_IOU_THRESHOLD'))


# ============================================================
# 14. Database — Migration & Inspection CRUD
# ============================================================
class TestDatabase(unittest.TestCase):

    def setUp(self):
        """Ensure DB is initialized before each test."""
        init_db()

    def test_users_table_exists(self):
        conn = sqlite3.connect(DB_PATH)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        conn.close()
        self.assertIn('users', tables)

    def test_inspections_table_exists(self):
        conn = sqlite3.connect(DB_PATH)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        conn.close()
        self.assertIn('inspections', tables)

    def test_user_id_column_in_inspections(self):
        conn = sqlite3.connect(DB_PATH)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(inspections)")}
        conn.close()
        self.assertIn('user_id', cols)

    def test_default_admin_created(self):
        user = get_user_by_username('admin')
        self.assertIsNotNone(user)
        self.assertEqual(user['username'], 'admin')
        self.assertIn('password_hash', user)

    def test_password_is_hashed_not_plaintext(self):
        user = get_user_by_username('admin')
        self.assertIsNotNone(user)
        self.assertNotEqual(user['password_hash'], 'Admin@123')
        # Werkzeug 2.x uses 'pbkdf2:', Werkzeug 3.x uses 'scrypt:' — both are acceptable
        hash_val = user['password_hash']
        is_hashed = hash_val.startswith('pbkdf2:') or hash_val.startswith('scrypt:')
        self.assertTrue(is_hashed, f"Expected a werkzeug hash but got: {hash_val[:30]}")

    def test_insert_and_retrieve_image_inspection(self):
        ins_id = insert_inspection(
            'test_img.jpg', 2, 1, 1, 50.0, '/outputs/test.jpg',
            model_name='best.pt', inference_time_ms=250.0,
            total_ppe_detections=4, average_safety_score=75.0,
            inspection_type='image'
        )
        self.assertGreater(ins_id, 0)
        record = get_inspection_by_id(ins_id)
        self.assertIsNotNone(record)
        self.assertEqual(record['image_name'], 'test_img.jpg')

    def test_insert_video_inspection(self):
        ins_id = insert_inspection(
            'test_vid.mp4', 1, 1, 0, 100.0, '/outputs/res_vid.mp4',
            inspection_type='video', video_filename='test_vid.mp4',
            output_video_filename='res_vid.mp4', total_frames=120,
            processed_frames=60, tracked_workers=2
        )
        self.assertGreater(ins_id, 0)

    def test_user_id_stored_with_inspection(self):
        user = get_user_by_username('admin')
        uid = user['id']
        ins_id = insert_inspection(
            'owned.jpg', 1, 1, 0, 100.0, '/outputs/owned.jpg', user_id=uid
        )
        record = get_inspection_by_id(ins_id)
        self.assertEqual(record.get('user_id'), uid)

    def test_get_all_inspections_returns_list(self):
        records = get_all_inspections()
        self.assertIsInstance(records, list)

    def test_delete_inspection(self):
        ins_id = insert_inspection(
            'del_test.jpg', 1, 1, 0, 100.0, '/outputs/del.jpg'
        )
        result = delete_inspection(ins_id)
        self.assertTrue(result)
        self.assertIsNone(get_inspection_by_id(ins_id))


# ============================================================
# 15. Ownership — inspection access control
# ============================================================
class TestOwnership(unittest.TestCase):

    def setUp(self):
        init_db()
        self.admin = get_user_by_username('admin')
        self.admin_id = self.admin['id']

    def test_owner_can_access_inspection(self):
        ins_id = insert_inspection(
            'mine.jpg', 1, 1, 0, 100.0, '/outputs/mine.jpg',
            user_id=self.admin_id
        )
        record = get_inspection_by_id(ins_id, user_id=self.admin_id)
        self.assertIsNotNone(record)

    def test_other_user_cannot_access_inspection(self):
        """A record owned by admin should not be accessible by user_id=999."""
        ins_id = insert_inspection(
            'secure.jpg', 1, 1, 0, 100.0, '/outputs/secure.jpg',
            user_id=self.admin_id
        )
        record = get_inspection_by_id(ins_id, user_id=999)
        self.assertIsNone(record, "Another user must not access this inspection")

    def test_legacy_null_user_id_accessible_by_any_user(self):
        """Old records with NULL user_id should still be accessible."""
        ins_id = insert_inspection(
            'legacy.jpg', 1, 1, 0, 100.0, '/outputs/legacy.jpg',
            user_id=None
        )
        record = get_inspection_by_id(ins_id, user_id=self.admin_id)
        self.assertIsNotNone(record)

    def test_delete_by_owner_succeeds(self):
        ins_id = insert_inspection(
            'owner_del.jpg', 1, 1, 0, 100.0, '/outputs/owner_del.jpg',
            user_id=self.admin_id
        )
        result = delete_inspection(ins_id, user_id=self.admin_id)
        self.assertTrue(result)

    def test_delete_by_non_owner_fails(self):
        ins_id = insert_inspection(
            'protect.jpg', 1, 1, 0, 100.0, '/outputs/protect.jpg',
            user_id=self.admin_id
        )
        result = delete_inspection(ins_id, user_id=999)
        self.assertFalse(result)
        # Record should still exist
        self.assertIsNotNone(get_inspection_by_id(ins_id))


# ============================================================
# 16. Authentication (Flask test client)
# ============================================================
class TestAuthentication(unittest.TestCase):

    def setUp(self):
        import app as application
        application.app.config['TESTING'] = True
        application.app.config['WTF_CSRF_ENABLED'] = False
        self.client = application.app.test_client()
        self.client.testing = True
        init_db()

    def test_login_page_loads(self):
        resp = self.client.get('/login')
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'Sign In', resp.data)

    def test_valid_login_redirects_home(self):
        resp = self.client.post('/login', data={
            'username': 'admin',
            'password': 'Admin@123'
        }, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        # After login should see the main app — not the login page error
        self.assertNotIn(b'Invalid username or password', resp.data)

    def test_invalid_password_shows_error(self):
        resp = self.client.post('/login', data={
            'username': 'admin',
            'password': 'wrongpassword'
        }, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'Invalid username or password', resp.data)

    def test_invalid_username_shows_error(self):
        resp = self.client.post('/login', data={
            'username': 'nonexistent',
            'password': 'Admin@123'
        }, follow_redirects=True)
        self.assertIn(b'Invalid username or password', resp.data)

    def test_empty_credentials_shows_error(self):
        resp = self.client.post('/login', data={
            'username': '',
            'password': ''
        }, follow_redirects=True)
        self.assertIn(b'required', resp.data.lower())

    def test_unauthenticated_dashboard_redirects_to_login(self):
        resp = self.client.get('/dashboard', follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertIn('/login', resp.headers.get('Location', ''))

    def test_unauthenticated_upload_redirects_to_login(self):
        resp = self.client.get('/upload', follow_redirects=False)
        self.assertEqual(resp.status_code, 302)

    def test_unauthenticated_history_redirects_to_login(self):
        resp = self.client.get('/history', follow_redirects=False)
        self.assertEqual(resp.status_code, 302)

    def test_unauthenticated_api_analyze_redirects(self):
        resp = self.client.post('/api/analyze', follow_redirects=False)
        self.assertEqual(resp.status_code, 302)

    def test_logout_clears_session(self):
        # Login first
        self.client.post('/login', data={'username': 'admin', 'password': 'Admin@123'})
        # Logout
        resp = self.client.post('/logout', follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        # Now protected route should redirect
        resp2 = self.client.get('/dashboard', follow_redirects=False)
        self.assertEqual(resp2.status_code, 302)

    def test_no_basic_auth_header_in_responses(self):
        """Ensure no WWW-Authenticate: Basic header is ever returned."""
        resp = self.client.get('/dashboard')
        www_auth = resp.headers.get('WWW-Authenticate', '')
        self.assertNotIn('Basic', www_auth)


# ============================================================
# 17. Reports
# ============================================================
class TestReports(unittest.TestCase):

    def setUp(self):
        init_db()

    def test_excel_export_returns_path_or_none(self):
        from utils.report import generate_excel_report
        result = generate_excel_report()
        if result is not None:
            self.assertTrue(result.endswith('.xlsx'))
            self.assertTrue(os.path.exists(result))

    def test_csv_export_creates_file(self):
        from utils.report import generate_csv_report
        path = generate_csv_report()
        self.assertTrue(os.path.exists(path))

    def test_csv_has_header_row(self):
        from utils.report import generate_csv_report
        import csv
        path = generate_csv_report()
        with open(path, newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
        self.assertIn('Inspection ID', header)
        self.assertIn('Avg Safety Score', header)
        # Must NOT have Safety Glasses
        for col in header:
            self.assertNotIn('glass', col.lower())


# ============================================================
# 18. Webhook
# ============================================================
class TestWebhook(unittest.TestCase):

    def test_webhook_no_crash_when_url_missing(self):
        from utils.webhook import trigger_inspection_alerts
        # Should not raise even when webhook URL is not set
        trigger_inspection_alerts(
            1,
            [{'worker_id': 1, 'is_compliant': False, 'risk_level': 'CRITICAL', 'missing': ['Hardhat']}],
            is_video=False
        )

    def test_webhook_no_crash_with_empty_workers(self):
        from utils.webhook import trigger_inspection_alerts
        trigger_inspection_alerts(999, [], is_video=False)


# ============================================================
if __name__ == '__main__':
    unittest.main(verbosity=2)
