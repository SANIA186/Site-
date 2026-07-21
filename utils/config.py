import os
import torch

class Config:
    # ============================================================
    # Model Settings
    # ============================================================
    MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'best.pt')
    FALLBACK_MODEL_PATH = 'yolov8n.pt'

    # ============================================================
    # Image Inference Settings
    # ============================================================
    INFERENCE_SIZE = 1024          # Input resolution for still images
    USE_TTA = True                 # Test-time augmentation (multi-scale + flips)
    NMS_IOU_THRESHOLD = 0.45      # IoU threshold for Non-Maximum Suppression
    NMS_AGNOSTIC = False           # Class-agnostic NMS (better for crowded scenes if True)

    # ============================================================
    # Per-Class Confidence Thresholds
    # IMPORTANT: Keys MUST match model.names exactly (case-sensitive)
    # ============================================================
    PERSON_CONFIDENCE = 0.25       # Lower = more recall for tilted/small/occluded workers
    HARDHAT_CONFIDENCE = 0.20
    VEST_CONFIDENCE = 0.20
    MASK_CONFIDENCE = 0.15         # Masks are small; lower threshold needed

    # These keys MUST use exact model class names — looked up with exact case
    CONFIDENCE_THRESHOLDS = {
        'Person':         PERSON_CONFIDENCE,
        'Hardhat':        HARDHAT_CONFIDENCE,
        'Safety Vest':    VEST_CONFIDENCE,
        'Mask':           MASK_CONFIDENCE,
        'NO-Hardhat':     0.20,
        'NO-Safety Vest': 0.20,
        'NO-Mask':        0.20,
        'Safety Cone':    0.30,
        'machinery':      0.30,
        'vehicle':        0.30,
    }
    DEFAULT_CONFIDENCE = 0.20

    # ============================================================
    # Required PPE (ONLY what the model actually supports)
    # ============================================================
    REQUIRED_PPE = {
        'Hardhat':     True,
        'Safety Vest': True,
        'Mask':        True,
        # Safety Glasses is NOT supported by this model
    }

    # Negative class mappings (model-detected absence indicators)
    NEGATIVE_CLASSES = {
        'Hardhat':     'NO-Hardhat',
        'Safety Vest': 'NO-Safety Vest',
        'Mask':        'NO-Mask',
    }

    # ============================================================
    # Safety Score Weights — must sum to 100
    # ============================================================
    SAFETY_WEIGHTS = {
        'Hardhat':     35,
        'Safety Vest': 35,
        'Mask':        30,
    }

    # ============================================================
    # Risk Level Thresholds (score-based)
    # ============================================================
    RISK_THRESHOLDS = {
        'LOW':    90,   # >= 90
        'MEDIUM': 70,   # 70–89
        'HIGH':   40,   # 40–69
        # CRITICAL: < 40
    }

    # ============================================================
    # Worker-PPE Association Settings
    # ============================================================
    MIN_ASSOCIATION_SCORE = 0.30   # Below this score, PPE is unassigned
    AMBIGUITY_MARGIN = 0.10        # If best - second_best < margin, mark AMBIGUOUS

    # Body region definitions (normalized Y positions within person bounding box)
    BODY_REGIONS = {
        'HEAD':       (0.00, 0.25),
        'FACE':       (0.05, 0.30),
        'UPPER_BODY': (0.20, 0.50),
        'TORSO':      (0.25, 0.70),
        'HAND_ARM':   (0.45, 0.85),
        'LOWER_BODY': (0.65, 1.00),
    }

    # Expected body region per PPE class (used for association scoring)
    EXPECTED_REGIONS = {
        'Hardhat':        'HEAD',
        'NO-Hardhat':     'HEAD',
        'Mask':           'FACE',
        'NO-Mask':        'FACE',
        'Safety Vest':    'TORSO',
        'NO-Safety Vest': 'TORSO',
    }

    # ============================================================
    # Video & Tracking Configuration
    # ============================================================
    VIDEO_FRAME_STRIDE = 2             # Process every Nth frame (2 = every other frame)
    VIDEO_INFERENCE_SIZE = 800         # Resolution for video frames (lower = faster)
    VIDEO_DEVICE = '0' if torch.cuda.is_available() else 'cpu'
    VIDEO_TRACKING_CONFIDENCE = 0.15   # Lower to maintain tracking through occlusion
    VIDEO_TRACKING_IOU = 0.45          # IoU threshold for track association

    # Temporal smoothing over video frames
    TEMPORAL_WINDOW_SIZE = 15          # How many frames to keep per tracked worker
    TEMPORAL_PASS_THRESHOLD = 0.40     # Fraction of frames needed to confirm PASS/FAIL
