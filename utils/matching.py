import numpy as np
from scipy.optimize import linear_sum_assignment
from .config import Config

def get_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def get_intersection_over_ppe(person_box, ppe_box):
    xA = max(person_box[0], ppe_box[0])
    yA = max(person_box[1], ppe_box[1])
    xB = min(person_box[2], ppe_box[2])
    yB = min(person_box[3], ppe_box[3])
    
    interArea = max(0, xB - xA) * max(0, yB - yA)
    ppeArea = (ppe_box[2] - ppe_box[0]) * (ppe_box[3] - ppe_box[1])
    
    if ppeArea == 0:
        return 0.0
    return interArea / ppeArea

def get_person_body_regions(person_box):
    px1, py1, px2, py2 = person_box
    ph = py2 - py1
    pw = px2 - px1
    
    regions = {}
    for region_name, (y_start_pct, y_end_pct) in Config.BODY_REGIONS.items():
        ry1 = py1 + ph * y_start_pct
        ry2 = py1 + ph * y_end_pct
        regions[region_name] = [px1, ry1, px2, ry2]
        
    return regions

def is_point_in_box(pt, box):
    return (box[0] <= pt[0] <= box[2]) and (box[1] <= pt[1] <= box[3])

def calculate_association_score(person_box, ppe_item):
    """
    Calculates a robust, PPE-class-specific score for associating a PPE item to a person.
    Uses multi-signal scoring: spatial overlap, expected body region proximity, 
    confidence, relative scale, and vertical/horizontal alignment.
    Uses exact model class names (Hardhat, Safety Vest, Mask, NO-Hardhat, etc.)
    """
    ppe_box = ppe_item['box']
    ppe_cls = ppe_item['class_name']
    ppe_conf = ppe_item['conf']
    
    # Intersection over PPE (how much of the PPE is "inside" the person box)
    io_ppe = get_intersection_over_ppe(person_box, ppe_box)
    
    # PPE center
    pc_x = (ppe_box[0] + ppe_box[2]) / 2.0
    pc_y = (ppe_box[1] + ppe_box[3]) / 2.0
    
    # Person dimensions
    px1, py1, px2, py2 = person_box
    pw = px2 - px1
    ph = py2 - py1
    
    if pw <= 0 or ph <= 0:
        return 0.0
    
    # Person center X (for horizontal alignment checks)
    p_cx = (px1 + px2) / 2.0
    
    # Expected region for this PPE class (using exact model class names)
    expected_region_name = Config.EXPECTED_REGIONS.get(ppe_cls, 'TORSO')
    regions = get_person_body_regions(person_box)
    expected_box = regions.get(expected_region_name, [px1, py1, px2, py2])
    
    # Distance from PPE center to expected region center (normalized to person size)
    exp_c_x = (expected_box[0] + expected_box[2]) / 2.0
    exp_c_y = (expected_box[1] + expected_box[3]) / 2.0
    
    dist_x = abs(pc_x - exp_c_x) / pw
    dist_y = abs(pc_y - exp_c_y) / ph
    dist_score = max(0, 1.0 - (dist_x + dist_y))
    
    in_expected_region = is_point_in_box((pc_x, pc_y), expected_box)
    
    # Base score: IoP overlap + distance score + confidence
    score = (io_ppe * 0.35) + (dist_score * 0.35) + (ppe_conf * 0.15)
    
    if in_expected_region:
        score += 0.15  # Bonus for PPE center being in expected region
    
    # ====================================================
    # PPE-class-specific rules (using exact model classes)
    # ====================================================
    
    if ppe_cls in ['Hardhat', 'NO-Hardhat']:
        # Hardhat must be strictly in the upper 35% of the person bounding box
        head_threshold_y = py1 + ph * 0.35
        if pc_y > head_threshold_y:
            score -= 0.5  # Strong penalty - hardhat detected too low
        # Horizontal alignment bonus/penalty
        horiz_dist = abs(pc_x - p_cx) / pw
        if horiz_dist < 0.3:
            score += 0.05
        else:
            score -= 0.1 * horiz_dist
            
    elif ppe_cls in ['Safety Vest', 'NO-Safety Vest']:
        # Safety vest requires significant overlap with the torso region
        if io_ppe < 0.3:
            score -= 0.4  # Low overlap = likely belongs to another person
        elif io_ppe >= 0.6:
            score += 0.1  # Bonus for high overlap
        # Vest center should be in middle of person body
        if pc_y < py1 + ph * 0.15 or pc_y > py1 + ph * 0.8:
            score -= 0.25  # Penalty if vest is near head or feet
            
    elif ppe_cls in ['Mask', 'NO-Mask']:
        # Mask must be in the head/face region (upper 30%)
        face_threshold_y = py1 + ph * 0.30
        if pc_y > face_threshold_y:
            score -= 0.4  # Penalty if mask detected too low
        # Strict horizontal alignment for face
        horiz_dist = abs(pc_x - p_cx) / pw
        if horiz_dist < 0.25:
            score += 0.05
        else:
            score -= 0.2 * horiz_dist
        
    return max(0.0, min(1.0, score))

def match_ppe_to_persons(persons, ppe_items):
    """
    Uses Hungarian algorithm for global 1-to-1 mapping of PPE to workers, per class.
    Prevents cross-worker PPE contamination.
    Returns: assignments (dict), ambiguous_assignments (dict), unassigned_ppe (list)
    """
    assignments = {i: [] for i in range(len(persons))}
    ambiguous_assignments = {i: [] for i in range(len(persons))}
    unassigned_ppe = []
    
    # Group PPE by class so hardhats don't compete with vest slots etc.
    ppe_by_class = {}
    for idx, ppe in enumerate(ppe_items):
        cls = ppe['class_name']
        if cls not in ppe_by_class:
            ppe_by_class[cls] = []
        ppe_by_class[cls].append((idx, ppe))
        
    for cls, class_ppes in ppe_by_class.items():
        if not persons or not class_ppes:
            for idx, ppe in class_ppes:
                unassigned_ppe.append(ppe)
            continue
            
        n_persons = len(persons)
        n_ppes = len(class_ppes)
        
        score_matrix = np.zeros((n_persons, n_ppes))
        
        for i, person in enumerate(persons):
            for j, (ppe_idx, ppe) in enumerate(class_ppes):
                score = calculate_association_score(person['box'], ppe)
                score_matrix[i, j] = score
                
        cost_matrix = 1.0 - score_matrix  # Hungarian minimizes cost
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        assigned_ppe_cols = set()
        
        for r, c in zip(row_ind, col_ind):
            score = score_matrix[r, c]
            
            if score >= Config.MIN_ASSOCIATION_SCORE:
                # Check ambiguity: are two workers near-equal in score for this PPE?
                col_scores = sorted(score_matrix[:, c], reverse=True)
                
                is_ambiguous = False
                if len(col_scores) > 1:
                    if (col_scores[0] - col_scores[1]) < Config.AMBIGUITY_MARGIN and col_scores[1] >= Config.MIN_ASSOCIATION_SCORE:
                        is_ambiguous = True
                        
                ppe_item = class_ppes[c][1]
                ppe_item['association_score'] = float(score)
                
                if is_ambiguous:
                    ambiguous_assignments[r].append(ppe_item)
                else:
                    assignments[r].append(ppe_item)
                    
                assigned_ppe_cols.add(c)
                
        # PPEs below threshold remain unassigned (do NOT force-assign)
        for j, (ppe_idx, ppe) in enumerate(class_ppes):
            if j not in assigned_ppe_cols:
                unassigned_ppe.append(ppe)
                
    return assignments, ambiguous_assignments, unassigned_ppe
