from .matching import match_ppe_to_persons
from .config import Config

class TemporalWorker:
    """
    Maintains PPE state for a worker across frames for video processing.
    """
    def __init__(self, worker_id, max_history=Config.TEMPORAL_WINDOW_SIZE):
        self.worker_id = worker_id
        self.history = []
        self.max_history = max_history
        
    def add_observation(self, observation):
        self.history.append(observation)
        if len(self.history) > self.max_history:
            self.history.pop(0)
            
    def get_aggregated_status(self):
        """Aggregate statuses over the temporal window."""
        if not self.history:
            return None
            
        # Start with the latest observation base
        latest = self.history[-1].copy()
        
        # For each required PPE, find the most common status in the window
        for req_ppe in Config.REQUIRED_PPE.keys():
            statuses = [obs['ppe_status'][req_ppe]['status'] for obs in self.history if req_ppe in obs['ppe_status']]
            if not statuses:
                continue
                
            # Count occurrences
            counts = {'PASS': 0, 'FAIL': 0, 'AMBIGUOUS': 0, 'NOT_DETECTED': 0}
            for s in statuses:
                counts[s] = counts.get(s, 0) + 1
                
            total = len(statuses)
            
            # If PASS or FAIL hits threshold, use it to avoid flickering NOT_DETECTED
            if counts['PASS'] / total >= Config.TEMPORAL_PASS_THRESHOLD:
                latest['ppe_status'][req_ppe]['status'] = 'PASS'
            elif counts['FAIL'] / total >= Config.TEMPORAL_PASS_THRESHOLD:
                latest['ppe_status'][req_ppe]['status'] = 'FAIL'
            elif counts['AMBIGUOUS'] > 0:
                # Ambiguity in window triggers review
                latest['ppe_status'][req_ppe]['status'] = 'AMBIGUOUS'
            else:
                latest['ppe_status'][req_ppe]['status'] = 'NOT_DETECTED'
                
        # Re-calculate safety score and compliance for the aggregated status
        latest = calculate_worker_metrics(latest)
        return latest

def calculate_worker_metrics(person_data):
    """Calculates score, compliance, and risk for a worker's PPE status."""
    score = 0.0
    missing = []
    ambiguous_list = []
    is_compliant = True
    
    for ppe, data in person_data['ppe_status'].items():
        weight = Config.SAFETY_WEIGHTS.get(ppe, 0)
        status = data['status']
        
        if status == 'PASS':
            score += weight
        elif status == 'AMBIGUOUS':
            ambiguous_list.append(ppe)
            is_compliant = False
        elif status == 'FAIL':
            missing.append(ppe)
            is_compliant = False
        else: # NOT_DETECTED
            is_compliant = False
            
    score = min(100.0, round(score, 1))
    
    risk_level = "CRITICAL"
    for level, threshold in Config.RISK_THRESHOLDS.items():
        if score >= threshold:
            risk_level = level
            break
            
    person_data['safety_score'] = score
    person_data['is_compliant'] = is_compliant
    person_data['risk_level'] = risk_level
    person_data['missing'] = missing
    person_data['ambiguous'] = ambiguous_list
    
    return person_data

def associate_ppe_to_persons(persons, ppe_items):
    """
    Associates PPE items to persons using the multi-stage matching pipeline.
    Calculates compliance, safety score, and risk level for each worker.
    """
    results = []
    
    # Run the matching algorithm
    assignments, ambiguous_assignments, unassigned_ppe = match_ppe_to_persons(persons, ppe_items)
    
    # Pre-process negative and positive mappings
    # PPE classes like "Hardhat" vs "NO-Hardhat"
    
    for i, person in enumerate(persons):
        person_box = person['box']
        assigned = assignments.get(i, [])
        ambiguous = ambiguous_assignments.get(i, [])
        
        # Track status per required PPE class
        ppe_status = {}
        for req_ppe, is_req in Config.REQUIRED_PPE.items():
            if not is_req:
                continue
            ppe_status[req_ppe] = {'status': 'NOT_DETECTED', 'confidence': 0.0, 'association_score': 0.0}
            
        # Process confident assignments
        for ppe in assigned:
            cls = ppe['class_name']
            
            # Is it a positive required class?
            if cls in ppe_status:
                ppe_status[cls] = {
                    'status': 'PASS', 
                    'confidence': float(ppe['conf']),
                    'association_score': float(ppe.get('association_score', 0.0))
                }
            else:
                # Is it a negative class for a required PPE?
                for req_ppe, neg_cls in Config.NEGATIVE_CLASSES.items():
                    if cls == neg_cls and req_ppe in ppe_status:
                        # If it was already PASS, we have a conflict! Mark ambiguous.
                        if ppe_status[req_ppe]['status'] == 'PASS':
                            ppe_status[req_ppe]['status'] = 'AMBIGUOUS'
                        else:
                            ppe_status[req_ppe] = {
                                'status': 'FAIL',
                                'confidence': float(ppe['conf']),
                                'association_score': float(ppe.get('association_score', 0.0))
                            }
                
        # Process ambiguous assignments
        for ppe in ambiguous:
            cls = ppe['class_name']
            if cls in ppe_status:
                # Only overwrite if it wasn't a clean PASS/FAIL already, or if we want to flag the uncertainty
                if ppe_status[cls]['status'] not in ['PASS', 'FAIL']:
                    ppe_status[cls] = {
                        'status': 'AMBIGUOUS', 
                        'confidence': float(ppe['conf']),
                        'association_score': float(ppe.get('association_score', 0.0))
                    }
            else:
                for req_ppe, neg_cls in Config.NEGATIVE_CLASSES.items():
                    if cls == neg_cls and req_ppe in ppe_status:
                        if ppe_status[req_ppe]['status'] not in ['PASS', 'FAIL']:
                            ppe_status[req_ppe] = {
                                'status': 'AMBIGUOUS',
                                'confidence': float(ppe['conf']),
                                'association_score': float(ppe.get('association_score', 0.0))
                            }
                
        worker_data = {
            'worker_id': i + 1,
            'box': person_box,
            'conf': float(person['conf']),
            'ppe_status': ppe_status,
            'assigned_ppe': assigned,
            'ambiguous_ppe': ambiguous
        }
        
        # Calculate scores and compliance
        worker_data = calculate_worker_metrics(worker_data)
        results.append(worker_data)
        
    return results, unassigned_ppe
