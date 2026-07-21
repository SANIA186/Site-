import os
import requests
import threading

# Use environment variable for webhook URL, no hardcoding
WEBHOOK_URL = os.environ.get('PPE_WEBHOOK_URL')

def send_webhook_alert(payload):
    """Sends a webhook alert safely in a background thread."""
    if not WEBHOOK_URL:
        return
        
    def _send():
        try:
            # We don't want a failure to crash the main app, so we catch all exceptions
            requests.post(WEBHOOK_URL, json=payload, timeout=5)
        except Exception as e:
            print(f"Webhook delivery failed: {str(e)}")
            
    # Send asynchronously
    thread = threading.Thread(target=_send)
    thread.daemon = True
    thread.start()

def trigger_inspection_alerts(inspection_id, compliance_results, is_video=False):
    """Parses results and triggers webhook if critical risks or non-compliance are found."""
    if not WEBHOOK_URL:
        return
        
    for person in compliance_results:
        # Check for generic non-compliance or critical risk
        is_compliant = person.get('is_compliant', False)
        risk = person.get('risk_level', '')
        missing = person.get('missing', [])
        
        if not is_compliant or risk == 'CRITICAL' or len(missing) > 1:
            payload = {
                'inspection_id': inspection_id,
                'worker_id': person.get('worker_id', 'unknown'),
                'safety_score': person.get('safety_score', 0),
                'risk_level': risk,
                'missing_ppe': missing,
                'is_video': is_video
            }
            send_webhook_alert(payload)
