import os
import uuid
from functools import wraps
from flask import (Flask, render_template, request, redirect, url_for,
                   send_file, flash, jsonify, Response, session, abort)
from werkzeug.utils import secure_filename
from werkzeug.security import check_password_hash

from utils.database import (init_db, insert_inspection, get_all_inspections,
                             get_inspection_by_id, delete_inspection, get_statistics,
                             get_user_by_username, get_user_by_id)
from utils.detector import (process_image, draw_compliance_boxes, get_model_info,
                             process_video, generate_live_frames)
from utils.compliance import associate_ppe_to_persons
from utils.report import generate_csv_report, generate_pdf_report, generate_excel_report
from utils.image_quality import check_image_quality
from utils.webhook import trigger_inspection_alerts

# ============================================================
# App Setup
# ============================================================

app = Flask(__name__)

# Secret key: prefer environment variable for production, safe fallback for dev
app.secret_key = os.environ.get('SECRET_KEY', 'ppe-auditor-dev-secret-change-in-prod-2026')
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER  = os.path.join(BASE_DIR, 'uploads')
OUTPUT_FOLDER  = os.path.join(BASE_DIR, 'outputs')
REPORTS_FOLDER = os.path.join(BASE_DIR, 'reports')
DATABASE_FOLDER= os.path.join(BASE_DIR, 'database')

app.config['UPLOAD_FOLDER']       = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER']       = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH']  = 500 * 1024 * 1024  # 500 MB

for d in (UPLOAD_FOLDER, OUTPUT_FOLDER, REPORTS_FOLDER, DATABASE_FOLDER):
    os.makedirs(d, exist_ok=True)

ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}


def allowed_image(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS


def allowed_video(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS


# Initialize database (creates tables, seeds default user)
init_db()


# ============================================================
# Authentication Decorators
# ============================================================

def login_required(f):
    """Redirect to /login if user is not authenticated."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get('user_id'):
            flash('Please log in to access this page.')
            return redirect(url_for('login', next=request.path))
        return f(*args, **kwargs)
    return decorated


def get_current_user_id():
    """Returns the currently logged-in user's ID, or None."""
    return session.get('user_id')


# ============================================================
# Authentication Routes
# ============================================================

@app.route('/login', methods=['GET', 'POST'])
def login():
    # Already logged in — redirect to home
    if session.get('user_id'):
        return redirect(url_for('index'))

    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        if not username or not password:
            error = 'Username and password are required.'
        else:
            user = get_user_by_username(username)
            if user and check_password_hash(user['password_hash'], password):
                # Valid credentials — create session
                session.clear()
                session['user_id']  = user['id']
                session['username'] = user['username']
                session.permanent = False  # Session expires on browser close

                next_url = request.args.get('next') or url_for('index')
                return redirect(next_url)
            else:
                error = 'Invalid username or password. Please try again.'

    return render_template('login.html', error=error)


@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    flash('You have been logged out successfully.')
    return redirect(url_for('login'))


# ============================================================
# Main Pages
# ============================================================

@app.route('/')
@login_required
def index():
    return render_template('index.html')


@app.route('/dashboard')
@login_required
def dashboard():
    stats = get_statistics(user_id=get_current_user_id())
    return render_template('dashboard.html', stats=stats)


# ============================================================
# Image Inspection
# ============================================================

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part in the request.')
            return redirect(request.url)

        file = request.files['file']
        if file.filename == '':
            flash('No file selected.')
            return redirect(request.url)

        if file and allowed_image(file.filename):
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4().hex[:8]}_{filename}"
            upload_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(upload_path)
            return redirect(url_for('detect', filename=unique_filename))
        else:
            flash('Invalid file type. Only JPG, JPEG, PNG are accepted.')
            return redirect(request.url)

    return render_template('upload.html')


@app.route('/detect/<filename>')
@login_required
def detect(filename):
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    output_filename = f"res_{filename}"
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

    if not os.path.exists(upload_path):
        flash('File not found.')
        return redirect(url_for('upload'))

    try:
        # Image quality pre-check
        quality_warnings = check_image_quality(upload_path).get('warnings', [])

        # Run YOLO inference
        persons, ppe_items, metadata = process_image(upload_path, output_path)

        # Associate PPE to workers
        compliance_results, unassigned_ppe = associate_ppe_to_persons(persons, ppe_items)

        # Draw annotated image
        draw_compliance_boxes(upload_path, output_path, compliance_results, unassigned_ppe, draw_associations=True)

        # Compute summary statistics
        total_persons       = len(compliance_results)
        compliant_workers   = sum(1 for p in compliance_results if p['is_compliant'])
        non_compliant       = total_persons - compliant_workers
        compliance_pct      = round(compliant_workers / total_persons * 100, 1) if total_persons > 0 else 0.0
        avg_score           = round(sum(p['safety_score'] for p in compliance_results) / total_persons, 1) if total_persons > 0 else 0.0
        high_risk           = sum(1 for p in compliance_results if p['risk_level'] == 'HIGH')
        critical_risk       = sum(1 for p in compliance_results if p['risk_level'] == 'CRITICAL')
        ambiguous           = sum(1 for p in compliance_results if p.get('ambiguous'))

        user_id = get_current_user_id()
        inspection_id = insert_inspection(
            image_name=filename,
            total_persons=total_persons,
            compliant_workers=compliant_workers,
            non_compliant_workers=non_compliant,
            compliance_percentage=compliance_pct,
            result_image_path=f"/outputs/{output_filename}",
            model_name=metadata['model_name'],
            inference_time_ms=metadata['inference_time_ms'],
            total_ppe_detections=metadata['total_ppe_detections'],
            average_safety_score=avg_score,
            high_risk_workers=high_risk,
            critical_risk_workers=critical_risk,
            ambiguous_associations=ambiguous,
            detailed_results=compliance_results,
            inspection_type='image',
            user_id=user_id,
        )

        # Webhook alerts (async, non-blocking)
        trigger_inspection_alerts(inspection_id, compliance_results, is_video=False)

        return render_template('result.html',
                               inspection_id=inspection_id,
                               filename=filename,
                               output_filename=output_filename,
                               total_persons=total_persons,
                               compliant=compliant_workers,
                               non_compliant=non_compliant,
                               manual_review=non_compliant,
                               compliance_percentage=compliance_pct,
                               average_safety_score=avg_score,
                               inference_time_ms=metadata['inference_time_ms'],
                               quality_warnings=quality_warnings,
                               results=compliance_results)

    except Exception as e:
        import traceback
        traceback.print_exc()
        flash(f'Error processing image: {str(e)}')
        return redirect(url_for('upload'))


# ============================================================
# Video Inspection
# ============================================================

@app.route('/upload-video', methods=['GET', 'POST'])
@login_required
def upload_video():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part.')
            return redirect(request.url)

        file = request.files['file']
        if file.filename == '':
            flash('No file selected.')
            return redirect(request.url)

        if file and allowed_video(file.filename):
            ext = file.filename.rsplit('.', 1)[1].lower()
            unique_filename = f"{uuid.uuid4().hex}.{ext}"
            upload_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(upload_path)
            return redirect(url_for('detect_video', filename=unique_filename))
        else:
            flash('Invalid video type. Supported: MP4, AVI, MOV, MKV, WEBM.')
            return redirect(request.url)

    return render_template('upload_video.html')


@app.route('/detect-video/<filename>')
@login_required
def detect_video(filename):
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    output_filename = f"res_{filename}"
    if not output_filename.lower().endswith('.mp4'):
        output_filename = output_filename.rsplit('.', 1)[0] + '.mp4'
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

    if not os.path.exists(upload_path):
        flash('Video file not found.')
        return redirect(url_for('upload_video'))

    try:
        worker_summaries, metadata = process_video(upload_path, output_path)

        total_workers     = len(worker_summaries)
        compliant_workers = sum(1 for w in worker_summaries if w.get('is_compliant'))
        non_compliant     = total_workers - compliant_workers
        compliance_pct    = round(compliant_workers / total_workers * 100, 1) if total_workers > 0 else 0.0
        avg_score         = round(sum(w.get('safety_score', 0) for w in worker_summaries) / total_workers, 1) if total_workers > 0 else 0.0
        high_risk         = sum(1 for w in worker_summaries if w.get('risk_level') == 'HIGH')
        critical_risk     = sum(1 for w in worker_summaries if w.get('risk_level') == 'CRITICAL')
        ambiguous         = sum(1 for w in worker_summaries if w.get('ambiguous'))

        user_id = get_current_user_id()
        inspection_id = insert_inspection(
            image_name=filename,
            total_persons=total_workers,
            compliant_workers=compliant_workers,
            non_compliant_workers=non_compliant,
            compliance_percentage=compliance_pct,
            result_image_path=f"/outputs/{output_filename}",
            model_name=metadata['model_name'],
            inference_time_ms=metadata.get('video_processing_time_ms', 0),
            total_ppe_detections=metadata.get('total_ppe_detections', 0),
            average_safety_score=avg_score,
            high_risk_workers=high_risk,
            critical_risk_workers=critical_risk,
            ambiguous_associations=ambiguous,
            detailed_results=worker_summaries,
            inspection_type='video',
            video_filename=filename,
            output_video_filename=output_filename,
            total_frames=metadata.get('total_frames', 0),
            processed_frames=metadata.get('processed_frames', 0),
            tracked_workers=metadata.get('tracked_workers', 0),
            video_processing_time_ms=metadata.get('video_processing_time_ms', 0),
            user_id=user_id,
        )

        trigger_inspection_alerts(inspection_id, worker_summaries, is_video=True)

        return render_template('result_video.html',
                               inspection_id=inspection_id,
                               filename=filename,
                               output_filename=output_filename,
                               total_workers=total_workers,
                               compliant=compliant_workers,
                               non_compliant=non_compliant,
                               compliance_percentage=compliance_pct,
                               average_safety_score=avg_score,
                               total_frames=metadata.get('total_frames', 0),
                               processed_frames=metadata.get('processed_frames', 0),
                               skipped_frames=metadata.get('skipped_frames', 0),
                               avg_fps=metadata.get('avg_fps', 0),
                               processing_time_ms=metadata.get('video_processing_time_ms', 0),
                               worker_summaries=worker_summaries)

    except Exception as e:
        import traceback
        traceback.print_exc()
        flash(f'Error processing video: {str(e)}')
        return redirect(url_for('upload_video'))


# ============================================================
# Live Stream
# ============================================================

@app.route('/live')
@login_required
def live_stream():
    return render_template('live.html')


@app.route('/video_feed')
@login_required
def video_feed():
    rtsp_url = os.environ.get('RTSP_URL', None)
    return Response(generate_live_frames(rtsp_url),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ============================================================
# History, Analytics, Delete
# ============================================================

@app.route('/history')
@login_required
def history():
    user_id = get_current_user_id()
    inspections = get_all_inspections(user_id=user_id)
    return render_template('history.html', inspections=inspections)


@app.route('/analytics')
@login_required
def analytics():
    user_id = get_current_user_id()
    stats = get_statistics(user_id=user_id)
    return render_template('analytics.html', stats=stats)


@app.route('/delete/<int:id>', methods=['POST'])
@login_required
def delete(id):
    user_id = get_current_user_id()
    deleted = delete_inspection(id, user_id=user_id)
    if deleted:
        flash('Inspection record deleted successfully.')
    else:
        flash('Could not delete that record.')
    return redirect(url_for('history'))


# ============================================================
# Reports
# ============================================================

@app.route('/report/csv')
@login_required
def download_csv():
    user_id = get_current_user_id()
    csv_path = generate_csv_report(user_id=user_id)
    return send_file(csv_path, as_attachment=True, download_name='inspections_report.csv')


@app.route('/report/pdf')
@app.route('/report/pdf/<int:id>')
@login_required
def download_pdf(id=None):
    user_id = get_current_user_id()
    if id:
        # Verify ownership
        record = get_inspection_by_id(id, user_id=user_id)
        if not record:
            abort(403)
    pdf_path = generate_pdf_report(id)
    if pdf_path and os.path.exists(pdf_path):
        name = f"inspection_{id}_report.pdf" if id else "summary_report.pdf"
        return send_file(pdf_path, as_attachment=True, download_name=name)
    flash('Report generation failed or record not found.')
    return redirect(url_for('history'))


@app.route('/report/excel')
@login_required
def download_excel():
    user_id = get_current_user_id()
    excel_path = generate_excel_report(user_id=user_id)
    if excel_path and os.path.exists(excel_path):
        return send_file(excel_path, as_attachment=True, download_name='inspections_report.xlsx')
    flash('Excel report generation failed (openpyxl may not be installed).')
    return redirect(url_for('history'))


# ============================================================
# API Endpoints
# ============================================================

@app.route('/api/analyze', methods=['POST'])
@login_required
def api_analyze():
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "No file part"}), 400

    file = request.files['file']
    if file.filename == '' or not allowed_image(file.filename):
        return jsonify({"success": False, "error": "Invalid file. Only JPG, JPEG, PNG accepted."}), 400

    filename = secure_filename(file.filename)
    unique_filename = f"api_{uuid.uuid4().hex[:8]}_{filename}"
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
    output_filename = f"res_{unique_filename}"
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
    file.save(upload_path)

    try:
        quality = check_image_quality(upload_path)
        persons, ppe_items, metadata = process_image(upload_path, output_path)
        compliance_results, unassigned_ppe = associate_ppe_to_persons(persons, ppe_items)
        draw_compliance_boxes(upload_path, output_path, compliance_results, unassigned_ppe)

        total_persons     = len(compliance_results)
        compliant_workers = sum(1 for p in compliance_results if p['is_compliant'])
        avg_score         = sum(p['safety_score'] for p in compliance_results) / total_persons if total_persons > 0 else 0.0

        return jsonify({
            "success": True,
            "model": metadata['model_name'],
            "inference_time_ms": metadata['inference_time_ms'],
            "image_quality": quality,
            "summary": {
                "total_workers": total_persons,
                "compliant_workers": compliant_workers,
                "non_compliant_workers": total_persons - compliant_workers,
                "compliance_percentage": round(compliant_workers / total_persons * 100, 1) if total_persons > 0 else 0,
                "average_safety_score": round(avg_score, 1),
                "high_risk_workers": sum(1 for p in compliance_results if p['risk_level'] == 'HIGH'),
                "critical_risk_workers": sum(1 for p in compliance_results if p['risk_level'] == 'CRITICAL'),
            },
            "workers": compliance_results,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/analyze-video', methods=['POST'])
@login_required
def api_analyze_video():
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "No file part"}), 400

    file = request.files['file']
    if file.filename == '' or not allowed_video(file.filename):
        return jsonify({"success": False, "error": "Invalid file. Supported: mp4, avi, mov, mkv, webm"}), 400

    ext = file.filename.rsplit('.', 1)[1].lower()
    unique_filename = f"api_{uuid.uuid4().hex}.{ext}"
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
    output_filename = f"res_{uuid.uuid4().hex}.mp4"
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
    file.save(upload_path)

    try:
        worker_summaries, metadata = process_video(upload_path, output_path)
        total_workers     = len(worker_summaries)
        compliant_workers = sum(1 for w in worker_summaries if w.get('is_compliant'))
        avg_score         = sum(w.get('safety_score', 0) for w in worker_summaries) / total_workers if total_workers > 0 else 0.0

        return jsonify({
            "success": True,
            "model": metadata['model_name'],
            "video_processing_time_ms": metadata.get('video_processing_time_ms', 0),
            "total_frames": metadata.get('total_frames', 0),
            "processed_frames": metadata.get('processed_frames', 0),
            "skipped_frames": metadata.get('skipped_frames', 0),
            "avg_fps": metadata.get('avg_fps', 0),
            "tracked_workers": metadata.get('tracked_workers', 0),
            "summary": {
                "total_workers": total_workers,
                "compliant_workers": compliant_workers,
                "non_compliant_workers": total_workers - compliant_workers,
                "compliance_percentage": round(compliant_workers / total_workers * 100, 1) if total_workers > 0 else 0,
                "average_safety_score": round(avg_score, 1),
            },
            "workers": worker_summaries,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/inspection/<int:id>', methods=['GET'])
@login_required
def api_get_inspection(id):
    user_id = get_current_user_id()
    record = get_inspection_by_id(id, user_id=user_id)
    if not record:
        return jsonify({"success": False, "error": "Inspection not found or access denied"}), 404
    return jsonify({"success": True, "inspection": record})


@app.route('/api/statistics', methods=['GET'])
@login_required
def api_statistics():
    user_id = get_current_user_id()
    stats = get_statistics(user_id=user_id)
    return jsonify({"success": True, "statistics": stats})


@app.route('/model-info', methods=['GET'])
@login_required
def model_info():
    info = get_model_info()
    return jsonify(info)


# ============================================================
# Static File Serving
# ============================================================

@app.route('/outputs/<filename>')
@login_required
def serve_output(filename):
    return send_file(os.path.join(app.config['OUTPUT_FOLDER'], filename))


@app.route('/uploads/<filename>')
@login_required
def serve_upload(filename):
    return send_file(os.path.join(app.config['UPLOAD_FOLDER'], filename))


# ============================================================
# Error Handlers
# ============================================================

@app.errorhandler(403)
def forbidden(e):
    return render_template('403.html'), 403


@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404


if __name__ == '__main__':
    app.run(debug=True, port=5000)
