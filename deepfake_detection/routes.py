"""
Routes for Forenix Deepfake Detection (Module 3).
Supports image uploads in any format (JPEG, PNG, WEBP, BMP, TIFF, JFIF, etc.),
runs face extraction, CLIP embedding, and Fourier spectral forensics, and renders
interactive investigative dossiers.
"""

import os
import json
import uuid
import logging
from pathlib import Path
from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    current_app,
    Response,
    abort
)
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename
from PIL import Image

from .analysis_engine import analyze_image_for_deepfake
from database import (
    insert_deepfake_analysis,
    get_deepfake_analysis_by_id,
    get_deepfake_analyses_by_user,
    delete_deepfake_analysis
)

logger = logging.getLogger(__name__)

deepfake_bp = Blueprint('deepfake_detection', __name__, url_prefix='/deepfake-detection')

# Supported image file extensions for upload (any format: JPEG, PNG, WEBP, BMP, TIFF, etc.)
ALLOWED_IMAGE_EXTENSIONS = {
    '.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff', '.tif', '.jfif', '.gif'
}

def is_allowed_image_file(filename: str) -> bool:
    """Checks if filename extension is an allowed image format."""
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_IMAGE_EXTENSIONS


@deepfake_bp.route('/', methods=['GET'])
@deepfake_bp.route('/upload', methods=['GET'])
@login_required
def index():
    """Renders the Deepfake Detection upload page and user's analysis history."""
    past_analyses = get_deepfake_analyses_by_user(current_user.id)
    return render_template('deepfake_upload.html', past_analyses=past_analyses)


@deepfake_bp.route('/analyze', methods=['POST'])
@login_required
def analyze():
    """
    POST route accepting image files in any format (JPEG, PNG, WEBP, BMP, TIFF, etc.).
    Runs face extraction, CLIP ViT representation, Fourier FFT spectral analysis, and ELA.
    Persists forensic dossier to SQLite and redirects to results view.
    """
    if 'image_file' not in request.files:
        flash("No image file provided in upload request.", "error")
        return redirect(url_for('deepfake_detection.index'))

    file = request.files['image_file']
    if not file or file.filename == '':
        flash("Please select an image file to analyze (JPEG, PNG, WEBP, BMP, etc.).", "error")
        return redirect(url_for('deepfake_detection.index'))

    filename = secure_filename(file.filename)
    if not filename:
        filename = f"image_{uuid.uuid4().hex[:6]}.jpg"

    if not is_allowed_image_file(filename):
        flash("Unsupported image format. Please upload JPEG, PNG, WEBP, BMP, or TIFF images.", "error")
        return redirect(url_for('deepfake_detection.index'))

    try:
        raw_bytes = file.read()
        file.seek(0)

        # Validate that bytes represent a valid image
        try:
            with Image.open(file) as test_img:
                test_img.verify()
        except Exception:
            flash("The uploaded file is corrupt or does not contain valid image data.", "error")
            return redirect(url_for('deepfake_detection.index'))

        # Reset pointer for processing
        file.seek(0)

        # Run Deepfake Forensic Pipeline
        result = analyze_image_for_deepfake(raw_bytes, filename)

        # Persist result to database
        analysis_id = insert_deepfake_analysis(
            user_id=current_user.id,
            filename=filename,
            verdict=result['verdict'],
            fake_probability=result['fake_probability'],
            face_count=result['face_count'],
            full_result_json=json.dumps(result)
        )

        flash(f"Forensic analysis complete for '{filename}'.", "success")
        return redirect(url_for('deepfake_detection.results', analysis_id=analysis_id))

    except Exception as e:
        logger.error(f"Error during deepfake analysis for {filename}: {e}", exc_info=True)
        flash(f"An error occurred during forensic image processing: {str(e)}", "error")
        return redirect(url_for('deepfake_detection.index'))


@deepfake_bp.route('/results/<int:analysis_id>', methods=['GET'])
@login_required
def results(analysis_id: int):
    """Renders the detailed deepfake forensic dossier for a specific analysis."""
    record = get_deepfake_analysis_by_id(analysis_id, user_id=current_user.id)
    if not record:
        abort(404)

    try:
        result_data = json.loads(record['full_result_json'])
    except Exception as e:
        logger.error(f"Failed to parse result JSON for analysis #{analysis_id}: {e}")
        flash("Could not decode analysis records.", "error")
        return redirect(url_for('deepfake_detection.index'))

    return render_template(
        'deepfake_results.html',
        analysis=record,
        result=result_data
    )


@deepfake_bp.route('/delete/<int:analysis_id>', methods=['POST'])
@login_required
def delete(analysis_id: int):
    """Deletes an analysis record belonging to the current user."""
    success = delete_deepfake_analysis(analysis_id, user_id=current_user.id)
    if success:
        flash("Deepfake analysis record deleted.", "success")
    else:
        flash("Record not found or unauthorized.", "error")
    return redirect(url_for('deepfake_detection.index'))


@deepfake_bp.route('/export/<int:analysis_id>', methods=['GET'])
@login_required
def export_json(analysis_id: int):
    """Exports raw forensic analysis JSON as a downloadable file."""
    record = get_deepfake_analysis_by_id(analysis_id, user_id=current_user.id)
    if not record:
        abort(404)

    safe_name = Path(record['filename']).stem
    download_filename = f"forenix_deepfake_report_{safe_name}_{analysis_id}.json"

    return Response(
        record['full_result_json'],
        mimetype="application/json",
        headers={"Content-Disposition": f"attachment;filename={download_filename}"}
    )
