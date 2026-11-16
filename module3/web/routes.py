"""
module3/web/routes.py

Flask Blueprint routes for Module 3 (Deepfake & Synthetic Media Detection).
Provides:
- GET /: Upload interface, privacy statement, scope banner, recent history.
- POST /analyze: In-memory image processing, zero raw byte retention, calibrated inference,
  256px thumbnail & occlusion sensitivity heatmap persistence.
- GET /results/<id>: Full forensic results with calibrated probability gauge,
  sensitivity map overlay, and collapsible reading guide.
- GET /export/<id>: Complete JSON dossier export.
- GET /report/<id>: Formal forensic PDF report export via ReportLab.
- POST /delete/<id>: Record deletion with ownership check and CSRF.
- GET /thumbnail/<id>, GET /heatmap/<id>: Authenticated blob access.
"""

import os
import io
import json
import base64
import hashlib
import threading
import logging
from pathlib import Path
from typing import Optional

from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    jsonify,
    Response,
    send_file,
    abort,
    current_app,
)
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename
from PIL import Image, ImageOps

from database import (
    create_deepfake_analysis,
    get_deepfake_analysis_by_id,
    list_deepfake_analyses_by_user,
    delete_deepfake_analysis,
)
from module3.inference import predict as run_inference
from module3.face_extraction import get_crop_geometry
from module3.policy import MANDATORY_SCOPE_TEXT
from .pdf_report import generate_deepfake_pdf_report

logger = logging.getLogger(__name__)

deepfake_bp = Blueprint('deepfake_detection', __name__, url_prefix='/deepfake-detection')

ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MODEL_VERSION = "Step 5 aug model (harm128, C=0.01) + Step 8 Platt calibrator"
PROTOCOL_HASH = "861e9e73f9d33660e6bd8c745943a2dd96006b3ee4dd6e2a3acf4719c4cd6751"

# Decompression bomb defense: cap PIL pixels to 50 megapixels
Image.MAX_IMAGE_PIXELS = 50_000_000

# Thread lock to serialize forward passes across concurrent requests
_INFERENCE_LOCK = threading.Lock()


def is_allowed_file(filename: str) -> bool:
    """Validates file extension."""
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXTENSIONS


def validate_image_magic_bytes(raw_bytes: bytes) -> bool:
    """Verifies image file signature (magic bytes) to defeat renamed binaries."""
    if len(raw_bytes) < 12:
        return False
    # JPEG magic bytes: FF D8 FF
    if raw_bytes.startswith(b'\xff\xd8\xff'):
        return True
    # PNG magic bytes: \x89PNG\r\n\x1a\n
    if raw_bytes.startswith(b'\x89PNG\r\n\x1a\n'):
        return True
    # WEBP magic bytes: RIFF....WEBP
    if raw_bytes.startswith(b'RIFF') and raw_bytes[8:12] == b'WEBP':
        return True
    return False


@deepfake_bp.route('/', methods=['GET'])
@deepfake_bp.route('', methods=['GET'])
@login_required
def upload():
    """Renders the Deepfake & Synthetic Media upload page with user analysis history."""
    past_analyses = list_deepfake_analyses_by_user(current_user.id)
    return render_template('deepfake/upload.html', past_analyses=past_analyses)


@deepfake_bp.route('/analyze', methods=['POST'])
@login_required
def analyze():
    """
    POST route accepting uploaded image files.
    Enforces size limit (10MB), magic byte validation, decompression bomb defense,
    and runs production inference pipeline with zero raw byte retention.
    """
    if 'image_file' not in request.files:
        flash("No image file provided in upload request.", "error")
        return redirect(url_for('deepfake_detection.upload'))

    file = request.files['image_file']
    if not file or file.filename == '':
        flash("Please select an image file to analyze.", "error")
        return redirect(url_for('deepfake_detection.upload'))

    raw_filename = file.filename
    clean_filename = secure_filename(raw_filename) or "uploaded_image.jpg"

    if not is_allowed_file(clean_filename):
        flash("Invalid file extension. Only JPG, PNG, and WEBP formats are supported.", "error")
        return redirect(url_for('deepfake_detection.upload'))

    # Read bytes in memory - ZERO RAW BYTES WRITTEN TO DISK
    raw_bytes = file.read()
    if len(raw_bytes) == 0:
        flash("Uploaded file is empty.", "error")
        return redirect(url_for('deepfake_detection.upload'))

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        flash(f"File size exceeds the 10MB maximum limit ({len(raw_bytes)/(1024*1024):.1f}MB).", "error")
        return redirect(url_for('deepfake_detection.upload'))

    # Magic byte verification
    if not validate_image_magic_bytes(raw_bytes):
        flash("Invalid image file signature. File header does not match valid JPEG, PNG, or WEBP.", "error")
        return redirect(url_for('deepfake_detection.upload'))

    # Decompression bomb and corrupt image defense
    try:
        img_check = Image.open(io.BytesIO(raw_bytes))
        img_check.verify()  # Fast structural verification
        # Re-open after verify() closes the handle
        img_pil = Image.open(io.BytesIO(raw_bytes))
        img_pil = ImageOps.exif_transpose(img_pil)
        img_rgb = img_pil.convert("RGB")
    except Image.DecompressionBombError:
        flash("Upload rejected: image dimensions exceed decompression safety limits.", "error")
        return redirect(url_for('deepfake_detection.upload'))
    except Exception as e:
        logger.warning(f"Image decode failed: {e}")
        flash("Image decoding failed. Please upload a valid image file.", "error")
        return redirect(url_for('deepfake_detection.upload'))

    # Compute SHA-256
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    # Execute production inference under thread lock
    try:
        with _INFERENCE_LOCK:
            # Pass full raw_bytes so provenance can inspect container chunks/metadata while face detector inspects pixels
            res = run_inference(
                image_input=raw_bytes,
                generate_heatmap=True,
                heatmap_dir=None,
            )
    except Exception as e:
        logger.error(f"Inference error on deepfake detection: {e}", exc_info=True)
        flash("An unexpected error occurred during neural inference. Please try again.", "error")
        return redirect(url_for('deepfake_detection.upload'))

    # Extract 256px face thumbnail if face is present
    thumbnail_bytes: Optional[bytes] = None
    if res.get("status") == "ok" and res.get("face_box"):
        try:
            bx, by, bw, bh = res["face_box"]
            _, x1, y1, x2, y2 = get_crop_geometry(bx, by, bw, bh)
            face_crop = img_rgb.crop((x1, y1, x2, y2)).resize((256, 256), Image.Resampling.BICUBIC)
            t_buf = io.BytesIO()
            face_crop.save(t_buf, format="PNG")
            thumbnail_bytes = t_buf.getvalue()
        except Exception as e:
            logger.warning(f"Thumbnail generation failed: {e}")
            thumbnail_bytes = None

    # Retrieve heatmap bytes and clean up any transient file
    heatmap_bytes: Optional[bytes] = None
    h_path = res.get("heatmap_path")
    if h_path and os.path.isfile(h_path):
        try:
            with open(h_path, "rb") as f:
                heatmap_bytes = f.read()
            os.remove(h_path)
        except Exception as e:
            logger.warning(f"Error reading/removing heatmap temp file: {e}")

    # Persist analysis to database
    try:
        analysis_id = create_deepfake_analysis(
            user_id=current_user.id,
            filename=clean_filename,
            sha256=file_sha256,
            verdict=str(res.get("verdict", "REJECTED")),
            calibrated_probability=res.get("calibrated_probability"),
            raw_score=res.get("raw_probability"),
            thresholds_json=json.dumps(res.get("thresholds", {})),
            reject_reason=res.get("reject_reason"),
            per_face_json=json.dumps(res.get("per_face_results", []), default=str),
            quality_json=json.dumps({"quality_notice": res.get("quality_notice")}),
            thumbnail_png=thumbnail_bytes,
            heatmap_png=heatmap_bytes,
            model_version=MODEL_VERSION,
            protocol_hash=PROTOCOL_HASH,
            scope_text=res.get("scope_text", MANDATORY_SCOPE_TEXT),
            channel_results_json=json.dumps(res.get("channels", {})),
            provenance_json=json.dumps(res.get("provenance", {})),
            overall_verdict=str(res.get("overall_verdict", res.get("verdict", "REJECTED"))),
        )
    except Exception as e:
        logger.error(f"Failed to persist deepfake analysis record: {e}", exc_info=True)
        flash("Failed to persist forensic record. Please try again.", "error")
        return redirect(url_for('deepfake_detection.upload'))

    flash("Deepfake forensic analysis completed successfully.", "success")
    return redirect(url_for('deepfake_detection.results', analysis_id=analysis_id))


@deepfake_bp.route('/results/<int:analysis_id>', methods=['GET'])
@login_required
def results(analysis_id: int):
    """Renders the comprehensive forensic report for a given analysis record."""
    record = get_deepfake_analysis_by_id(analysis_id)
    if not record or int(record['user_id']) != int(current_user.id):
        abort(404)

    # Parse JSON fields
    thresholds = {}
    if record.get('thresholds_json'):
        try:
            thresholds = json.loads(record['thresholds_json'])
        except Exception:
            thresholds = {}

    quality_info = {}
    if record.get('quality_json'):
        try:
            quality_info = json.loads(record['quality_json'])
        except Exception:
            quality_info = {}

    per_face_results = []
    if record.get('per_face_json'):
        try:
            per_face_results = json.loads(record['per_face_json'])
        except Exception:
            per_face_results = []

    # Encode blobs to Base64 for inline HTML rendering
    thumbnail_b64 = None
    if record.get('thumbnail_png'):
        thumbnail_b64 = base64.b64encode(record['thumbnail_png']).decode('ascii')

    heatmap_b64 = None
    if record.get('heatmap_png'):
        heatmap_b64 = base64.b64encode(record['heatmap_png']).decode('ascii')

    # Parse channel results and provenance
    channels = {}
    if record.get('channel_results_json'):
        try:
            channels = json.loads(record['channel_results_json'])
        except Exception:
            channels = {}

    provenance = {}
    if record.get('provenance_json'):
        try:
            provenance = json.loads(record['provenance_json'])
        except Exception:
            provenance = {}

    overall_verdict = record.get('overall_verdict') or record.get('verdict') or 'REJECTED'

    return render_template(
        'deepfake/results.html',
        record=record,
        thresholds=thresholds,
        quality_info=quality_info,
        per_face_results=per_face_results,
        thumbnail_b64=thumbnail_b64,
        heatmap_b64=heatmap_b64,
        channels=channels,
        provenance=provenance,
        overall_verdict=overall_verdict,
    )


@deepfake_bp.route('/export/<int:analysis_id>', methods=['GET'])
@login_required
def export_json(analysis_id: int):
    """Exports full analysis payload and audit trail as JSON."""
    record = get_deepfake_analysis_by_id(analysis_id)
    if not record or int(record['user_id']) != int(current_user.id):
        abort(404)

    thresholds = {}
    if record.get('thresholds_json'):
        try:
            thresholds = json.loads(record['thresholds_json'])
        except Exception:
            thresholds = {}

    quality_info = {}
    if record.get('quality_json'):
        try:
            quality_info = json.loads(record['quality_json'])
        except Exception:
            quality_info = {}

    per_face_results = []
    if record.get('per_face_json'):
        try:
            per_face_results = json.loads(record['per_face_json'])
        except Exception:
            per_face_results = []

    overall_v = record.get("overall_verdict") or record.get("verdict")
    not_flagged_disclaimer = None
    if "NOT FLAGGED" in str(overall_v):
        not_flagged_disclaimer = (
            "No channel flagged this image. This is not proof that it is authentic: modern generators, stripped metadata, screenshots and compressed copies can pass. "
            "The face detector is validated only for StyleGAN-family images; a low score on an image from a modern generator is weak evidence."
        )

    channels_dict = json.loads(record["channel_results_json"]) if record.get("channel_results_json") else {}
    if "provenance" in channels_dict:
        if channels_dict["provenance"].get("status") in ("NOT FLAGGED", "NO PROVENANCE FOUND", None, ""):
            channels_dict["provenance"]["status"] = "NO PROVENANCE FOUND"
    exp_notice = (
        record.get("experimental_notice") or
        channels_dict.get("stylegan_detector", {}).get("experimental_notice") or
        channels_dict.get("face_detector", {}).get("experimental_notice")
    )
    if not exp_notice and "Generalized" in str(channels_dict.get("face_detector", {}).get("name", "")):
        exp_notice = "EXPERIMENTAL - NOT VALIDATED: This model mode failed non-visual shortcut audits and is not validated for forensic casework."

    payload = {
        "analysis_id": record["id"],
        "filename": record["filename"],
        "sha256": record["sha256"],
        "created_at": record["created_at"],
        "verdict": record["verdict"],
        "calibrated_probability": record["calibrated_probability"],
        "raw_score": record["raw_score"],
        "reject_reason": record["reject_reason"],
        "thresholds": thresholds,
        "quality_metrics": quality_info,
        "per_face_results": per_face_results,
        "model_version": record["model_version"],
        "protocol_hash": record["protocol_hash"],
        "scope_text": record["scope_text"],
        "overall_verdict": overall_v,
        "channels": channels_dict,
        "provenance": json.loads(record["provenance_json"]) if record.get("provenance_json") else {},
        "not_flagged_disclaimer": not_flagged_disclaimer,
        "experimental_notice": exp_notice,
    }

    response_json = json.dumps(payload, indent=2, default=str)
    return Response(
        response_json,
        mimetype="application/json",
        headers={"Content-Disposition": f'attachment; filename="deepfake_analysis_{analysis_id}.json"'}
    )


@deepfake_bp.route('/report/<int:analysis_id>', methods=['GET'])
@login_required
def export_pdf(analysis_id: int):
    """Generates and serves a formal forensic PDF dossier."""
    record = get_deepfake_analysis_by_id(analysis_id)
    if not record or int(record['user_id']) != int(current_user.id):
        abort(404)

    pdf_buffer = io.BytesIO()
    try:
        generate_deepfake_pdf_report(record, pdf_buffer)
        pdf_buffer.seek(0)
        return send_file(
            pdf_buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"Forenix_Deepfake_Report_{analysis_id}.pdf"
        )
    except Exception as e:
        logger.error(f"PDF generation failed: {e}", exc_info=True)
        flash("Failed to generate forensic PDF report. Please try again.", "error")
        return redirect(url_for('deepfake_detection.results', analysis_id=analysis_id))


@deepfake_bp.route('/delete/<int:analysis_id>', methods=['POST'])
@login_required
def delete(analysis_id: int):
    """Deletes an analysis record owned by the authenticated user."""
    record = get_deepfake_analysis_by_id(analysis_id)
    if not record or int(record['user_id']) != int(current_user.id):
        abort(404)

    deleted = delete_deepfake_analysis(analysis_id, current_user.id)
    if deleted:
        flash("Analysis record deleted successfully.", "success")
    else:
        flash("Record could not be deleted.", "error")

    return redirect(url_for('deepfake_detection.upload'))


@deepfake_bp.route('/thumbnail/<int:analysis_id>', methods=['GET'])
@login_required
def thumbnail(analysis_id: int):
    """Returns the 256px face crop thumbnail PNG."""
    record = get_deepfake_analysis_by_id(analysis_id)
    if not record or int(record['user_id']) != int(current_user.id):
        abort(404)

    if not record.get('thumbnail_png'):
        abort(404)

    return send_file(io.BytesIO(record['thumbnail_png']), mimetype="image/png")


@deepfake_bp.route('/heatmap/<int:analysis_id>', methods=['GET'])
@login_required
def heatmap(analysis_id: int):
    """Returns the occlusion sensitivity heatmap overlay PNG."""
    record = get_deepfake_analysis_by_id(analysis_id)
    if not record or int(record['user_id']) != int(current_user.id):
        abort(404)

    if not record.get('heatmap_png'):
        abort(404)

    return send_file(io.BytesIO(record['heatmap_png']), mimetype="image/png")
