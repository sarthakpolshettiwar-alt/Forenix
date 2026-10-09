"""
HTTP Routes and Controller for Forenix Module 4:
Malware Analysis & File Threat Intelligence.
Provides end-to-end investigator workflows: upload, scan progress, result dossier,
interactive history, court-ready PDF generation, and forensic JSON exports.
"""

import json
import logging
from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    Response,
    abort
)
from flask_login import login_required, current_user

from .services.intake_service import process_file_intake, IntakeException
from .database import (
    get_scan_by_id,
    get_scans_by_user,
    query_scans_by_user,
    delete_scan
)
from .services.report_service import generate_forensic_pdf, generate_forensic_json_str

logger = logging.getLogger(__name__)

module4_bp = Blueprint(
    'module4',
    __name__,
    url_prefix='/malware-analysis',
    template_folder='templates'
)


@module4_bp.route('/', methods=['GET'])
@module4_bp.route('/upload', methods=['GET'])
@login_required
def upload():
    """Renders the Module 4 upload landing page with recent scan history."""
    recent_scans = get_scans_by_user(user_id=current_user.id, limit=10)
    return render_template('module4/upload.html', recent_scans=recent_scans)


@module4_bp.route('/upload', methods=['POST'])
@login_required
def analyze():
    """Accepts suspicious file upload, validates, runs static analysis, and redirects to dossier."""
    if 'sample_file' not in request.files:
        flash("No file part detected in upload request.", "error")
        return redirect(url_for('module4.upload'))

    file_storage = request.files['sample_file']

    if not file_storage or file_storage.filename == '':
        flash("Please select a file to analyze.", "error")
        return redirect(url_for('module4.upload'))

    try:
        scan_record = process_file_intake(
            file_storage=file_storage,
            user_id=current_user.id
        )
        flash(f"Static forensic analysis completed for {scan_record.original_filename}.", "success")
        return redirect(url_for('module4.result', scan_id=scan_record.scan_id))

    except IntakeException as exc:
        flash(str(exc), "error")
        return redirect(url_for('module4.upload'))
    except Exception as exc:
        logger.error("Unexpected error during static malware analysis: %s", exc, exc_info=True)
        flash("An unexpected error occurred during static file analysis. Please verify the sample file.", "error")
        return redirect(url_for('module4.upload'))


@module4_bp.route('/scan/<scan_id>', methods=['GET'])
@login_required
def scan_status(scan_id: str):
    """
    Displays the lifecycle status, analyzer progress stages, and telemetry
    checkpoints for an active or completed scan.
    """
    scan = get_scan_by_id(scan_id=scan_id, user_id=current_user.id)
    if not scan:
        flash("The requested forensic scan was not found or access is denied.", "error")
        return redirect(url_for('module4.upload'))

    result_data = scan.get_result_data()
    return render_template('module4/scan_status.html', scan=scan, result=result_data)


@module4_bp.route('/result/<scan_id>', methods=['GET'])
@login_required
def result(scan_id: str):
    """Displays the forensic dossier and findings for a specific scan."""
    scan = get_scan_by_id(scan_id=scan_id, user_id=current_user.id)
    if not scan:
        flash("The requested forensic report was not found or access is denied.", "error")
        return redirect(url_for('module4.upload'))

    result_data = scan.get_result_data()
    return render_template('module4/results.html', scan=scan, result=result_data)


@module4_bp.route('/history', methods=['GET'])
@login_required
def history():
    """
    Renders user's complete historical malware scan log with server-side
    search, multi-criteria filtering, sorting, and pagination.
    """
    q = request.args.get('q', '').strip()
    status = request.args.get('status', 'ALL').strip()
    risk = request.args.get('risk', 'ALL').strip()
    sort_by = request.args.get('sort', 'newest').strip()
    page = request.args.get('page', 1, type=int)

    query_res = query_scans_by_user(
        user_id=current_user.id,
        search=q if q else None,
        status=status if status != 'ALL' else None,
        risk_level=risk if risk != 'ALL' else None,
        sort_by=sort_by,
        page=page,
        per_page=15
    )

    return render_template(
        'module4/history.html',
        scans=query_res['scans'],
        total_count=query_res['total_count'],
        total_pages=query_res['total_pages'],
        current_page=query_res['current_page'],
        per_page=query_res['per_page'],
        q=q,
        status=status,
        risk=risk,
        sort_by=sort_by
    )


@module4_bp.route('/report/<scan_id>', methods=['GET'])
@module4_bp.route('/report/<scan_id>/pdf', methods=['GET'])
@login_required
def report_pdf(scan_id: str):
    """Generates and downloads a court-ready, audit-compliant forensic PDF report."""
    scan = get_scan_by_id(scan_id=scan_id, user_id=current_user.id)
    if not scan:
        abort(404)

    try:
        pdf_bytes = generate_forensic_pdf(scan)
        safe_name = scan.safe_filename.replace(" ", "_")
        filename = f"forensic_report_{scan.scan_id}_{safe_name}.pdf"

        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename=\"{filename}\"",
                "Content-Type": "application/pdf"
            }
        )
    except Exception as exc:
        logger.error("Failed to generate forensic PDF report: %s", exc, exc_info=True)
        flash("An error occurred while compiling the forensic PDF report.", "error")
        return redirect(url_for('module4.result', scan_id=scan_id))


@module4_bp.route('/report/<scan_id>/json', methods=['GET'])
@login_required
def report_json(scan_id: str):
    """
    Exports a structured, deterministically ordered, and sanitized
    JSON forensic dossier without exposing internal paths or secrets.
    """
    scan = get_scan_by_id(scan_id=scan_id, user_id=current_user.id)
    if not scan:
        abort(404)

    try:
        json_output = generate_forensic_json_str(scan)
        filename = f"forensic_dossier_{scan.scan_id}.json"

        return Response(
            json_output,
            mimetype="application/json",
            headers={
                "Content-Disposition": f"attachment; filename=\"{filename}\"",
                "Content-Type": "application/json"
            }
        )
    except Exception as exc:
        logger.error("Failed to serialize forensic JSON export: %s", exc, exc_info=True)
        abort(500)


@module4_bp.route('/export/<scan_id>', methods=['GET'])
@login_required
def export_json(scan_id: str):
    """Alias for report_json."""
    return report_json(scan_id=scan_id)


@module4_bp.route('/delete/<scan_id>', methods=['POST'])
@login_required
def delete(scan_id: str):
    """Deletes a past scan record belonging to the authenticated user."""
    success = delete_scan(scan_id=scan_id, user_id=current_user.id)
    if success:
        flash("Investigation record removed.", "success")
    else:
        flash("Failed to delete record.", "error")
    return redirect(url_for('module4.upload'))
