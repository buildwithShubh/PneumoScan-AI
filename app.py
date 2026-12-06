"""
PneumoScan AI — Flask Web Application
Chest X-Ray Pneumonia Detection with Grad-CAM
"""

import os
import uuid
import json
import logging
import base64
from io import BytesIO
from datetime import datetime

from PIL import Image, UnidentifiedImageError
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as PDFImage,
    KeepTogether
)


# ─── APP CONFIG ───────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")
ALLOWED_EXT   = {"png", "jpg", "jpeg", "bmp", "webp", "tiff"}
MAX_MB        = 15

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app = Flask(__name__, template_folder="templates", static_folder="static")
print("ACTIVE APP FILE:", os.path.abspath(__file__))
print("ACTIVE TEMPLATE FOLDER:", app.template_folder)
print("ACTIVE INDEX FILE:", os.path.abspath(
    os.path.join(app.template_folder, "index.html")
))
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
app.config["SECRET_KEY"] = os.environ.get(
    "PNEUMOSCAN_SECRET_KEY",
    "dev-only-change-this-secret"
)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def validate_image(image_bytes: bytes) -> bool:
    """Validate actual image content, not just file extension."""

    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()

        # Reopen and ensure the image can actually be decoded
        with Image.open(BytesIO(image_bytes)) as image:
            image.load()

            if image.width < 32 or image.height < 32:
                return False

            if image.width > 10000 or image.height > 10000:
                return False

        return True

    except (UnidentifiedImageError, OSError, ValueError):
        return False


# ─── ROUTES ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")



@app.route("/analyze", methods=["POST"])
def analyze():
    """Main analysis endpoint — accepts and validates an X-ray image."""

    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    filename = secure_filename(file.filename)

    if not filename or not allowed_file(filename):
        return jsonify({
            "error": "Unsupported image format."
        }), 400

    try:
        image_bytes = file.read()

        if not image_bytes:
            return jsonify({
                "error": "Empty file uploaded."
            }), 400

        if not validate_image(image_bytes):
            return jsonify({
                "error": "Invalid or corrupted image."
            }), 400

        # Run model inference
        from inference import predict

        result = predict(image_bytes)

        return jsonify({
            "success": True,
            "result": result
        })

    except ValueError as e:
        app.logger.exception("Image analysis ValueError")
        return jsonify({"error": str(e)}), 422

    except Exception:
        app.logger.exception("Image analysis failed")

        return jsonify({
            "error": "Analysis failed. Please try another image."
        }), 500



@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model": "PneumoNet",
        "version": "2.1.0"
    })



# ─── PDF REPORT GENERATION ────────────────────────────────────────────────────

@app.route("/generate-report", methods=["POST"])
def generate_report():
    """Generate a downloadable PDF report using a freshly verified prediction."""

    try:
        # 1. Patient information
        patient_name = request.form.get("patient_name", "").strip()
        patient_age = request.form.get("patient_age", "").strip()
        patient_mobile = request.form.get("patient_mobile", "").strip()
        patient_gender = request.form.get("patient_gender", "").strip()

        if not patient_name or not patient_age:
            return jsonify({
                "error": "Patient name and age are required."
            }), 400

        try:
            age = int(patient_age)
            if age < 1 or age > 120:
                raise ValueError
        except ValueError:
            return jsonify({
                "error": "Please enter a valid age between 1 and 120."
            }), 400

        if patient_mobile and not patient_mobile.isdigit():
            return jsonify({
                "error": "Mobile number must contain digits only."
            }), 400

        # 2. Original X-ray image
        if "file" not in request.files:
            return jsonify({"error": "Original X-ray is missing."}), 400

        uploaded_file = request.files["file"]

        if not uploaded_file.filename or not allowed_file(uploaded_file.filename):
            return jsonify({"error": "Invalid image file."}), 400

        image_bytes = uploaded_file.read()

        if not image_bytes or not validate_image(image_bytes):
            return jsonify({"error": "Invalid or corrupted image."}), 400

        # 3. Run inference again on the server.
        # This ensures the PDF contains verified model output.
        from inference import predict

        result = predict(image_bytes)

        # 4. Prepare images for PDF
        with Image.open(BytesIO(image_bytes)) as original:
            original = original.convert("RGB")
            original_buffer = BytesIO()
            original.save(original_buffer, format="PNG")
            original_buffer.seek(0)

        enhanced_bytes = base64.b64decode(result["enhanced_b64"])
        gradcam_bytes = base64.b64decode(result["gradcam_b64"])

        # 5. Create PDF in memory
        pdf_buffer = BytesIO()

        doc = SimpleDocTemplate(
            pdf_buffer,
            pagesize=A4,
            rightMargin=12 * mm,
            leftMargin=12 * mm,
            topMargin=9 * mm,
            bottomMargin=9 * mm
        )

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontSize=17,
            textColor=colors.HexColor("#087E8B"),
            alignment=TA_CENTER,
            spaceAfter=2
        )

        section_style = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontSize=10,
            leading=12,
            textColor=colors.HexColor("#087E8B"),
            spaceBefore=6,
            spaceAfter=4
        )

        normal_style = ParagraphStyle(
            "ReportBody",
            parent=styles["BodyText"],
            fontSize=7.5,
            leading=9
        )

        story = []

        # Header
        story.append(Paragraph("PneumoScan AI", title_style))
        story.append(Paragraph(
            "Chest X-Ray Analysis Report",
            ParagraphStyle(
                "Subtitle",
                parent=normal_style,
                alignment=TA_CENTER,
                textColor=colors.grey
            )
        ))
        story.append(Spacer(1, 8))

        report_id = str(uuid.uuid4())[:8].upper()
        report_date = datetime.now().strftime("%d-%m-%Y %H:%M")

        story.append(Paragraph(
            f"<b>Report ID:</b> {report_id} &nbsp;&nbsp;&nbsp; "
            f"<b>Generated:</b> {report_date}",
            normal_style
        ))

        # Patient information
        story.append(Paragraph("1. Patient Information", section_style))

        from xml.sax.saxutils import escape

        patient_data = [
            ["Name", escape(patient_name), "Age", str(age)],
            ["Mobile", escape(patient_mobile or "Not provided"),
             "Gender", escape(patient_gender or "Not provided")]
        ]

        patient_table = Table(
            patient_data,
            colWidths=[25 * mm, 60 * mm, 22 * mm, 60 * mm]
        )

        patient_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF4F4")),
            ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#EAF4F4")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("PADDING", (0, 0), (-1, -1), 4),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9)
        ]))

        story.append(patient_table)

        # Analysis summary
        story.append(Paragraph("2. AI Analysis Summary", section_style))

        summary_data = [
            ["Prediction", result["label"]],
            ["Model Confidence", f'{result["confidence"]}%'],
            ["Raw Model Probability", f'{result["probability"] * 100:.2f}%'],
            ["Classification Threshold", f'{result["threshold"] * 100:.2f}%'],
            ["Activation Area", f'{result["activation_area_pct"]}%'],
            ["Inference Time", f'{result["inference_time_ms"]} ms'],
            ["Model", escape(str(result["model_name"]))],
            ["Architecture", escape(str(result["architecture"]))]
        ]

        summary_table = Table(
            summary_data,
            colWidths=[65 * mm, 100 * mm]
        )

        summary_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF4F4")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("PADDING", (0, 0), (-1, -1), 4),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ]))

        story.append(summary_table)

        # X-ray images
        story.append(Paragraph("3. Image Analysis", section_style))

        def make_pdf_image(image_data):
            image_stream = BytesIO(image_data)

            with Image.open(image_stream) as img:
                width, height = img.size

            max_width = 48 * mm
            max_height = 42 * mm
            scale = min(max_width / width, max_height / height)

            image_stream.seek(0)

            return PDFImage(
                image_stream,
                width=width * scale,
                height=height * scale
            )

        image_table = Table(
            [[
                make_pdf_image(original_buffer.getvalue()),
                make_pdf_image(enhanced_bytes),
                make_pdf_image(gradcam_bytes)
            ], [
                Paragraph("Original X-Ray", normal_style),
                Paragraph("Enhanced X-Ray", normal_style),
                Paragraph("Grad-CAM Heatmap", normal_style)
            ]],
            colWidths=[56 * mm, 56 * mm, 56 * mm],
            hAlign="CENTER"
        )

        image_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 1), (-1, 1), "CENTER"),
            ("PADDING", (0, 0), (-1, -1), 2)
        ]))

        story.append(image_table)

        # Findings
        story.append(Paragraph("4. Model Findings", section_style))

        for finding in result.get("findings", []):
            story.append(Paragraph(
                "• " + escape(str(finding)),
                normal_style
            ))
            story.append(Spacer(1, 1))

        # Disclaimer
        story.append(Spacer(1, 10))
        story.append(Paragraph(
            "<b>IMPORTANT DISCLAIMER:</b> This report is generated by an "
            "AI model for academic, research and demonstration purposes only. "
            "It is not a medical diagnosis and must not be used for clinical "
            "decision-making. A qualified healthcare professional or "
            "radiologist must interpret actual medical images.",
            ParagraphStyle(
                "Disclaimer",
                parent=normal_style,
                textColor=colors.HexColor("#A15C00"),
                backColor=colors.HexColor("#FFF4D6"),
                borderPadding=8,
                leading=14
            )
        ))

        # Build PDF
        doc.build(story)
        pdf_buffer.seek(0)

        return send_file(
            pdf_buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"PneumoScan_Report_{report_id}.pdf"
        )

    except Exception:
        app.logger.exception("PDF report generation failed")
        return jsonify({
            "error": "Unable to generate PDF report. Please try again."
        }), 500


# ─── ENTRY POINT ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("="*55)
    print("  PneumoScan AI — Pneumonia Detection System")
    print("  http://localhost:5000")
    print("="*55)
    app.run(
    debug=False,
    host="127.0.0.1",
    port=5000
)
