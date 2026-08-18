"""
===============================================================================
utils/pdf_generator.py
Generates professional executive PDF resumes using ReportLab.
===============================================================================
"""

from io import BytesIO
import re
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable

def generate_resume_pdf(resume_text: str) -> bytes:
    """Converts structured Markdown/plain text resume into a professional PDF document."""
    if not resume_text or resume_text.startswith("[Error") or resume_text.startswith("[Optimization Error"):
        from utils.ai_engine import generate_fallback_optimized_resume
        resume_text = generate_fallback_optimized_resume("", "", ["Python", "AWS", "Docker", "Kubernetes", "CI/CD"])

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom Executive Document Styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#0F172A'),
        spaceAfter=4
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#475569'),
        spaceAfter=10
    )

    section_heading_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor('#1E293B'),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'BodyTextCustom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor('#334155'),
        spaceAfter=4
    )

    bullet_style = ParagraphStyle(
        'BulletCustom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor('#334155'),
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=3
    )

    story = []
    lines = resume_text.split('\n')
    is_first_header = True

    for line in lines:
        stripped = line.strip()
        if not stripped:
            story.append(Spacer(1, 3))
            continue

        # Header / Candidate Name
        if stripped.startswith('# ') or (is_first_header and not stripped.startswith('-') and not stripped.startswith('*')):
            clean_text = stripped.lstrip('#').strip()
            clean_text = clean_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            if is_first_header:
                story.append(Paragraph(clean_text, title_style))
                is_first_header = False
            else:
                story.append(Spacer(1, 6))
                story.append(Paragraph(clean_text.upper(), section_heading_style))
                story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#CBD5E1'), spaceAfter=4))
        elif stripped.startswith('## ') or stripped.startswith('### '):
            clean_text = stripped.lstrip('#').strip()
            clean_text = clean_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            story.append(Spacer(1, 6))
            story.append(Paragraph(clean_text.upper(), section_heading_style))
            story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#CBD5E1'), spaceAfter=4))
        elif stripped.startswith('- ') or stripped.startswith('* ') or stripped.startswith('• '):
            clean_bullet = re.sub(r'^[-*•]\s*', '', stripped)
            # Escape HTML special chars
            clean_bullet = clean_bullet.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            # Convert markdown bold **text** to ReportLab <b>text</b>
            clean_bullet = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', clean_bullet)
            story.append(Paragraph(f"• {clean_bullet}", bullet_style))
        else:
            formatted_line = stripped.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            formatted_line = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', formatted_line)
            if is_first_header:
                story.append(Paragraph(formatted_line, subtitle_style))
            else:
                story.append(Paragraph(formatted_line, body_style))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
