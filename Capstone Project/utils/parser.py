"""
Document and Text Parsing Utilities for PDF and Image Resumes.
"""

import io
from typing import Optional
import pypdf
from PIL import Image

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extracts raw text content from a PDF file using pypdf.
    
    Args:
        pdf_bytes (bytes): Raw bytes of the uploaded PDF file.
        
    Returns:
        str: Extracted text string from all pages, or empty string if text is not extractable (e.g., scanned PDF).
    """
    try:
        pdf_file = io.BytesIO(pdf_bytes)
        reader = pypdf.PdfReader(pdf_file)
        text_content = []
        for page_idx, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_content.append(page_text)
        
        extracted = "\n\n".join(text_content).strip()
        return extracted
    except Exception as e:
        print(f"pypdf extraction error: {e}")
        return ""

def process_uploaded_image(image_bytes: bytes) -> Optional[Image.Image]:
    """Converts raw image bytes into a PIL Image object for Gemini Vision processing.
    
    Args:
        image_bytes (bytes): Raw bytes of uploaded PNG/JPG file.
        
    Returns:
        PIL.Image.Image or None: Loaded PIL Image.
    """
    try:
        return Image.open(io.BytesIO(image_bytes))
    except Exception as e:
        print(f"Error opening image: {e}")
        return None
