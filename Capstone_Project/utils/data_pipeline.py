"""
Pandas Data Pipeline for ATS Keyword Matching, Analytics, and Data Processing.
"""

import re
from typing import Dict, List, Tuple, Any
import pandas as pd

# Standard Tech & Soft Skill Taxonomy for ATS Parsing
TAXONOMY = {
    "Languages": [
        "python", "javascript", "typescript", "java", "c++", "c#", "go", "golang", "rust",
        "sql", "html", "css", "r", "scala", "kotlin", "swift", "php", "bash", "shell"
    ],
    "Frameworks & Libraries": [
        "react", "next.js", "vue", "angular", "fastapi", "django", "flask", "express", "node.js",
        "pytorch", "tensorflow", "scikit-learn", "pandas", "numpy", "streamlit", "hugging face",
        "transformers", "langchain", "llamaindex", "opencv", "redux", "tailwindcss", "spark"
    ],
    "Cloud & Infrastructure": [
        "aws", "gcp", "azure", "docker", "kubernetes", "k8s", "terraform", "github actions",
        "ci/cd", "postgresql", "mysql", "mongodb", "redis", "pinecone", "qdrant", "chromadb",
        "s3", "ec2", "sagemaker", "microservices", "rest api", "graphql"
    ],
    "Methodologies & Soft Skills": [
        "agile", "scrum", "code review", "unit testing", "pytest", "jest", "leadership",
        "system design", "mlops", "rag", "fine-tuning", "prompt engineering", "git"
    ]
}

def extract_keywords_from_text(text: str) -> List[str]:
    """Tokenizes and normalizes text to extract tech keywords."""
    clean_text = text.lower()
    found_keywords = set()
    
    for category, keywords in TAXONOMY.items():
        for kw in keywords:
            # Match word boundary for short keywords like R, Go, AWS
            pattern = r'\b' + re.escape(kw) + r'\b'
            if re.search(pattern, clean_text):
                found_keywords.add(kw)
                
    return sorted(list(found_keywords))

def build_ats_keyword_matrix(resume_text: str, job_description: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Builds a Pandas DataFrame representing ATS keyword coverage and calculates match scores.
    
    Returns:
        pd.DataFrame: Table with columns [Keyword, Category, In Resume, In Job Description, Status]
        Dict[str, Any]: Dictionary containing aggregate metrics.
    """
    resume_kws = set(extract_keywords_from_text(resume_text))
    job_kws = set(extract_keywords_from_text(job_description))
    
    # Combined universe of keywords found in either
    all_kws = job_kws.union(resume_kws)
    
    rows = []
    for category, keywords in TAXONOMY.items():
        for kw in keywords:
            if kw in all_kws:
                in_res = kw in resume_kws
                in_jd = kw in job_kws
                
                if in_res and in_jd:
                    status = "✅ Matched"
                elif in_jd and not in_res:
                    status = "⚠️ Missing in Resume"
                elif in_res and not in_jd:
                    status = "💡 Extra Candidate Skill"
                else:
                    continue
                    
                rows.append({
                    "Skill / Keyword": kw.title() if len(kw) > 3 else kw.upper(),
                    "Category": category,
                    "In Resume": "Yes" if in_res else "No",
                    "Required in Job": "Yes" if in_jd else "No",
                    "Status": status
                })
                
    df = pd.DataFrame(rows)
    if df.empty:
        # Fallback empty structure
        df = pd.DataFrame(columns=["Skill / Keyword", "Category", "In Resume", "Required in Job", "Status"])
        
    # Aggregate Metrics Calculation
    matched_count = len(job_kws.intersection(resume_kws))
    required_count = len(job_kws) if len(job_kws) > 0 else 1
    ats_score = min(100.0, round((matched_count / required_count) * 100, 1))
    
    # Measure quantified bullets (% or numbers present)
    lines = [line.strip() for line in resume_text.split('\n') if line.strip().startswith('-') or line.strip().startswith('•')]
    total_bullets = len(lines) if len(lines) > 0 else max(1, len(resume_text.split('\n')) // 3)
    quantified_bullets = len([l for l in lines if re.search(r'\b\d+%\b|\$\d+|\b\d+x\b|\b\d+ms\b|\b\d+\b', l)])
    quant_score = min(100.0, round((quantified_bullets / total_bullets) * 100, 1))
    
    metrics = {
        "ats_score": ats_score,
        "matched_keywords": matched_count,
        "total_job_keywords": len(job_kws),
        "missing_keywords_count": len(job_kws - resume_kws),
        "quantified_score": quant_score,
        "total_bullets_analyzed": total_bullets
    }
    
    return df, metrics

def get_tech_hubs_dataframe() -> pd.DataFrame:
    """Returns a Pandas DataFrame of top global tech hubs for st.map visualization."""
    data = [
        {"city": "San Francisco / Silicon Valley", "lat": 37.7749, "lon": -122.4194, "avg_salary_k": 185, "active_jobs": 4200},
        {"city": "Seattle, WA", "lat": 47.6062, "lon": -122.3321, "avg_salary_k": 170, "active_jobs": 3100},
        {"city": "New York, NY", "lat": 40.7128, "lon": -74.0060, "avg_salary_k": 165, "active_jobs": 3800},
        {"city": "Austin, TX", "lat": 30.2672, "lon": -97.7431, "avg_salary_k": 145, "active_jobs": 2400},
        {"city": "Bengaluru, India", "lat": 12.9716, "lon": 77.5946, "avg_salary_k": 45, "active_jobs": 8500},
        {"city": "London, UK", "lat": 51.5074, "lon": -0.1278, "avg_salary_k": 110, "active_jobs": 2900},
        {"city": "Toronto, Canada", "lat": 43.6532, "lon": -79.3832, "avg_salary_k": 125, "active_jobs": 1900}
    ]
    return pd.DataFrame(data)
