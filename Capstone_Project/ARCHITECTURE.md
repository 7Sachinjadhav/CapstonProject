# 🏗️ System Design & Architecture Document
## MirAI Capstone Project: Problem Statement #17 (AI Resume Critic & Career Intelligence Terminal)

---

## 1. System Overview

The **AI Resume Critic & Career Intelligence Terminal** is engineered as a decoupled, multi-tiered application designed for scalability, zero runtime crash guarantees, and low-latency API interactions.

### Core Modules:
- **Presentation Layer (`app.py`)**: Built with Streamlit, custom terminal CSS, reactive components (`st.data_editor`, `st.metric`, `st.map`, `st.audio_input`).
- **Parsing Module (`utils/parser.py`)**: Handles document ingestion for PDFs (`pypdf`) and images (`Pillow`).
- **Data & Analytics Engine (`utils/data_pipeline.py`)**: Implements Pandas DataFrames to structure skill taxonomies, calculate ATS keyword coverage, and format geographical market hubs for map rendering.
- **Generative AI Engine (`utils/ai_engine.py`)**: Encapsulates Google Gemini Multimodal APIs (Text, Vision, Audio) with structured JSON response enforcement.
- **Visualization Engine (`utils/visualization.py`)**: Uses Plotly to build interactive Polar Radar, Donut, and Stacked Bar charts in a sleek dark theme.

---

## 2. Technical Data Flow

```mermaid
sequenceDiagram
    autonumber
    actor User as 👤 Candidate
    participant UI as 🖥️ Streamlit Frontend (app.py)
    participant Pipe as ⚙️ Pandas Pipeline (data_pipeline.py)
    participant AI as 🧠 Gemini AI Engine (ai_engine.py)
    participant State as 💾 st.session_state

    User->>UI: Input Resume (Text / PDF / Image Snap) & Job Description
    User->>UI: Click 'Run Full ATS & AI Roast Analysis' (st.form submit)
    UI->>Pipe: build_ats_keyword_matrix(resume_text, job_description)
    Pipe-->>UI: Return (df_keywords, metrics)
    UI->>AI: generate_resume_roast(resume_text, job_description, severity)
    AI-->>UI: Return JSON (roast, flaws, rewrites, scores)
    UI->>State: Store analysis_results & edited_df
    UI-->>User: Render KPI Metrics Cards, Roast Box, Plotly Charts & st.data_editor
    
    opt Voice Elevator Pitch Evaluation
        User->>UI: Speak into microphone (st.audio_input)
        UI->>AI: evaluate_voice_elevator_pitch(audio_bytes, mime_type)
        AI-->>UI: Return JSON (transcript, feedback, confidence_score)
        UI->>State: Store voice_results
        UI-->>User: Render Voice Coach Metrics & Transcript
    end
```

---

## 3. Gemini API Prompt Engineering & Strategy

### 3.1 Recruiter Persona System Prompt
The system prompt establishes a strict persona: **Silicon Valley VP of Engineering & Tech Recruiter**. This ensures that responses remain highly specific, authoritative, and actionable rather than generic chatbot answers.

### 3.2 Dynamic Context via F-Strings
Prompts dynamically inject:
- Target Job Description text
- Candidate Resume text
- Roast Severity slider state (`Mild`, `Medium`, `Ruthless`)

### 3.3 Structured JSON Output
To prevent AI hallucinations and maintain UI stability, Gemini API requests enforce `response_mime_type: application/json` with precise schema keys (`roast`, `top_flaws`, `missing_critical_skills`, `bullet_rewrites`, `scores`).

---

## 4. State Management (`st.session_state`)

To avoid losing state during user interactions (such as toggling dashboard tabs or editing table cells in `st.data_editor`), state is managed explicitly across 5 session keys:

| Key | Type | Description |
| :--- | :--- | :--- |
| `resume_text` | `str` | Active candidate resume text string. |
| `job_description` | `str` | Active target job description text string. |
| `analysis_results` | `dict` | Cache of current ATS keyword matrix, metrics, and Gemini roast output. |
| `edited_df` | `DataFrame` | Live modified DataFrame from `st.data_editor`. |
| `voice_results` | `dict` | Cache of audio pitch transcript and confidence feedback. |

---

## 5. Failure Recovery & Fallback Strategies

1. **Missing / Invalid API Key**: Application detects unconfigured keys gracefully and presents sample outputs without crashing.
2. **Scanned PDF Parsing**: If text extraction yields 0 characters (scanned image inside PDF), the app prompts the user to utilize Gemini Vision OCR.
3. **JSON Parse Exceptions**: If Gemini output contains formatting anomalies, `ai_engine.py` cleans surrounding markdown wrappers or falls back to structured error metrics.
