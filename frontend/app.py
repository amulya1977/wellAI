from __future__ import annotations

import os
from typing import Dict

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="WellAI — Future Well-being Analyzer",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
:root {
  --bg: #0b0f17;
  --panel: #111827;
  --panel-2: #151d2b;
  --border: #2a3444;
  --text: #f3f4f6;
  --muted: #9aa4b2;
  --accent: #ff4b55;
  --accent-soft: rgba(255, 75, 85, 0.12);
}

.stApp {background: var(--bg); color: var(--text);}
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px;}

/* Sidebar */
[data-testid="stSidebar"] {background: #10151f; border-right: 1px solid var(--border);}
[data-testid="stSidebar"] * {color: var(--text);}
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea {
  background: #0b0f17 !important;
  color: var(--text) !important;
  border-color: var(--border) !important;
}

/* Hero */
.hero {
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 24px 26px;
  margin-bottom: 14px;
  background: linear-gradient(135deg, #111827 0%, #161f2f 100%);
  box-shadow: 0 12px 35px rgba(0,0,0,.22);
}
.hero-top {display:flex; align-items:center; gap:12px; margin-bottom:6px;}
.hero-logo {
  width:42px; height:42px; border-radius:12px;
  display:flex; align-items:center; justify-content:center;
  background: var(--accent-soft); border:1px solid rgba(255,75,85,.35);
  font-weight:800; color:var(--accent); font-size:1.1rem;
}
.hero h1 {margin:0; font-size:2.25rem; color:var(--text);}
.hero p {margin:0; color:var(--muted); font-size:1.02rem;}

/* Status pill */
.status-pill {
  display:inline-flex; align-items:center; gap:8px;
  padding:7px 11px; margin: 2px 0 16px 0;
  background:#101923; border:1px solid var(--border); border-radius:999px;
  color:#cbd5e1; font-size:.88rem;
}
.status-dot {width:8px;height:8px;border-radius:50%;background:#35c46a;display:inline-block;}

/* Metrics and summary cards */
[data-testid="stMetric"] {
  border: 1px solid var(--border); border-radius: 14px;
  padding: 14px 16px; background: var(--panel);
  box-shadow: 0 7px 22px rgba(0,0,0,.16);
}
[data-testid="stMetric"] label, [data-testid="stMetricLabel"] {color: var(--muted) !important;}
[data-testid="stMetricValue"] {color: var(--text) !important;}

.score-box {
  border: 1px solid var(--border); border-radius: 18px; padding: 22px;
  text-align:center; background: var(--panel); min-height:190px;
  display:flex; flex-direction:column; justify-content:center;
  box-shadow: 0 10px 28px rgba(0,0,0,.18);
}
.score-number {font-size:3.4rem; font-weight:800; line-height:1; color:var(--text); margin:8px 0;}
.score-label {font-size:1rem; color:#d7dce3; margin-top:8px;}
.small-muted {color:var(--muted); font-size:.9rem;}

/* Tabs / expanders / dataframe borders */
[data-testid="stTabs"] button {font-weight:650;}
[data-testid="stExpander"] {border:1px solid var(--border); border-radius:12px; background:var(--panel);}
[data-testid="stDataFrame"] {border:1px solid var(--border); border-radius:12px; overflow:hidden;}

/* Buttons */
.stButton > button[kind="primary"] {
  background: var(--accent); border-color: var(--accent); color:white;
  font-weight:700; border-radius:10px;
}
.stButton > button[kind="primary"]:hover {filter:brightness(1.06);}

/* General text */
h1, h2, h3, h4, p, li {color: var(--text);}
[data-testid="stCaptionContainer"] {color: var(--muted) !important;}
hr {border-color: var(--border) !important;}
</style>
""",
    unsafe_allow_html=True,
)


def api_get(path: str):
    return requests.get(f"{BACKEND_URL}{path}", timeout=10)


def api_post(path: str, payload: dict, timeout: int = 120):
    return requests.post(f"{BACKEND_URL}{path}", json=payload, timeout=timeout)


def backend_status():
    try:
        r = api_get("/health")
        if r.ok:
            return r.json()
    except Exception:
        pass
    return None


def score_frame(scores: Dict[str, float]) -> pd.DataFrame:
    labels = {
        "employment": "Employment",
        "income": "Income",
        "productivity": "Productivity",
        "mental_wellbeing": "Mental well-being",
        "work_life_balance": "Work-life balance",
        "skill_development": "Skill development",
        "equality_fairness": "Equality & fairness",
    }
    return pd.DataFrame(
        [{"Dimension": labels[k], "Score": scores[k]} for k in labels]
    )


def bar_chart(df: pd.DataFrame):
    fig = go.Figure(
        go.Bar(
            x=df["Score"],
            y=df["Dimension"],
            orientation="h",
            text=[f"{v:.1f}" for v in df["Score"]],
            textposition="outside",
            marker_color="#303030",
        )
    )
    fig.update_layout(
        height=390,
        margin=dict(l=10, r=35, t=25, b=20),
        xaxis=dict(
            range=[0, 10],
            title=dict(text="Well-being score (0–10)", font=dict(color="#9aa4b2")),
            gridcolor="#2a3444",
            zerolinecolor="#2a3444",
            tickfont=dict(color="#cbd5e1")
        ),
        yaxis=dict(title="", autorange="reversed", tickfont=dict(color="#dbe2ea")),
        plot_bgcolor="#111827",
        paper_bgcolor="#111827",
        font=dict(color="#f3f4f6"),
        showlegend=False,
    )
    return fig


def radar_chart(df: pd.DataFrame):
    categories = df["Dimension"].tolist()
    values = df["Score"].tolist()
    categories = categories + [categories[0]]
    values = values + [values[0]]
    fig = go.Figure(
        data=[
            go.Scatterpolar(
                r=values,
                theta=categories,
                fill="toself",
                line=dict(color="#222", width=2),
                fillcolor="rgba(80,80,80,0.16)",
            )
        ]
    )
    fig.update_layout(
        polar=dict(
            bgcolor="#111827",
            radialaxis=dict(
                visible=True, range=[0, 10], gridcolor="#2a3444",
                tickfont=dict(color="#9aa4b2")
            ),
            angularaxis=dict(gridcolor="#2a3444", tickfont=dict(color="#dbe2ea")),
        ),
        showlegend=False,
        height=390,
        margin=dict(l=45, r=45, t=30, b=30),
        paper_bgcolor="#111827",
        font=dict(color="#f3f4f6"),
    )
    return fig




def render_mental_health_module(status: dict):
    st.markdown("## Student & Teacher Mental Health")
    st.caption(
        "Hybrid LLM + evidence validation: the LLM first gives a useful explanation, then role-specific research "
        "evidence is retrieved to show what is supported, partially supported, or still unverified. "
        "The bundled ML models are research/demo estimators and are not clinical diagnostic tools."
    )

    overview_resp = api_get("/mental-health/overview")
    if not overview_resp.ok:
        st.error("Could not load the mental-health module overview.")
        return
    overview = overview_resp.json()

    left, right = st.columns([1, 2])
    with left:
        role_title = st.selectbox("Role", ["Student", "Teacher"], key="mh_role")
        role = role_title.lower()
        scope_label = st.selectbox(
            "Evidence scope",
            ["Both general + AI", "General mental health only", "AI-related mental health only"],
            key="mh_scope",
        )
        scope_map = {
            "Both general + AI": "both",
            "General mental health only": "general",
            "AI-related mental health only": "ai",
        }
        default_q = (
            "How are students' mental health and well-being affected by general academic/lifestyle factors and by AI use in education?"
            if role == "student"
            else
            "How are teachers' mental health and well-being affected by general working conditions and by AI use in teaching?"
        )
        question = st.text_area("Question", value=default_q, height=150, key=f"mh_q_{role}")
        ask = st.button("Answer + verify with evidence", type="primary", use_container_width=True, key="mh_ask")

    with right:
        ds = overview[role]
        m = ds["model"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Dataset rows", f"{ds['dataset_rows']:,}")
        c2.metric("Evidence documents", status.get("mental_health_evidence", overview.get("evidence_documents", 0)))
        if role == "student":
            c3.metric("ML ROC-AUC", f"{m.get('roc_auc', 0):.3f}")
        else:
            c3.metric("ML R²", f"{m.get('r2', 0):.3f}")
        st.info(
            "This endpoint no longer fails when local evidence is incomplete. It produces a clearly labelled LLM baseline, "
            "expands the question into several research-style retrieval queries, retrieves role-specific evidence, and then "
            "compares the answer with that evidence."
        )

    if "mh_answer" not in st.session_state:
        st.session_state.mh_answer = None

    if ask:
        payload = {"role": role, "question": question, "scope": scope_map[scope_label], "top_k": 6}
        with st.spinner("Generating an LLM baseline, expanding the query, retrieving evidence and validating claims..."):
            try:
                r = api_post("/mental-health/ask", payload)
                if r.ok:
                    st.session_state.mh_answer = r.json()
                else:
                    st.error(r.json().get("detail", "Mental-health evidence query failed"))
            except Exception as exc:
                st.error(str(exc))

    result = st.session_state.mh_answer
    if result and result.get("role") == role:
        st.divider()
        a1, a2 = st.columns([3, 1])
        with a1:
            st.subheader("Hybrid answer after evidence check")
            st.write(result["answer"])
        with a2:
            st.metric("Evidence confidence", result["confidence"].title())
            st.caption(f"Mode: {result['mode']}")

        with st.expander("See the provisional LLM answer before evidence checking", expanded=False):
            st.write(result.get("llm_baseline_answer", ""))
            st.caption("This is model-generated context. Use the evidence comparison below to see what the local knowledge base actually verifies.")

        if result.get("key_points"):
            st.markdown("### Key points")
            for point in result["key_points"]:
                st.markdown(f"- {point}")

        st.markdown("### Evidence comparison")
        c_sup, c_part, c_gap = st.columns(3)
        with c_sup:
            st.markdown("**Supported by retrieved evidence**")
            items = result.get("evidence_supported", [])
            if items:
                for point in items:
                    st.markdown(f"- {point}")
            else:
                st.caption("No claim was strongly verified by the current local sources.")
        with c_part:
            st.markdown("**Partially / contextually supported**")
            items = result.get("evidence_partially_supported", [])
            if items:
                for point in items:
                    st.markdown(f"- {point}")
            else:
                st.caption("No partially supported claim was identified.")
        with c_gap:
            st.markdown("**Not verified by current evidence**")
            items = result.get("not_verified_by_evidence", [])
            if items:
                for point in items:
                    st.markdown(f"- {point}")
            else:
                st.caption("No major unverified point was identified.")

        st.warning(result["evidence_gap"])
        st.caption(result["dataset_note"])
        st.caption(result["safety_note"])

        if result.get("retrieval_queries"):
            with st.expander("Retrieval queries used", expanded=False):
                for q in result["retrieval_queries"]:
                    st.code(q, language="text")

        st.markdown("### Evidence used")
        if not result.get("evidence"):
            st.info("No local evidence document matched this role/scope. The answer above remains a provisional LLM explanation.")
        for idx, item in enumerate(result.get("evidence", []), start=1):
            scope_name = "AI-related" if item["scope"] == "ai" else "General mental health"
            with st.expander(
                f"E{idx} · {item['title']} · relevance {item['relevance']:.2f}",
                expanded=idx <= 2,
            ):
                st.caption(
                    f"{item['organization']} • {item['year']} • {scope_name} • {item['study_type']}"
                )
                st.write(item["text"])
                if item.get("url"):
                    st.markdown(f"[Open source]({item['url']})")

    st.divider()
    tabs = st.tabs(["Dataset evidence", "Optional ML estimate", "How this endpoint works"])

    with tabs[0]:
        ds = overview[role]
        st.subheader(f"{role_title} dataset evidence")
        st.write(
            "This section separates **raw dataset evidence** from the LLM answer. "
            "Bundled datasets are already in the project; small public research datasets can be downloaded once into "
            "`data/mental_health/research_datasets/`. OECD TALIS is shown as an official external dataset because the full public-use files are large."
        )

        role_datasets = [d for d in overview.get("datasets", []) if d.get("role") == role]
        table_rows = []
        for item in role_datasets:
            if item.get("external_only"):
                status_text = "Official external dataset"
            elif item.get("downloaded"):
                status_text = "Available locally"
            else:
                status_text = "Ready to download"
            table_rows.append({
                "Dataset": item.get("title"),
                "Type": "AI-specific" if item.get("scope") == "ai" else ("General + AI" if item.get("scope") == "both" else "General"),
                "Rows": item.get("rows") or item.get("expected_rows") or "—",
                "Local status": status_text,
                "Provider": item.get("provider"),
            })
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        downloadable = [d for d in role_datasets if d.get("download_url") and not d.get("downloaded")]
        if downloadable:
            if st.button("Download best public research datasets", use_container_width=True, key=f"sync_datasets_{role}"):
                with st.spinner("Downloading public research datasets from their official repositories..."):
                    try:
                        r = requests.post(f"{BACKEND_URL}/mental-health/datasets/sync", timeout=240)
                        if r.ok:
                            results = r.json().get("results", [])
                            errors = [x for x in results if x.get("status") == "error"]
                            if errors:
                                st.warning("Some datasets could not be downloaded. Open the dataset cards below for official source links.")
                                for err in errors:
                                    st.caption(f"{err.get('id')}: {err.get('error')}")
                            else:
                                st.success("Research datasets are now available locally.")
                            st.rerun()
                        else:
                            st.error(r.json().get("detail", "Dataset download failed"))
                    except Exception as exc:
                        st.error(f"Dataset download failed: {exc}")

        for item in role_datasets:
            status_text = "Official external dataset" if item.get("external_only") else ("Available locally" if item.get("downloaded") else "Not downloaded yet")
            with st.expander(f"{item.get('title')} · {status_text}", expanded=item.get("bundled", False)):
                c1, c2, c3 = st.columns(3)
                c1.metric("Rows / participants", f"{(item.get('rows') or item.get('expected_rows') or 0):,}" if isinstance((item.get('rows') or item.get('expected_rows')), int) else str(item.get('rows') or item.get('expected_rows') or "—"))
                c2.metric("Year", item.get("year", "—"))
                c3.metric("Scope", "AI-specific" if item.get("scope") == "ai" else ("General + AI" if item.get("scope") == "both" else "General"))
                st.markdown(f"**Why we use it:** {item.get('why_used', '')}")
                variables = item.get("variables", [])
                if variables:
                    st.markdown("**Main variables / constructs:** " + ", ".join(str(v) for v in variables))
                if item.get("columns_count"):
                    st.caption(f"Detected locally: {item.get('columns_count')} columns" + (f" • sheets: {', '.join(item.get('sheets', []))}" if item.get('sheets') else ""))
                st.warning("Limitation: " + item.get("limitation", "Use the dataset only for the population and design it actually represents."))
                if item.get("source_url"):
                    st.markdown(f"[Official dataset/source page]({item['source_url']})")

        st.markdown("### Existing ML model")
        if role == "student":
            sm = ds["summary"]
            st.write(
                f"The current predictive model is trained on the supplied **{sm['rows']:,}-record** student dataset. "
                "It estimates a dataset-defined elevated-stress pattern from non-diagnostic academic/lifestyle variables."
            )
            st.json({
                "mean_stress": sm["stress_mean"],
                "mean_depression": sm["depression_mean"],
                "mean_anxiety": sm["anxiety_mean"],
                "model": ds["model"],
            })
        else:
            sm = ds["summary"]
            st.write(
                f"The current teacher model is trained on the supplied **{sm['rows']:,}-teacher** Indonesian dataset. "
                f"TSWB–STR correlation in that dataset is **r={sm['correlation_tswb_str']:.2f}**."
            )
            st.json({"dataset_summary": sm, "model": ds["model"]})
        st.caption(
            "The new research datasets are used as dataset/evidence sources for the Q&A endpoint. We do not force every dataset into one ML model because they measure different constructs and populations."
        )

    with tabs[1]:
        st.caption("Optional research/demo estimate. This does not diagnose mental-health conditions.")
        if role == "student":
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input("Age", 16, 60, 21)
                course = st.selectbox("Course", ["Engineering", "Business", "Medical", "Law", "Computer Science", "Others"])
                gender = st.selectbox("Gender", ["Female", "Male"])
                cgpa = st.number_input("CGPA", 0.0, 4.0, 3.0, 0.1)
                sleep = st.selectbox("Sleep quality", ["Good", "Average", "Poor"])
                physical = st.selectbox("Physical activity", ["High", "Moderate", "Low"])
            with c2:
                diet = st.selectbox("Diet quality", ["Good", "Average", "Poor"])
                support = st.selectbox("Social support", ["High", "Moderate", "Low"])
                relationship = st.selectbox("Relationship status", ["Single", "In a Relationship", "Married"])
                substance = st.selectbox("Substance use", ["Never", "Occasionally", "Frequently"])
                counseling = st.selectbox("Counselling service use", ["Never", "Occasionally", "Frequently"])
                family = st.selectbox("Family history", ["No", "Yes"])
            with c3:
                chronic = st.selectbox("Chronic illness", ["No", "Yes"])
                financial = st.slider("Financial stress", 0, 5, 2)
                extra = st.selectbox("Extracurricular involvement", ["High", "Moderate", "Low"])
                credits = st.slider("Semester credit load", 10, 30, 20)
                residence = st.selectbox("Residence type", ["On-Campus", "Off-Campus", "With Family"])
            if st.button("Run student ML estimate", use_container_width=True):
                features = {
                    "Age": age, "Course": course, "Gender": gender, "CGPA": cgpa,
                    "Sleep_Quality": sleep, "Physical_Activity": physical, "Diet_Quality": diet,
                    "Social_Support": support, "Relationship_Status": relationship,
                    "Substance_Use": substance, "Counseling_Service_Use": counseling,
                    "Family_History": family, "Chronic_Illness": chronic,
                    "Financial_Stress": financial, "Extracurricular_Involvement": extra,
                    "Semester_Credit_Load": credits, "Residence_Type": residence,
                }
                r = api_post("/mental-health/predict", {"role": "student", "features": features})
                if r.ok:
                    pred = r.json()
                    st.success(f"Model pattern: {pred['prediction']['label']}")
                    st.metric(
                        "Estimated probability of elevated-stress pattern",
                        f"{100*pred['prediction']['estimated_probability']:.1f}%",
                    )
                    st.caption(pred["safety_note"])
                else:
                    st.error(r.json().get("detail", "Prediction failed"))
        else:
            c1, c2 = st.columns(2)
            level_map = {
                "Elementary": 1, "Junior High": 2, "Senior High": 3, "Vocational": 4,
                "Kindergarten": 5, "Special Education": 6, "Other": 7,
            }
            with c1:
                age = st.number_input("Teacher age", 18, 75, 35)
                level_name = st.selectbox("Teaching level", list(level_map))
                sex_name = st.selectbox("Sex", ["Female", "Male"])
            with c2:
                domicile_name = st.selectbox("Domicile", ["Java", "Outside Java"])
                status_name = st.selectbox("Employment status", ["Permanent", "Non-permanent"])
                str_mean = st.slider("Student–Teacher Relationship mean", 1.0, 4.0, 3.5, 0.1)
            if st.button("Run teacher ML estimate", use_container_width=True):
                features = {
                    "Age": age,
                    "Teaching Level": level_map[level_name],
                    "Sex": 2 if sex_name == "Female" else 1,
                    "Domicile": 1 if domicile_name == "Java" else 2,
                    "Employment Status": 2 if status_name == "Permanent" else 1,
                    "STR_Mean": str_mean,
                }
                r = api_post("/mental-health/predict", {"role": "teacher", "features": features})
                if r.ok:
                    pred = r.json()
                    st.metric(
                        "Predicted TSWB mean",
                        f"{pred['prediction']['predicted_TSWB_mean']:.2f} / 4",
                    )
                    st.caption(pred["prediction"]["interpretation"])
                    st.caption(pred["safety_note"])
                else:
                    st.error(r.json().get("detail", "Prediction failed"))

    with tabs[2]:
        st.code(
            """Role + question
      ↓
Provisional LLM answer
      ↓
LLM + role-aware query expansion
      ↓
Role / scope filter
      ↓
Multi-query TF-IDF retrieval + reranking
      ↓
Student or Teacher evidence
  ├─ general mental-health evidence
  ├─ AI-related evidence
  └─ supplied dataset evidence
      ↓
Evidence checker compares LLM claims with sources
      ↓
Final answer + supported / partial / unverified
      + E1/E2 citations + confidence + evidence gaps""",
            language="text",
        )
        st.markdown(
            "**Key rule:** the first LLM answer is explicitly provisional. The evidence checker then shows which parts are "
            "supported, only partially supported, or not verified by the current sources. The ML models support dataset-based "
            "research estimates; they are not used to claim that AI causes mental-health changes."
        )


st.markdown(
    """
<div class="hero">
  <div class="hero-top">
    <div class="hero-logo">AI</div>
    <h1>WellAI</h1>
  </div>
  <p>Evidence-grounded multi-agent analysis of how AI and automation may affect future human well-being.</p>
</div>
""",
    unsafe_allow_html=True,
)

status = backend_status()
if status:
    st.markdown(
        f"""<div class="status-pill"><span class="status-dot"></span> Backend connected &nbsp;•&nbsp; mode: {status['mode']} &nbsp;•&nbsp; evidence documents: {status['documents']}</div>""",
        unsafe_allow_html=True,
    )
else:
    st.error("Backend is not reachable. Start it with:  uvicorn backend.app.main:app --reload --port 8000")
    st.stop()

module = st.sidebar.radio(
    "WellAI module",
    ["Future Well-being", "Student & Teacher Mental Health"],
    key="wellai_module",
)

if module == "Student & Teacher Mental Health":
    render_mental_health_module(status)
    st.stop()

with st.sidebar:
    st.header("Scenario builder")
    occupation = st.text_input("Occupation / group", value="Software Engineer")
    sector = st.text_input("Sector", value="Technology")
    region = st.text_input("Region", value="India")
    target_year = st.slider("Target year", min_value=2026, max_value=2060, value=2035)
    automation_level = st.slider("Share of tasks exposed to automation", 0, 100, 45, 5)
    scenario = st.text_area(
        "Scenario",
        value=(
            "AI assistants automate repetitive coding, testing, documentation and support tasks, "
            "while humans remain responsible for architecture, product decisions, validation and high-risk changes."
        ),
        height=135,
    )
    user_question = st.text_area(
        "Question",
        value="Evaluate the implications of this AI and automation scenario for future well-being.",
        height=90,
    )
    run = st.button("Run multi-agent analysis", type="primary", use_container_width=True)

    st.divider()
    st.subheader("Add evidence")
    uploaded = st.file_uploader("PDF, TXT or MD", type=["pdf", "txt", "md"])
    if uploaded and st.button("Index document", use_container_width=True):
        try:
            files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")}
            r = requests.post(f"{BACKEND_URL}/documents/upload", files=files, timeout=90)
            if r.ok:
                st.success(f"Indexed {r.json()['indexed_characters']:,} characters.")
            else:
                st.error(r.json().get("detail", "Upload failed"))
        except Exception as exc:
            st.error(str(exc))

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if run:
    payload = {
        "occupation": occupation,
        "sector": sector,
        "region": region,
        "target_year": target_year,
        "automation_level": automation_level,
        "scenario": scenario,
        "user_question": user_question,
    }
    with st.spinner("Running orchestrator, evidence retrieval, specialist agents, critic and scoring..."):
        try:
            response = api_post("/analyze", payload)
            if response.ok:
                st.session_state.analysis = response.json()
            else:
                st.error(response.json().get("detail", "Analysis failed"))
        except Exception as exc:
            st.error(f"Could not complete analysis: {exc}")

analysis = st.session_state.analysis

if analysis is None:
    c1, c2, c3 = st.columns(3)
    c1.info("1. Describe an occupation or population and a future automation scenario.")
    c2.info("2. Four specialist agents analyze economic, social, technical and ethical effects.")
    c3.info("3. RAG, a critic and deterministic scoring produce a transparent final assessment.")
    st.subheader("What the dashboard will show")
    st.markdown(
        "Overall well-being score, seven dimension scores, agent-by-agent reasoning, retrieved evidence, disagreements, critic checks, assumptions and practical recommendations."
    )
    st.stop()

scores = analysis["scores"]
df = score_frame(scores)

left, right = st.columns([0.8, 2.2])
with left:
    st.markdown(
        f"""
<div class="score-box">
  <div class="small-muted">OVERALL WELL-BEING</div>
  <div class="score-number">{scores['overall']:.1f}</div>
  <div class="small-muted">out of 10</div>
  <div class="score-label">{scores['label']}</div>
</div>
""",
        unsafe_allow_html=True,
    )
with right:
    st.subheader("Executive assessment")
    st.write(analysis["executive_summary"])
    st.caption(analysis["uncertainty_note"])

metric_cols = st.columns(4)
metric_cols[0].metric("Productivity", f"{scores['productivity']:.1f}/10")
metric_cols[1].metric("Employment", f"{scores['employment']:.1f}/10")
metric_cols[2].metric("Mental well-being", f"{scores['mental_wellbeing']:.1f}/10")
metric_cols[3].metric("Skills", f"{scores['skill_development']:.1f}/10")

chart1, chart2 = st.columns(2)
with chart1:
    st.subheader("Dimension scorecard")
    st.plotly_chart(bar_chart(df), use_container_width=True)
with chart2:
    st.subheader("Well-being profile")
    st.plotly_chart(radar_chart(df), use_container_width=True)

tab_overview, tab_agents, tab_evidence, tab_critic, tab_plan = st.tabs(
    ["Benefits & risks", "Agent reasoning", "Evidence / RAG", "Critic & recommendations", "Orchestration plan"]
)

with tab_overview:
    b, r = st.columns(2)
    with b:
        st.subheader("Key potential benefits")
        for item in analysis["key_benefits"]:
            st.markdown(f"- {item}")
    with r:
        st.subheader("Key risks / trade-offs")
        for item in analysis["key_risks"]:
            st.markdown(f"- {item}")

with tab_agents:
    for name in ["economic", "social", "technology", "ethics"]:
        agent = analysis["agents"][name]
        with st.expander(f"{name.title()} agent", expanded=True if name == "economic" else False):
            st.markdown(f"**Summary:** {agent['summary']}")
            rows = []
            for finding in agent["findings"]:
                rows.append(
                    {
                        "Dimension": finding["dimension"],
                        "Direction": finding["direction"],
                        "Impact (-1 to +1)": finding["impact"],
                        "Confidence": finding["confidence"],
                        "Rationale": finding["rationale"],
                        "Evidence IDs": ", ".join(finding["evidence_ids"]),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            if agent.get("assumptions"):
                st.caption("Assumptions: " + " | ".join(agent["assumptions"]))

with tab_evidence:
    st.subheader("Retrieved evidence")
    st.caption("The agents receive these evidence summaries before producing their analysis.")
    for item in analysis["evidence"]:
        st.markdown(f"### {item['title']}")
        st.caption(f"{item['organization']} • {item['year']} • relevance {item['relevance']:.2f} • ID: {item['id']}")
        st.write(item["text"])
        if item.get("url"):
            st.markdown(f"[Source page]({item['url']})")
        st.divider()

with tab_critic:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Critic concerns")
        for x in analysis["critic"]["concerns"]:
            st.markdown(f"- {x}")
        st.subheader("Agent disagreements")
        conflicts = analysis["critic"]["conflicts"]
        if conflicts:
            for x in conflicts:
                st.markdown(f"- {x}")
        else:
            st.write("No major explicit conflict was detected.")
    with c2:
        st.subheader("Recommendations")
        for i, rec in enumerate(analysis["recommendations"], start=1):
            st.markdown(f"**{i}.** {rec}")
        st.subheader("Revision guidance")
        for x in analysis["critic"]["revision_guidance"]:
            st.markdown(f"- {x}")

with tab_plan:
    st.subheader("How the orchestrator divided the problem")
    cols = st.columns(4)
    for col, name in zip(cols, ["economic", "social", "technology", "ethics"]):
        with col:
            st.markdown(f"**{name.title()}**")
            for task in analysis["plan"].get(name, []):
                st.markdown(f"- {task}")

st.divider()
st.caption(
    f"Analysis mode: {analysis['mode']}. Scores are deterministic transformations of structured agent findings; they are not probabilities or guaranteed forecasts."
)
