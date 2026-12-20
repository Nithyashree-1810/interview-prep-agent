import json
import os
from collections import defaultdict

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

ROUND_ORDER = ["Online Assessment", "Technical", "Managerial", "HR", "General"]
ROUND_ICON = {
    "Online Assessment": "💻",
    "Technical": "🛠️",
    "Managerial": "🧭",
    "HR": "🤝",
    "General": "📌",
}
CATEGORY_ORDER = ["Company-Reported", "Project Deep-Dive", "Role & Experience", "JD Gap", "Behavioral"]
CATEGORY_ICON = {
    "Company-Reported": "🏢",
    "Project Deep-Dive": "🔬",
    "Role & Experience": "💼",
    "JD Gap": "🧩",
    "Behavioral": "💬",
}

st.set_page_config(page_title="Interview Prep Agent", page_icon="🎯", layout="wide")
st.title("🎯 Interview Prep Agent")
st.caption("Resume + JD + real candidate experiences → a personalised question plan")


# ---------------------------------------------------------------- helpers
def q_round(q):
    return q.get("round") or "General"


def sort_key(q):
    # most frequently reported first, then alphabetical
    return (-(q.get("frequency") or 0), q["question"])


def ordered(values, preferred):
    """Keep preferred order first, then any unexpected values alphabetically."""
    present = set(values)
    return [v for v in preferred if v in present] + sorted(present - set(preferred))


def render_question(q, show_round=False, show_category=False):
    label = q["question"]
    if q.get("frequency"):
        label = f"🔥 {label}"
    with st.expander(label):
        meta = []
        if show_category:
            meta.append(f"Category: **{q['category']}**")
        if show_round:
            meta.append(f"Round: **{q_round(q)}**")
        if q.get("topic"):
            meta.append(f"Topic: **{q['topic']}**")
        if q.get("frequency"):
            meta.append(f"Reported in **{q['frequency']}** source(s)")
        if meta:
            st.markdown(" · ".join(meta))
        if q.get("why_asked"):
            st.markdown(f"**Why it's asked:** {q['why_asked']}")
        if q.get("answer_tips"):
            st.markdown(f"**How to answer:** {q['answer_tips']}")
        if q.get("source_url"):
            st.markdown(f"Source: [{q['source_url']}]({q['source_url']})")



def note_key(rnd, topic):
    return f"{rnd}::{topic}"


def fetch_note(topic, rnd, question_texts):
    """Ask the API for a detailed, experience-aware study note."""
    resp = requests.post(
        f"{API_URL}/concepts/explain",
        json={
            "company": data.get("company", ""),
            "role": data.get("role", ""),
            "topic": topic,
            "round": rnd,
            "questions": question_texts,
            "profile": data.get("profile", {}),
            "missing_skills": data.get("jd_analysis", {}).get("missing_skills", []),
        },
        timeout=300,
    )
    if resp.status_code != 200:
        try:
            raise RuntimeError(resp.json().get("detail", resp.text))
        except ValueError:
            raise RuntimeError(resp.text)
    return resp.json()


def render_note(n):
    if n.get("why_it_matters"):
        st.info(n["why_it_matters"])
    if n.get("explanation"):
        st.markdown("#### 📖 Understand it")
        st.write(n["explanation"])
    if n.get("key_points"):
        st.markdown("#### 🔑 Key points")
        for kp in n["key_points"]:
            st.markdown(f"- {kp}")
    if n.get("example"):
        st.markdown("#### 🧪 Example")
        st.write(n["example"])
    if n.get("tie_to_your_experience"):
        st.markdown("#### 🧑\u200d💻 Connect it to your experience")
        st.write(n["tie_to_your_experience"])
    if n.get("sample_answer"):
        st.markdown("#### 🎤 Sample answer (~45 seconds)")
        st.success(n["sample_answer"])
        st.caption("Make sure this matches what you actually did, and change anything that doesn't.")
    if n.get("follow_up_questions"):
        st.markdown("#### ❓ Likely follow-ups")
        for f in n["follow_up_questions"]:
            st.markdown(f"**{f['question']}**")
            if f.get("answer"):
                st.write(f["answer"])
    cols = st.columns(2)
    with cols[0]:
        if n.get("common_mistakes"):
            st.markdown("#### ⚠️ Common mistakes")
            for m in n["common_mistakes"]:
                st.markdown(f"- {m}")
    with cols[1]:
        if n.get("revision_checklist"):
            st.markdown("#### ✅ Revision checklist")
            for c in n["revision_checklist"]:
                st.markdown(f"- {c}")


def notes_to_markdown(notes, company, role):
    out = [f"# Study notes: {role} @ {company}\n"]
    for n in notes.values():
        out.append(f"## {n['topic']}\n")
        for title, field in [
            ("Why it matters", "why_it_matters"),
            ("Understand it", "explanation"),
            ("Example", "example"),
            ("Connect it to your experience", "tie_to_your_experience"),
            ("Sample answer", "sample_answer"),
        ]:
            if n.get(field):
                out.append(f"### {title}\n{n[field]}\n")
        for title, field in [
            ("Key points", "key_points"),
            ("Common mistakes", "common_mistakes"),
            ("Revision checklist", "revision_checklist"),
        ]:
            if n.get(field):
                out.append(f"### {title}\n" + "\n".join(f"- {x}" for x in n[field]) + "\n")
        if n.get("follow_up_questions"):
            out.append("### Likely follow-ups\n")
            for f in n["follow_up_questions"]:
                out.append(f"**{f['question']}**\n\n{f.get('answer', '')}\n")
    return "\n".join(out)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Inputs")
    resume = st.file_uploader("Resume", type=["pdf", "docx", "txt"])
    company = st.text_input("Company", placeholder="e.g. Hexaware")
    role = st.text_input("Role", placeholder="e.g. Generative AI Engineer")
    jd = st.text_area("Job description", height=250)
    run = st.button("Analyze", type="primary", use_container_width=True)

# ---------------------------------------------------------------- call the API
def stream_analysis(resume_file, company, role, jd):
    """Call /analyze/stream and yield progress events as the LangGraph nodes finish."""
    resp = requests.post(
        f"{API_URL}/analyze/stream",
        files={"resume": (resume_file.name, resume_file.getvalue())},
        data={"jd": jd, "company": company, "role": role},
        stream=True,
        timeout=900,
    )
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(detail)
    try:
        for line in resp.iter_lines():
            if line:
                yield json.loads(line)
    finally:
        resp.close()


if run:
    if not (resume and company and role and jd):
        st.error("Please fill in every field and upload your resume.")
        st.stop()

    result, failure = None, None
    with st.status("Starting the analysis...", expanded=True) as status:
        st.caption(
            "Free models are rate-limited on purpose, so this takes 1-2 minutes. "
            "Each step appears below as soon as it finishes."
        )
        try:
            for event in stream_analysis(resume, company, role, jd):
                kind = event.get("event")
                if kind == "start":
                    note = f" · trace `{event['run_id'][:8]}`" if event.get("tracing") else ""
                    st.write(f"▶️ Run started{note}")
                elif kind == "step":
                    detail = f" — {event['detail']}" if event.get("detail") else ""
                    st.write(f"✅ {event['label']}{detail} · {event['elapsed']}s")
                    status.update(label=f"{event['label']} done...")
                elif kind == "result":
                    result = event["data"]
                elif kind == "error":
                    failure = event["detail"]
        except requests.RequestException as exc:
            failure = f"Could not reach the API at {API_URL}: {exc}"
        except Exception as exc:
            failure = str(exc)

        if failure or result is None:
            status.update(label="Analysis failed", state="error", expanded=True)
        else:
            status.update(label=f"Done in {result['elapsed_seconds']}s", state="complete", expanded=False)

    if failure or result is None:
        st.error(failure or "The API ended the stream without a result.")
        st.stop()

    # Keep the result so it survives Streamlit reruns (filters, radio buttons...)
    st.session_state["result"] = result
    st.session_state["concept_notes"] = {}
    st.session_state["feedback_sent"] = False

# ---------------------------------------------------------------- render
data = st.session_state.get("result")

if not data:
    st.info("Fill in the sidebar and click **Analyze** to get started.")
    st.stop()

plan = data["plan"]
questions = plan.get("questions", [])

for note in data.get("notes", []):
    st.warning(note)

st.subheader(f"{data.get('role', '')} @ {data.get('company', '')}")
if plan.get("summary"):
    st.write(plan["summary"])

# ---- feedback (recorded on the LangSmith trace when tracing is on)
if data.get("run_id"):
    if st.session_state.get("feedback_sent"):
        st.caption("Thanks for the feedback ✔")
    else:
        fb_cols = st.columns([1, 1, 10])
        score = None
        with fb_cols[0]:
            if st.button("👍", key="fb_up", help="This plan is useful"):
                score = 1.0
        with fb_cols[1]:
            if st.button("👎", key="fb_down", help="This plan is not useful"):
                score = 0.0
        if score is not None:
            try:
                requests.post(
                    f"{API_URL}/feedback",
                    json={"run_id": data["run_id"], "key": "user_rating", "score": score},
                    timeout=30,
                )
            except requests.RequestException:
                pass  # feedback is best-effort
            st.session_state["feedback_sent"] = True
            st.rerun()

tab_plan, tab_round, tab_cat, tab_concepts, tab_profile = st.tabs(
    ["📋 Prep plan", "🎯 By round", "🗂️ By category", "📚 Concepts to know", "🧩 Profile & JD gaps"]
)

# ---- Prep plan
with tab_plan:
    steps = plan.get("preparation_plan", [])
    if not steps:
        st.write("No preparation plan was generated.")
    for i, topic in enumerate(steps, 1):
        st.markdown(f"**{i}.** {topic}")
    if data.get("interview_process"):
        st.info(f"Reported interview process: {data['interview_process']}")

# ---- By round
with tab_round:
    if not questions:
        st.write("No questions were generated.")
    else:
        st.caption(
            "Rounds for company-reported questions come from candidates' posts. "
            "Rounds for resume-based questions are our best guess."
        )
        rounds = ordered([q_round(q) for q in questions], ROUND_ORDER)
        choice = st.radio("Show round", ["All"] + rounds, horizontal=True, key="round_filter")

        for rnd in rounds:
            if choice not in ("All", rnd):
                continue
            in_round = [q for q in questions if q_round(q) == rnd]
            st.subheader(f"{ROUND_ICON.get(rnd, '📌')} {rnd} ({len(in_round)})")
            cats = ordered([q["category"] for q in in_round], CATEGORY_ORDER)
            for cat in cats:
                group = sorted((q for q in in_round if q["category"] == cat), key=sort_key)
                st.markdown(f"**{CATEGORY_ICON.get(cat, '•')} {cat}** ({len(group)})")
                for q in group:
                    render_question(q)
            st.divider()

# ---- By category
with tab_cat:
    if not questions:
        st.write("No questions were generated.")
    else:
        cats = ordered([q["category"] for q in questions], CATEGORY_ORDER)
        pick = st.multiselect("Categories", cats, default=cats, key="category_filter")
        for cat in cats:
            if cat not in pick:
                continue
            group = sorted((q for q in questions if q["category"] == cat), key=sort_key)
            st.subheader(f"{CATEGORY_ICON.get(cat, '•')} {cat} ({len(group)})")
            for q in group:
                render_question(q, show_round=True)

# ---- Concepts to know
with tab_concepts:
    notes = st.session_state.setdefault("concept_notes", {})

    missing = data["jd_analysis"].get("missing_skills", [])
    if missing:
        st.markdown("### 🚨 Skill gaps from the job description")
        st.write(", ".join(missing))
        st.divider()

    if not questions:
        st.write("No concepts to show.")
    else:
        # Build {round: {topic: [questions]}} and a global priority list
        by_round = {}
        flat = []
        for rnd in ordered([q_round(q) for q in questions], ROUND_ORDER):
            topics = defaultdict(list)
            for q in questions:
                if q_round(q) == rnd:
                    topics[(q.get("topic") or "").strip() or "Other"].append(q)

            def topic_rank(item):
                name, items = item
                reported = sum(1 for q in items if q.get("frequency"))
                return (-reported, -len(items), name)

            by_round[rnd] = sorted(topics.items(), key=topic_rank)
            flat += [(rnd, name, items) for name, items in by_round[rnd] if name != "Other"]

        st.caption(
            "Click **Explain in detail** on any topic for a full study note written around your own "
            "projects and experience. 🔥 = candidates reported being asked about it."
        )

        n_topics = len(flat)
        if n_topics >= 2:  # a slider needs min < max
            top_n = st.slider("Topics to generate at once", 1, min(10, n_topics), min(5, n_topics), key="bulk_n")
        else:
            top_n = n_topics
        c_a, c_b = st.columns([1, 1])
        with c_a:
            if n_topics and st.button(f"📚 Generate notes for the top {top_n} topics", type="primary"):
                targets = [t for t in flat if note_key(t[0], t[1]) not in notes][:top_n]
                bar = st.progress(0.0, text="Writing study notes...")
                for i, (rnd, name, items) in enumerate(targets, 1):
                    try:
                        notes[note_key(rnd, name)] = fetch_note(
                            name, rnd, [q["question"] for q in items]
                        )
                    except Exception as exc:
                        st.warning(f"Could not generate '{name}': {exc}")
                    bar.progress(i / len(targets), text=f"Done {i}/{len(targets)}: {name}")
                bar.empty()
        with c_b:
            if notes:
                st.download_button(
                    "⬇️ Download study notes (.md)",
                    notes_to_markdown(notes, data.get("company", ""), data.get("role", "")),
                    file_name="study_notes.md",
                    mime="text/markdown",
                )
        st.divider()

        for rnd, topic_items in by_round.items():
            st.subheader(f"{ROUND_ICON.get(rnd, '📌')} {rnd}")
            for name, items in topic_items:
                reported = sum(1 for q in items if q.get("frequency"))
                badge = f"  🔥 reported by candidates ({reported})" if reported else ""
                key = note_key(rnd, name)
                with st.expander(
                    f"{name} — {len(items)} question(s){badge}", expanded=key in notes
                ):
                    st.markdown("**Questions on this topic**")
                    for q in sorted(items, key=sort_key):
                        st.markdown(f"- {q['question']}")
                    if key in notes:
                        st.divider()
                        render_note(notes[key])
                    elif name != "Other":
                        if st.button("📖 Explain in detail", key=f"explain_{key}"):
                            with st.spinner(f"Writing a study note on {name}..."):
                                try:
                                    notes[key] = fetch_note(
                                        name, rnd, [q["question"] for q in items]
                                    )
                                except Exception as exc:
                                    st.error(f"Could not generate the note: {exc}")
                            if key in notes:
                                st.rerun()

# ---- Profile & JD gaps
with tab_profile:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Matched skills**")
        st.write(", ".join(data["jd_analysis"]["matched_skills"]) or "-")
        st.markdown("**Projects found**")
        for p in data["profile"]["projects"]:
            st.markdown(f"- **{p['name']}**: {p['summary']}")
    with c2:
        st.markdown("**Missing skills (prepare these!)**")
        st.write(", ".join(data["jd_analysis"]["missing_skills"]) or "-")
        st.markdown("**Roles**")
        for r in data["profile"]["roles"]:
            st.markdown(f"- {r}")

st.divider()
st.caption(
    f"Run `{str(data.get('run_id', ''))[:8]}` · {data.get('elapsed_seconds', '?')}s · "
    f"LangSmith tracing {'on' if data.get('tracing') else 'off'}"
)
