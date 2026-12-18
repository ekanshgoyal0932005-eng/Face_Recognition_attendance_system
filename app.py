from __future__ import annotations

import json
import os
import random
import shutil
from datetime import datetime, timedelta

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from auth import login_page, update_admin_password
from face_register import delete_student, load_students, register_face_from_bytes, save_students
from mark_attendance import mark_manual_attendance, recognize_and_mark_from_bytes
from train_model import train_recognition_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

st.set_page_config(
    page_title="FaceAttend OS — Biometric Attendance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
if "confidence_threshold" not in st.session_state:
    st.session_state["confidence_threshold"] = 85.0

if not st.session_state["logged_in"]:
    login_page()
    st.stop()

# ---------------- OBSIDIAN BIOMETRIC THEME CSS ----------------

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
}

.stApp {
    background:
        radial-gradient(700px 320px at 10% -4%, rgba(16, 185, 129, 0.08), transparent 70%),
        radial-gradient(540px 260px at 92% 0%, rgba(245, 158, 11, 0.06), transparent 72%),
        #0B0E14;
    color: #F1F5F9;
}

header[data-testid="stHeader"] {
    background: rgba(11, 14, 20, 0.72) !important;
    backdrop-filter: blur(10px);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1240px;
}

[data-testid="stSidebar"] {
    background: #10141D;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}

h1, h2, h3 {
    font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif !important;
    color: #F8FAFC !important;
    letter-spacing: -0.025em;
}

.fa-hero {
    background: linear-gradient(135deg, #131822 0%, #171E2C 100%);
    border: 1px solid rgba(16, 185, 129, 0.24);
    border-radius: 16px;
    padding: 22px 26px;
    margin-bottom: 20px;
    box-shadow: 0 12px 30px -12px rgba(0, 0, 0, 0.55);
    animation: faFadeUp 0.35s ease-out;
}

.fa-badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
}

.fa-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 500;
    border: 1px solid rgba(255, 255, 255, 0.12);
    background: rgba(255, 255, 255, 0.04);
    color: #CBD5E1;
}

.fa-badge-ok {
    border-color: rgba(16, 185, 129, 0.35);
    background: rgba(16, 185, 129, 0.12);
    color: #34D399;
}

.fa-badge-warn {
    border-color: rgba(245, 158, 11, 0.35);
    background: rgba(245, 158, 11, 0.12);
    color: #FBBF24;
}

.fa-hero h1 {
    font-size: 1.65rem;
    margin: 0 0 6px 0;
}

.fa-hero p {
    color: #94A3B8;
    font-size: 0.9rem;
    margin: 0;
}

.fa-kpi {
    background: #131822;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 18px 20px;
    transition: transform 0.18s ease, border-color 0.18s ease;
    animation: faFadeUp 0.4s ease-out;
}

.fa-kpi:hover {
    transform: translateY(-2px);
    border-color: rgba(16, 185, 129, 0.4);
}

.fa-kpi-label {
    font-size: 12px;
    font-weight: 600;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.fa-kpi-val {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.95rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 6px 0 4px 0;
    font-variant-numeric: tabular-nums;
}

.fa-kpi-sub {
    font-size: 12px;
    color: #64748B;
}

.fa-panel-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 4px;
}

.fa-panel-sub {
    font-size: 12.5px;
    color: #94A3B8;
    margin-bottom: 14px;
}

div.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

div.stButton > button:hover {
    transform: translateY(-1px);
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.08);
}

@keyframes faFadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------- DATA & DEMO HELPERS ----------------

ATTENDANCE_PATH = os.path.join(BASE_DIR, "attendance", "attendance.csv")
MODEL_PATH = os.path.join(BASE_DIR, "trainer", "face_model.yml")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")


def load_attendance() -> pd.DataFrame:
    if os.path.exists(ATTENDANCE_PATH):
        try:
            df = pd.read_csv(ATTENDANCE_PATH)
            for col in ("Student ID", "Name", "Date", "Time"):
                if col not in df.columns:
                    df[col] = ""
            return df
        except Exception:
            pass
    return pd.DataFrame(columns=["Student ID", "Name", "Date", "Time"])


def seed_demo_workspace() -> str:
    demo_students = {
        "101": "Aarav Sharma",
        "102": "Ananya Verma",
        "103": "Rohan Patel",
        "104": "Diya Nair",
        "105": "Kabir Mehta",
        "106": "Meera Iyer",
    }
    save_students(demo_students)

    # Seed realistic 14-day attendance history including today
    rng = random.Random(42)
    rows = []
    base_date = datetime.now().date()
    for day_offset in range(13, -1, -1):
        day = (base_date - timedelta(days=day_offset)).strftime("%Y-%m-%d")
        for sid, sname in demo_students.items():
            # Today: 5/6 present; prior days: ~80% attendance
            if day_offset == 0:
                present_today = sid != "106"
            else:
                present_today = rng.random() < 0.82
            if present_today:
                minute = rng.randint(0, 28)
                second = rng.randint(10, 58)
                rows.append(
                    {
                        "Student ID": sid,
                        "Name": sname,
                        "Date": day,
                        "Time": f"09:{minute:02d}:{second:02d}",
                    }
                )

    os.makedirs(os.path.dirname(ATTENDANCE_PATH), exist_ok=True)
    pd.DataFrame(rows).to_csv(ATTENDANCE_PATH, index=False)

    # Generate synthetic normalized grayscale patterns so Model Studio also shows dataset counts
    os.makedirs(DATASET_DIR, exist_ok=True)
    for sid in demo_students:
        folder = os.path.join(DATASET_DIR, sid)
        os.makedirs(folder, exist_ok=True)
        seed_val = int(sid) * 17
        for idx in range(1, 6):
            img = np.full((200, 200), (seed_val + idx * 12) % 200 + 25, dtype=np.uint8)
            cv2.circle(img, (75, 80), 14, 30, -1)
            cv2.circle(img, (125, 80), 14, 30, -1)
            cv2.ellipse(img, (100, 130), (32, 16), 0, 0, 180, 45, 3)
            cv2.imwrite(os.path.join(folder, f"{idx}.jpg"), img)

    train_recognition_model(DATASET_DIR, MODEL_PATH)
    return "Loaded 6 demo students, 14 days of attendance records, and trained the demo LBPH model!"


def reset_workspace() -> None:
    for path in (os.path.join(BASE_DIR, "students.json"), ATTENDANCE_PATH, MODEL_PATH):
        if os.path.exists(path):
            os.remove(path)
    if os.path.isdir(DATASET_DIR):
        shutil.rmtree(DATASET_DIR, ignore_errors=True)


def style_dark_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#CBD5E1", size=12),
        title_font=dict(family="Space Grotesk, sans-serif", color="#F8FAFC", size=15),
        margin=dict(l=16, r=16, t=44, b=16),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)"),
    )
    return fig


students = load_students()
attendance_df = load_attendance()
today = datetime.now().strftime("%Y-%m-%d")
model_ready = os.path.exists(MODEL_PATH)

if not attendance_df.empty and "Date" in attendance_df.columns:
    today_df = attendance_df[attendance_df["Date"].astype(str) == today].copy()
    present_today = int(today_df["Student ID"].astype(str).nunique())
else:
    today_df = pd.DataFrame(columns=["Student ID", "Name", "Date", "Time"])
    present_today = 0

total_students = len(students)
absent_today = max(total_students - present_today, 0)
attendance_rate = round((present_today / total_students) * 100) if total_students else 0


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 8px 4px 12px 4px;">
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1.25rem;font-weight:700;color:#F8FAFC;">
                🛡️ FaceAttend OS
            </div>
            <div style="font-size:12px;color:#64748B;margin-top:2px;">
                Biometric Attendance & Analytics
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Command Dashboard",
            "📷 Live Attendance",
            "👤 Register & Roster",
            "🧠 Model Studio",
            "📊 Analytics",
            "📋 Records & Export",
            "⚙️ System & Security",
        ],
    )

    st.divider()
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Roster", total_students)
    col_s2.metric("Today", f"{attendance_rate}%")

    if model_ready:
        st.success("Model: Ready", icon="✅")
    else:
        st.warning("Model: Untrained", icon="⚠️")

    st.caption(f"Signed in as `{st.session_state.get('admin_user', 'admin')}`")
    if st.button("🚪 Sign Out", use_container_width=True):
        st.session_state["logged_in"] = False
        st.rerun()


# ---------------- HEADER BANNER ----------------

model_badge = (
    '<span class="fa-badge fa-badge-ok">● LBPH MODEL READY</span>'
    if model_ready
    else '<span class="fa-badge fa-badge-warn">● MODEL UNTRAINED</span>'
)

st.markdown(
    f"""
<div class="fa-hero">
    <div class="fa-badge-row">
        {model_badge}
        <span class="fa-badge">ROSTER: {total_students} STUDENTS</span>
        <span class="fa-badge">DATE: {today}</span>
    </div>
    <h1>Biometric Attendance Command Center</h1>
    <p>Browser-native facial registration, OpenCV LBPH model training, automated check-ins, and attendance telemetry.</p>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------- COMMAND DASHBOARD ----------------

if page == "🏠 Command Dashboard":
    if total_students == 0:
        with st.container(border=True):
            c_intro, c_btn = st.columns([3, 1.3])
            c_intro.markdown(
                "**Workspace is empty.** Load realistic demo students and 14-day attendance data to preview charts immediately, or register students via camera."
            )
            if c_btn.button("✨ Load Demo Data", type="primary", use_container_width=True):
                msg = seed_demo_workspace()
                st.toast(msg, icon="✨")
                st.rerun()

    k1, k2, k3, k4 = st.columns(4)
    kpi_items = [
        (k1, "Registered Students", total_students, "Active biometric roster"),
        (k2, "Present Today", present_today, f"Checked in on {today}"),
        (k3, "Absent Today", absent_today, "Remaining unmarked"),
        (k4, "Attendance Rate", f"{attendance_rate}%", "Daily participation"),
    ]
    for col, label, val, sub in kpi_items:
        with col:
            st.markdown(
                f"""
                <div class="fa-kpi">
                    <div class="fa-kpi-label">{label}</div>
                    <div class="fa-kpi-val">{val}</div>
                    <div class="fa-kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    left, right = st.columns([1.45, 1])

    with left:
        with st.container(border=True):
            st.markdown('<div class="fa-panel-title">7-Day Check-In Velocity</div>', unsafe_allow_html=True)
            st.markdown('<div class="fa-panel-sub">Unique students marked present per day.</div>', unsafe_allow_html=True)

            if not attendance_df.empty and "Date" in attendance_df.columns:
                trend_df = attendance_df.copy()
                trend_df["Date"] = pd.to_datetime(trend_df["Date"], errors="coerce")
                trend_df = trend_df.dropna(subset=["Date"])
                if not trend_df.empty:
                    daily = (
                        trend_df.groupby(trend_df["Date"].dt.date)["Student ID"]
                        .nunique()
                        .reset_index()
                        .tail(7)
                    )
                    daily.columns = ["Date", "Present"]
                    fig = px.bar(
                        daily,
                        x="Date",
                        y="Present",
                        color_discrete_sequence=["#10B981"],
                    )
                    fig.update_layout(height=250, showlegend=False)
                    st.plotly_chart(style_dark_chart(fig), use_container_width=True)
                else:
                    st.info("No valid date entries recorded yet.")
            else:
                st.info("Mark attendance or load demo data to populate the 7-day trend.")

        with st.container(border=True):
            st.markdown('<div class="fa-panel-title">Today\'s Live Check-Ins</div>', unsafe_allow_html=True)
            if not today_df.empty:
                st.dataframe(today_df.sort_values(by="Time", ascending=False), use_container_width=True, hide_index=True)
            else:
                st.info("No check-ins recorded today yet.")

    with right:
        with st.container(border=True):
            st.markdown('<div class="fa-panel-title">System Readiness</div>', unsafe_allow_html=True)
            st.markdown('<div class="fa-panel-sub">Pipeline status and daily completion.</div>', unsafe_allow_html=True)

            st.progress(min(attendance_rate, 100) / 100)
            st.caption(f"{present_today} of {total_students} registered students checked in today ({attendance_rate}%).")

            st.markdown(f"- **Students Registered:** `{total_students}`")
            st.markdown(f"- **LBPH Model:** `{'Trained & Active' if model_ready else 'Not Trained'}`")
            st.markdown(f"- **Confidence Threshold:** `{int(st.session_state['confidence_threshold'])}`")

            if st.button("🚀 Re-Train Model Now", use_container_width=True):
                ok, msg = train_recognition_model(DATASET_DIR, MODEL_PATH)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.warning(msg)

        with st.container(border=True):
            st.markdown('<div class="fa-panel-title">Quick Manual Check-In</div>', unsafe_allow_html=True)
            st.markdown('<div class="fa-panel-sub">Fallback attendance logging without camera.</div>', unsafe_allow_html=True)
            if students:
                options = [f"{sid} — {sname}" for sid, sname in sorted(students.items())]
                choice = st.selectbox("Select Student", options, label_visibility="collapsed")
                if st.button("✅ Mark Present Today", type="primary", use_container_width=True):
                    sid, sname = choice.split(" — ", 1)
                    ok, msg = mark_manual_attendance(sid, sname, ATTENDANCE_PATH)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.info(msg)
            else:
                st.caption("Register students or load demo data first.")


# ---------------- LIVE ATTENDANCE ----------------

elif page == "📷 Live Attendance":
    st.subheader("Live Biometric Attendance")
    st.caption("Capture a browser camera snapshot or upload an image to recognize registered students.")

    if not model_ready:
        st.warning("No trained model found yet. Register a student with a photo in '👤 Register & Roster' first (with Auto-train enabled).")

    tab_cam, tab_manual = st.tabs(["📷 Facial Recognition Check-In", "✍️ Manual Check-In"])

    with tab_cam:
        col_cap, col_res = st.columns([1.1, 1])
        with col_cap:
            with st.container(border=True):
                cam_snap = st.camera_input("Capture Check-In Snapshot")
                upload_snap = st.file_uploader(
                    "Or upload a photo",
                    type=["jpg", "jpeg", "png"],
                    key="att_upload",
                )
                active_img = cam_snap or upload_snap
                run_recog = st.button("✅ Recognize & Mark Present", type="primary", use_container_width=True)

        with col_res:
            with st.container(border=True):
                st.markdown('<div class="fa-panel-title">Verification Output</div>', unsafe_allow_html=True)
                if run_recog:
                    if active_img is None:
                        st.warning("Capture a webcam photo or upload an image first.")
                    else:
                        with st.spinner("Detecting face and matching against LBPH model..."):
                            ok, msg, annotated_rgb, matches = recognize_and_mark_from_bytes(
                                active_img.getvalue(),
                                model_path=MODEL_PATH,
                                students_file=os.path.join(BASE_DIR, "students.json"),
                                attendance_file=ATTENDANCE_PATH,
                                confidence_threshold=float(st.session_state["confidence_threshold"]),
                            )
                        if annotated_rgb is not None:
                            st.image(annotated_rgb, caption="Detected Faces & Confidence", use_container_width=True)
                        if ok:
                            st.success(msg)
                            for m in matches:
                                st.caption(f"• **{m['name']}** (ID `{m['student_id']}`) — Match `{m['match_pct']}%` (LBPH dist `{m['confidence']}`)")
                        else:
                            st.warning(msg)
                else:
                    st.info("Your annotated recognition result will appear here.")

    with tab_manual:
        with st.container(border=True):
            if not students:
                st.info("No students registered yet.")
            else:
                options = [f"{sid} — {sname}" for sid, sname in sorted(students.items())]
                selected = st.selectbox("Student", options)
                if st.button("Mark Selected Student Present", type="primary"):
                    sid, sname = selected.split(" — ", 1)
                    ok, msg = mark_manual_attendance(sid, sname, ATTENDANCE_PATH)
                    if ok:
                        st.success(msg)
                    else:
                        st.info(msg)


# ---------------- REGISTER & ROSTER ----------------

elif page == "👤 Register & Roster":
    st.subheader("Student Registration & Roster")
    st.caption("Enroll students via browser camera or photo upload, and manage existing biometric profiles.")

    col_reg, col_list = st.columns([1.15, 1])

    with col_reg:
        with st.container(border=True):
            st.markdown('<div class="fa-panel-title">Enroll New Student</div>', unsafe_allow_html=True)
            student_id = st.text_input("Numeric Student ID", placeholder="e.g. 107")
            name = st.text_input("Full Name", placeholder="e.g. Priya Sharma")
            cam_photo = st.camera_input("📸 Capture Face Photo")
            up_photo = st.file_uploader(
                "Or upload 1+ clear face photos",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key="reg_upload",
            )
            auto_train = st.checkbox("Auto-train recognition model immediately after saving", value=True)

            if st.button("📸 Register Student", type="primary", use_container_width=True):
                images = []
                if cam_photo is not None:
                    images.append(cam_photo.getvalue())
                if up_photo:
                    images.extend(item.getvalue() for item in up_photo)

                if not student_id.strip().isdigit() or not name.strip():
                    st.error("Enter a valid numeric Student ID and full name.")
                elif not images:
                    st.warning("Capture a camera photo or upload at least one clear face image.")
                else:
                    with st.spinner("Normalizing face samples..."):
                        ok, msg = register_face_from_bytes(
                            student_id.strip(),
                            name.strip(),
                            images,
                            students_file=os.path.join(BASE_DIR, "students.json"),
                            dataset_root=DATASET_DIR,
                        )
                    if ok:
                        st.success(msg)
                        if auto_train:
                            t_ok, t_msg = train_recognition_model(DATASET_DIR, MODEL_PATH)
                            if t_ok:
                                st.info(t_msg)
                            else:
                                st.warning(t_msg)
                        st.balloons()
                        st.rerun()
                    else:
                        st.error(msg)

    with col_list:
        with st.container(border=True):
            st.markdown('<div class="fa-panel-title">Registered Student Roster</div>', unsafe_allow_html=True)
            if not students:
                st.info("No students registered yet.")
            else:
                roster_rows = []
                for sid, sname in sorted(students.items()):
                    folder = os.path.join(DATASET_DIR, sid)
                    sample_count = len(os.listdir(folder)) if os.path.isdir(folder) else 0
                    roster_rows.append({"ID": sid, "Name": sname, "Face Samples": sample_count})

                st.dataframe(pd.DataFrame(roster_rows), use_container_width=True, hide_index=True)

                del_target = st.selectbox(
                    "Remove student",
                    [f"{sid} — {sname}" for sid, sname in sorted(students.items())],
                )
                if st.button("🗑️ Remove Selected Student", use_container_width=True):
                    del_id = del_target.split(" — ", 1)[0]
                    ok, msg = delete_student(
                        del_id,
                        students_file=os.path.join(BASE_DIR, "students.json"),
                        dataset_root=DATASET_DIR,
                    )
                    if ok:
                        st.toast(msg)
                        if students and len(students) > 1:
                            train_recognition_model(DATASET_DIR, MODEL_PATH)
                        elif os.path.exists(MODEL_PATH):
                            os.remove(MODEL_PATH)
                        st.rerun()
                    else:
                        st.error(msg)


# ---------------- MODEL STUDIO ----------------

elif page == "🧠 Model Studio":
    st.subheader("LBPH Model Studio")
    st.caption("Inspect training dataset readiness and re-train the OpenCV facial recognizer.")

    sample_total = 0
    student_dirs = 0
    if os.path.isdir(DATASET_DIR):
        for sid in os.listdir(DATASET_DIR):
            p = os.path.join(DATASET_DIR, sid)
            if os.path.isdir(p) and sid.isdigit():
                student_dirs += 1
                sample_total += len(os.listdir(p))

    c1, c2, c3 = st.columns(3)
    c1.metric("Enrolled Identities", student_dirs)
    c2.metric("Normalized Face Samples", sample_total)
    model_size = f"{round(os.path.getsize(MODEL_PATH) / 1024, 1)} KB" if model_ready else "Not built"
    c3.metric("Model Artifact", model_size)

    with st.container(border=True):
        st.markdown('<div class="fa-panel-title">Training Pipeline</div>', unsafe_allow_html=True)
        st.write("Equalizes histogram lighting across all student samples and compiles `trainer/face_model.yml`.")
        if st.button("🚀 Train / Rebuild Recognition Model", type="primary", use_container_width=True):
            with st.spinner("Training OpenCV LBPH recognizer..."):
                ok, msg = train_recognition_model(DATASET_DIR, MODEL_PATH)
            if ok:
                st.success(msg)
                st.balloons()
                st.rerun()
            else:
                st.warning(msg)


# ---------------- ANALYTICS ----------------

elif page == "📊 Analytics":
    st.subheader("Attendance Telemetry & Analytics")
    st.caption("Daily, weekly, monthly, and per-student participation breakdown.")

    if attendance_df.empty:
        st.info("No attendance records yet. Mark attendance or load demo data from the Dashboard.")
    else:
        df = attendance_df.copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])

        if df.empty:
            st.info("No valid attendance dates found.")
        else:
            total_days = max(df["Date"].dt.date.nunique(), 1)
            avg_daily = round(df.groupby(df["Date"].dt.date)["Student ID"].nunique().mean(), 1)

            m1, m2, m3 = st.columns(3)
            m1.metric("Tracked Days", total_days)
            m2.metric("Total Check-Ins", len(df))
            m3.metric("Avg Daily Present", avg_daily)

            c_left, c_right = st.columns(2)
            with c_left:
                daily = df.groupby(df["Date"].dt.date)["Student ID"].nunique().reset_index()
                daily.columns = ["Date", "Students Present"]
                fig1 = px.bar(daily, x="Date", y="Students Present", title="Daily Attendance", color_discrete_sequence=["#10B981"])
                st.plotly_chart(style_dark_chart(fig1), use_container_width=True)

            with c_right:
                df["Week"] = df["Date"].dt.to_period("W").astype(str)
                weekly = df.groupby("Week")["Student ID"].nunique().reset_index()
                weekly.columns = ["Week", "Students Present"]
                fig2 = px.line(weekly, x="Week", y="Students Present", markers=True, title="Weekly Attendance Trend", color_discrete_sequence=["#F59E0B"])
                st.plotly_chart(style_dark_chart(fig2), use_container_width=True)

            student_stats = df.groupby(["Student ID", "Name"]).size().reset_index(name="Days Present")
            student_stats["Attendance %"] = (student_stats["Days Present"] / total_days * 100).round(1)
            student_stats = student_stats.sort_values(by="Attendance %", ascending=False)

            fig3 = px.bar(
                student_stats,
                x="Name",
                y="Attendance %",
                title="Student-Wise Attendance Percentage",
                color="Attendance %",
                color_continuous_scale=["#F59E0B", "#10B981"],
            )
            st.plotly_chart(style_dark_chart(fig3), use_container_width=True)

            st.subheader("Student Summary Table")
            st.dataframe(student_stats, use_container_width=True, hide_index=True)


# ---------------- RECORDS & EXPORT ----------------

elif page == "📋 Records & Export":
    st.subheader("Attendance Records & CSV Export")
    st.caption("Filter attendance logs by student or date and download verified reports.")

    if attendance_df.empty:
        st.info("No attendance records found yet.")
    else:
        f1, f2 = st.columns([2, 1])
        search = f1.text_input("🔍 Search by Student Name or ID", placeholder="e.g. Aarav or 101")
        dates = sorted(attendance_df["Date"].astype(str).unique().tolist(), reverse=True)
        date_filter = f2.selectbox("Filter by Date", ["All Dates"] + dates)

        filtered = attendance_df.copy()
        if search.strip():
            q = search.strip()
            filtered = filtered[
                filtered["Name"].astype(str).str.contains(q, case=False, na=False)
                | filtered["Student ID"].astype(str).str.contains(q, case=False, na=False)
            ]
        if date_filter != "All Dates":
            filtered = filtered[filtered["Date"].astype(str) == date_filter]

        filtered = filtered.sort_values(by=["Date", "Time"], ascending=False)
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        st.download_button(
            "⬇ Download Filtered Attendance CSV",
            filtered.to_csv(index=False),
            f"attendance_report_{today}.csv",
            "text/csv",
            type="primary",
            use_container_width=True,
        )


# ---------------- SYSTEM & SECURITY ----------------

elif page == "⚙️ System & Security":
    st.subheader("System & Security Settings")
    st.caption("Tune recognition sensitivity, manage demo data, or update admin credentials.")

    col_left, col_right = st.columns(2)

    with col_left:
        with st.container(border=True):
            st.markdown('<div class="fa-panel-title">Recognition Sensitivity</div>', unsafe_allow_html=True)
            threshold = st.slider(
                "LBPH Distance Threshold (higher = more lenient matching)",
                min_value=50,
                max_value=120,
                value=int(st.session_state["confidence_threshold"]),
                step=5,
            )
            st.session_state["confidence_threshold"] = float(threshold)

            st.divider()
            st.markdown('<div class="fa-panel-title">Demo & Workspace Data</div>', unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            if b1.button("✨ Load Demo Data", use_container_width=True):
                st.toast(seed_demo_workspace(), icon="✨")
                st.rerun()
            if b2.button("🗑️ Reset All Data", use_container_width=True):
                reset_workspace()
                st.toast("Workspace data cleared.")
                st.rerun()

    with col_right:
        with st.container(border=True):
            st.markdown('<div class="fa-panel-title">Change Admin Password</div>', unsafe_allow_html=True)
            with st.form("change_pw_form"):
                curr_pw = st.text_input("Current Password", type="password")
                new_pw = st.text_input("New Password (min 6 chars)", type="password")
                confirm_pw = st.text_input("Confirm New Password", type="password")
                if st.form_submit_button("Update Password", type="primary", use_container_width=True):
                    if new_pw != confirm_pw:
                        st.error("New passwords do not match.")
                    else:
                        ok, msg = update_admin_password(curr_pw, new_pw)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)
