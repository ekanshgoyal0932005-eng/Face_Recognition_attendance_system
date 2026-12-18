import hashlib
import json
import os
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AUTH_FILE = os.path.join(BASE_DIR, "admin.json")


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def _ensure_admin_file() -> dict:
    if not os.path.exists(AUTH_FILE):
        default_admin = {
            "username": "admin",
            "password": hash_password("admin123"),
        }
        with open(AUTH_FILE, "w", encoding="utf-8") as file:
            json.dump(default_admin, file, indent=2)
        return default_admin

    with open(AUTH_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def check_login(username: str, password: str) -> bool:
    admin = _ensure_admin_file()
    return (
        username.strip() == admin.get("username")
        and hash_password(password) == admin.get("password")
    )


def update_admin_password(current_password: str, new_password: str) -> tuple[bool, str]:
    admin = _ensure_admin_file()
    if hash_password(current_password) != admin.get("password"):
        return False, "Current password is incorrect."
    if len(new_password.strip()) < 6:
        return False, "New password must be at least 6 characters."

    admin["password"] = hash_password(new_password.strip())
    with open(AUTH_FILE, "w", encoding="utf-8") as file:
        json.dump(admin, file, indent=2)
    return True, "Admin password updated successfully."


def login_page() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(620px 320px at 15% 5%, rgba(16, 185, 129, 0.10), transparent 70%),
                radial-gradient(520px 280px at 85% 0%, rgba(245, 158, 11, 0.08), transparent 72%),
                #0B0E14;
        }
        .login-brand {
            text-align: center;
            margin: 1.5rem auto 1.25rem auto;
            max-width: 440px;
        }
        .login-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 5px 12px;
            border-radius: 999px;
            border: 1px solid rgba(16, 185, 129, 0.28);
            background: rgba(16, 185, 129, 0.10);
            color: #34D399;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 12px;
        }
        .login-title {
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #F8FAFC;
            margin: 0;
        }
        .login-sub {
            color: #94A3B8;
            font-size: 0.9rem;
            margin-top: 6px;
        }
        </style>
        <div class="login-brand">
            <div class="login-pill">Biometric Attendance Platform</div>
            <h1 class="login-title">FaceAttend OS</h1>
            <p class="login-sub">Sign in to manage student rosters, train LBPH models, and track attendance telemetry.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns([1, 1.35, 1])
    with center:
        with st.container(border=True):
            st.subheader("Administrator Sign In")
            with st.form("login_form"):
                username = st.text_input("Username", placeholder="admin")
                password = st.text_input("Password", type="password", placeholder="••••••••")
                submitted = st.form_submit_button("Sign In to Console", type="primary", use_container_width=True)

                if submitted:
                    if check_login(username, password):
                        st.session_state["logged_in"] = True
                        st.session_state["admin_user"] = username.strip()
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

            st.caption("Default workspace credentials: `admin` / `admin123` (changeable in System & Security).")
