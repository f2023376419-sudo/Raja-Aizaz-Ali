"""
AI-Powered Intrusion Detection System — Streamlit Dashboard
Deployable on Streamlit Cloud (no live packet capture required).
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import warnings
import random
import time
from datetime import datetime
import os

warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI-Powered IDS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@400;500;600;700&display=swap');

  :root {
    --bg: #0b1120;
    --card: #111c2e;
    --border: #1e3050;
    --green: #00e676;
    --red: #ff1744;
    --amber: #ffb300;
    --purple: #b388ff;
    --orange: #ff5722;
    --blue: #2979ff;
    --text: #e2e8f0;
    --sub: #94a3b8;
    --mono: 'JetBrains Mono', monospace;
  }

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .stApp { background: var(--bg); color: var(--text); }

  /* Sidebar */
  [data-testid="stSidebar"] { background: #0a1525 !important; border-right: 1px solid var(--border); }

  /* Metric cards */
  [data-testid="stMetric"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 20px;
  }
  [data-testid="stMetricLabel"] { color: var(--sub) !important; font-size: 12px !important; text-transform: uppercase; letter-spacing: .08em; }
  [data-testid="stMetricValue"] { color: var(--text) !important; font-family: var(--mono); font-size: 2rem !important; }

  /* Alert badges */
  .badge { display:inline-block; padding:3px 10px; border-radius:20px; font-size:12px; font-weight:600; font-family:var(--mono); }
  .badge-dos    { background:#ff174422; color:#ff1744; border:1px solid #ff174455; }
  .badge-normal { background:#00e67622; color:#00e676; border:1px solid #00e67655; }
  .badge-probe  { background:#ffb30022; color:#ffb300; border:1px solid #ffb30055; }
  .badge-r2l    { background:#b388ff22; color:#b388ff; border:1px solid #b388ff55; }
  .badge-u2r    { background:#ff572222; color:#ff5722; border:1px solid #ff572255; }

  /* Alert cards */
  .alert-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 8px;
  }
  .alert-card.threat { border-left: 3px solid var(--red); }
  .alert-card.normal { border-left: 3px solid var(--green); }

  /* Section headers */
  .section-hdr {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: .12em;
    color: var(--sub);
    margin: 24px 0 10px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 6px;
  }

  /* Prob bars */
  .prob-row { display:flex; align-items:center; gap:10px; margin:5px 0; font-size:13px; }
  .prob-lbl { width:60px; color:var(--sub); font-family:var(--mono); }
  .prob-bar { flex:1; height:8px; background:#1e3050; border-radius:4px; overflow:hidden; }
  .prob-fill { height:100%; border-radius:4px; }
  .prob-pct  { width:44px; text-align:right; color:var(--text); font-family:var(--mono); }

  /* Terminal */
  .terminal {
    background: #060e1a;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.7;
    color: #64ffda;
    max-height: 260px;
    overflow-y: auto;
  }
  .term-warn { color: var(--amber); }
  .term-threat { color: var(--red); }

  /* Buttons */
  .stButton>button {
    background: linear-gradient(135deg, #1a3a6e, #0d2347);
    border: 1px solid var(--blue);
    color: #fff;
    border-radius: 8px;
    font-weight: 600;
    transition: all .2s;
  }
  .stButton>button:hover { background: linear-gradient(135deg, #2979ff33, #1a3a6e); border-color: var(--blue); }

  /* selectbox / text_input */
  .stSelectbox>div>div, .stNumberInput>div>div>input {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
  }

  /* Slider */
  .stSlider>div>div>div>div { background: var(--blue) !important; }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] { background: #0a1525; border-bottom: 1px solid var(--border); }
  .stTabs [data-baseweb="tab"] { color: var(--sub); font-weight: 500; }
  .stTabs [aria-selected="true"] { color: var(--text) !important; border-bottom-color: var(--blue) !important; }

  /* Dataframe */
  .stDataFrame { border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }

  /* Hide Streamlit chrome */
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 1.2rem; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    'duration', 'protocol_type_enc', 'service_enc', 'flag_enc',
    'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
    'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
    'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
    'num_access_files', 'is_guest_login', 'count', 'srv_count',
    'serror_rate', 'rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_serror_rate', 'dst_host_rerror_rate',
]

CLASS_COLORS = {
    'DoS':    '#ff1744',
    'Normal': '#00e676',
    'Probe':  '#ffb300',
    'R2L':    '#b388ff',
    'U2R':    '#ff5722',
}
CLASS_ICONS = {
    'DoS': '🔴', 'Normal': '🟢', 'Probe': '🟡', 'R2L': '🟣', 'U2R': '🟠'
}

ATTACK_SCENARIOS = {
    "SYN Flood (DoS)": {
        "desc": "High-volume TCP SYN flood — exhausts connection table",
        "expected": "DoS",
        "features": {
            'duration': 0.0, 'protocol_type': 'tcp', 'service': 'http', 'flag': 'S0',
            'src_bytes': 0, 'dst_bytes': 0, 'land': 0, 'wrong_fragment': 0,
            'urgent': 0, 'hot': 0, 'num_failed_logins': 0, 'logged_in': 0,
            'num_compromised': 0, 'root_shell': 0, 'su_attempted': 0,
            'num_root': 0, 'num_file_creations': 0, 'num_shells': 0,
            'num_access_files': 0, 'is_guest_login': 0, 'count': 511, 'srv_count': 511,
            'serror_rate': 1.0, 'rerror_rate': 0.0, 'same_srv_rate': 1.0, 'diff_srv_rate': 0.0,
            'dst_host_count': 255, 'dst_host_srv_count': 255,
            'dst_host_same_srv_rate': 1.0, 'dst_host_serror_rate': 1.0, 'dst_host_rerror_rate': 0.0,
        }
    },
    "Smurf Attack (DoS)": {
        "desc": "ICMP broadcast amplification — overwhelms target",
        "expected": "DoS",
        "features": {
            'duration': 0.0, 'protocol_type': 'icmp', 'service': 'other', 'flag': 'SF',
            'src_bytes': 1032, 'dst_bytes': 0, 'land': 0, 'wrong_fragment': 0,
            'urgent': 0, 'hot': 0, 'num_failed_logins': 0, 'logged_in': 0,
            'num_compromised': 0, 'root_shell': 0, 'su_attempted': 0,
            'num_root': 0, 'num_file_creations': 0, 'num_shells': 0,
            'num_access_files': 0, 'is_guest_login': 0, 'count': 511, 'srv_count': 511,
            'serror_rate': 0.0, 'rerror_rate': 0.0, 'same_srv_rate': 1.0, 'diff_srv_rate': 0.0,
            'dst_host_count': 255, 'dst_host_srv_count': 255,
            'dst_host_same_srv_rate': 1.0, 'dst_host_serror_rate': 0.0, 'dst_host_rerror_rate': 0.0,
        }
    },
    "Port Scan (Probe)": {
        "desc": "Systematic port sweep to map open services",
        "expected": "Probe",
        "features": {
            'duration': 0.0, 'protocol_type': 'tcp', 'service': 'other', 'flag': 'REJ',
            'src_bytes': 0, 'dst_bytes': 0, 'land': 0, 'wrong_fragment': 0,
            'urgent': 0, 'hot': 0, 'num_failed_logins': 0, 'logged_in': 0,
            'num_compromised': 0, 'root_shell': 0, 'su_attempted': 0,
            'num_root': 0, 'num_file_creations': 0, 'num_shells': 0,
            'num_access_files': 0, 'is_guest_login': 0, 'count': 40, 'srv_count': 14,
            'serror_rate': 0.0, 'rerror_rate': 0.95, 'same_srv_rate': 0.35, 'diff_srv_rate': 0.65,
            'dst_host_count': 255, 'dst_host_srv_count': 24,
            'dst_host_same_srv_rate': 0.09, 'dst_host_serror_rate': 0.0, 'dst_host_rerror_rate': 0.94,
        }
    },
    "Nmap Scan (Probe)": {
        "desc": "Stealth OS fingerprinting and service discovery",
        "expected": "Probe",
        "features": {
            'duration': 0.0, 'protocol_type': 'tcp', 'service': 'other', 'flag': 'S0',
            'src_bytes': 0, 'dst_bytes': 0, 'land': 0, 'wrong_fragment': 0,
            'urgent': 0, 'hot': 0, 'num_failed_logins': 0, 'logged_in': 0,
            'num_compromised': 0, 'root_shell': 0, 'su_attempted': 0,
            'num_root': 0, 'num_file_creations': 0, 'num_shells': 0,
            'num_access_files': 0, 'is_guest_login': 0, 'count': 3, 'srv_count': 3,
            'serror_rate': 0.0, 'rerror_rate': 0.0, 'same_srv_rate': 1.0, 'diff_srv_rate': 0.0,
            'dst_host_count': 255, 'dst_host_srv_count': 3,
            'dst_host_same_srv_rate': 0.01, 'dst_host_serror_rate': 0.0, 'dst_host_rerror_rate': 0.0,
        }
    },
    "SSH Brute Force (R2L)": {
        "desc": "Repeated SSH login attempts with credential stuffing",
        "expected": "R2L",
        "features": {
            'duration': 0.08, 'protocol_type': 'tcp', 'service': 'ssh', 'flag': 'SF',
            'src_bytes': 2200, 'dst_bytes': 2400, 'land': 0, 'wrong_fragment': 0,
            'urgent': 0, 'hot': 0, 'num_failed_logins': 5, 'logged_in': 0,
            'num_compromised': 0, 'root_shell': 0, 'su_attempted': 0,
            'num_root': 0, 'num_file_creations': 0, 'num_shells': 0,
            'num_access_files': 0, 'is_guest_login': 0, 'count': 18, 'srv_count': 18,
            'serror_rate': 0.0, 'rerror_rate': 0.0, 'same_srv_rate': 1.0, 'diff_srv_rate': 0.0,
            'dst_host_count': 45, 'dst_host_srv_count': 45,
            'dst_host_same_srv_rate': 1.0, 'dst_host_serror_rate': 0.0, 'dst_host_rerror_rate': 0.0,
        }
    },
    "FTP Data Exfil (R2L)": {
        "desc": "Unauthorized FTP file theft from remote host",
        "expected": "R2L",
        "features": {
            'duration': 299.0, 'protocol_type': 'tcp', 'service': 'ftp', 'flag': 'SF',
            'src_bytes': 1000, 'dst_bytes': 9800, 'land': 0, 'wrong_fragment': 0,
            'urgent': 0, 'hot': 0, 'num_failed_logins': 1, 'logged_in': 1,
            'num_compromised': 0, 'root_shell': 0, 'su_attempted': 0,
            'num_root': 0, 'num_file_creations': 5, 'num_shells': 0,
            'num_access_files': 0, 'is_guest_login': 0, 'count': 5, 'srv_count': 5,
            'serror_rate': 0.0, 'rerror_rate': 0.0, 'same_srv_rate': 1.0, 'diff_srv_rate': 0.0,
            'dst_host_count': 12, 'dst_host_srv_count': 12,
            'dst_host_same_srv_rate': 1.0, 'dst_host_serror_rate': 0.0, 'dst_host_rerror_rate': 0.0,
        }
    },
    "Buffer Overflow (U2R)": {
        "desc": "Local privilege escalation via memory corruption exploit",
        "expected": "U2R",
        "features": {
            'duration': 0.0, 'protocol_type': 'tcp', 'service': 'telnet', 'flag': 'SF',
            'src_bytes': 1408, 'dst_bytes': 1062, 'land': 0, 'wrong_fragment': 0,
            'urgent': 0, 'hot': 4, 'num_failed_logins': 0, 'logged_in': 1,
            'num_compromised': 0, 'root_shell': 1, 'su_attempted': 1,
            'num_root': 5, 'num_file_creations': 3, 'num_shells': 0,
            'num_access_files': 0, 'is_guest_login': 0, 'count': 1, 'srv_count': 1,
            'serror_rate': 0.0, 'rerror_rate': 0.0, 'same_srv_rate': 1.0, 'diff_srv_rate': 0.0,
            'dst_host_count': 4, 'dst_host_srv_count': 3,
            'dst_host_same_srv_rate': 0.75, 'dst_host_serror_rate': 0.0, 'dst_host_rerror_rate': 0.0,
        }
    },
    "Rootkit Install (U2R)": {
        "desc": "Persistent backdoor installation with root privileges",
        "expected": "U2R",
        "features": {
            'duration': 0.0, 'protocol_type': 'tcp', 'service': 'telnet', 'flag': 'SF',
            'src_bytes': 2300, 'dst_bytes': 4800, 'land': 0, 'wrong_fragment': 0,
            'urgent': 0, 'hot': 6, 'num_failed_logins': 0, 'logged_in': 1,
            'num_compromised': 0, 'root_shell': 1, 'su_attempted': 1,
            'num_root': 15, 'num_file_creations': 8, 'num_shells': 1,
            'num_access_files': 2, 'is_guest_login': 0, 'count': 1, 'srv_count': 1,
            'serror_rate': 0.0, 'rerror_rate': 0.0, 'same_srv_rate': 1.0, 'diff_srv_rate': 0.0,
            'dst_host_count': 4, 'dst_host_srv_count': 3,
            'dst_host_same_srv_rate': 0.75, 'dst_host_serror_rate': 0.0, 'dst_host_rerror_rate': 0.0,
        }
    },
    "Normal Web Traffic": {
        "desc": "Standard HTTP session — legitimate user browsing",
        "expected": "Normal",
        "features": {
            'duration': 0.11, 'protocol_type': 'tcp', 'service': 'http', 'flag': 'SF',
            'src_bytes': 23200, 'dst_bytes': 10870, 'land': 0, 'wrong_fragment': 0,
            'urgent': 0, 'hot': 0, 'num_failed_logins': 0, 'logged_in': 0,
            'num_compromised': 0, 'root_shell': 0, 'su_attempted': 0,
            'num_root': 0, 'num_file_creations': 0, 'num_shells': 0,
            'num_access_files': 0, 'is_guest_login': 0, 'count': 8, 'srv_count': 8,
            'serror_rate': 0.0, 'rerror_rate': 0.0, 'same_srv_rate': 1.0, 'diff_srv_rate': 0.0,
            'dst_host_count': 23, 'dst_host_srv_count': 23,
            'dst_host_same_srv_rate': 1.0, 'dst_host_serror_rate': 0.0, 'dst_host_rerror_rate': 0.0,
        }
    },
}

FALLBACK_REPORTS = {
    "DoS": """**THREAT SUMMARY**
A Denial-of-Service attack was detected targeting network resources. The traffic pattern indicates an attempt to exhaust server capacity through high-volume requests.

**SEVERITY:** HIGH

**ATTACK MECHANISM**
The attacker is sending massive volumes of packets to overwhelm the target system. This prevents legitimate users from accessing services by consuming all available bandwidth or connection slots.

**EVIDENCE**
• Extremely high connection count (serror_rate ≥ 0.9)
• Zero destination bytes — server cannot respond
• TCP SYN flag set without completing handshake
• Source/destination byte asymmetry

**IMMEDIATE ACTIONS**
1. Enable rate limiting on affected network interface
2. Block source IP at perimeter firewall
3. Activate DDoS mitigation (blackhole routing / scrubbing)

**RECOMMENDATIONS**
• Deploy upstream traffic scrubbing service
• Configure SYN cookies on all exposed services""",

    "Probe": """**THREAT SUMMARY**
Network reconnaissance activity detected. An attacker is systematically scanning the network to discover hosts, open ports, and running services.

**SEVERITY:** MEDIUM

**ATTACK MECHANISM**
The attacker uses automated tools (Nmap, masscan) to send probe packets to multiple ports and hosts. High rejection rates and diverse service targeting are the key indicators.

**EVIDENCE**
• High diff_srv_rate — scanning different services
• High rerror_rate — many rejected connections
• Low src_bytes and zero dst_bytes
• Multiple destination hosts / services in short window

**IMMEDIATE ACTIONS**
1. Block source IP immediately at firewall
2. Review what services are exposed on scanned ports
3. Enable IDS alerting for scan patterns

**RECOMMENDATIONS**
• Implement network segmentation to limit blast radius
• Deploy honeypot/deception technology to detect future scans""",

    "R2L": """**THREAT SUMMARY**
Remote-to-Local attack detected — an external attacker is attempting to gain unauthorized local access to the target system.

**SEVERITY:** HIGH

**ATTACK MECHANISM**
The attacker exploits authentication weaknesses by brute-forcing credentials or abusing service vulnerabilities to obtain a local shell or extract sensitive data.

**EVIDENCE**
• Multiple failed login attempts (num_failed_logins > 0)
• Data bytes without successful authentication
• Service targeting (SSH/FTP/Telnet)
• Repeated attempts from same source

**IMMEDIATE ACTIONS**
1. Block source IP and all related subnets
2. Reset credentials for targeted accounts
3. Enable multi-factor authentication on all remote services

**RECOMMENDATIONS**
• Replace password auth with SSH key-based authentication
• Implement fail2ban or equivalent login throttling""",

    "U2R": """**THREAT SUMMARY**
User-to-Root privilege escalation detected — an attacker with existing local access is attempting to obtain root/administrator privileges.

**SEVERITY:** CRITICAL

**ATTACK MECHANISM**
The attacker exploits local vulnerabilities (buffer overflows, sudo misconfigurations, or kernel exploits) to escalate from a regular user account to full system control.

**EVIDENCE**
• root_shell = 1 — root shell was obtained
• su_attempted = 1 — privilege escalation attempted
• Elevated num_root and hot indicators
• File creation activity during session

**IMMEDIATE ACTIONS**
1. **ISOLATE** the affected system from the network immediately
2. Kill all active sessions from the compromised account
3. Initiate incident response — system is fully compromised

**RECOMMENDATIONS**
• Apply all pending OS and kernel security patches
• Audit sudo rules and SUID/SGID binaries""",

    "Normal": """**TRAFFIC ASSESSMENT**
This connection matches normal network activity patterns.

**SEVERITY:** NONE

**ANALYSIS**
Traffic characteristics are consistent with legitimate user activity. Connection duration, byte counts, and flag patterns all fall within expected ranges for this service type.

**VERDICT:** No action required."""
}

# ── Load models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    base = os.path.dirname(os.path.abspath(__file__))
    try:
        model      = joblib.load(os.path.join(base, 'best_ids_model.joblib'))
        scaler     = joblib.load(os.path.join(base, 'scaler.joblib'))
        le_dict    = joblib.load(os.path.join(base, 'le_dict.joblib'))
        class_names = joblib.load(os.path.join(base, 'class_names.joblib'))
        return model, scaler, le_dict, class_names, True
    except Exception as e:
        return None, None, {}, ['DoS','Normal','Probe','R2L','U2R'], False

model, scaler, le_dict, class_names, model_loaded = load_models()

# ── Predict function ──────────────────────────────────────────────────────────
def predict(features: dict):
    enc = features.copy()
    for col in ['protocol_type', 'service', 'flag']:
        if col in le_dict:
            try:
                enc[col + '_enc'] = le_dict[col].transform([str(features.get(col, 'tcp'))])[0]
            except ValueError:
                enc[col + '_enc'] = 0
        else:
            enc[col + '_enc'] = 0
    fvec = np.array([[enc.get(f, 0) for f in FEATURE_COLS]])
    fvec_scaled = scaler.transform(fvec)
    pred_idx = model.predict(fvec_scaled)[0]
    probas   = model.predict_proba(fvec_scaled)[0]
    return class_names[pred_idx], float(probas[pred_idx]), dict(zip(class_names, [float(p) for p in probas]))

# ── Session state ─────────────────────────────────────────────────────────────
if 'alerts' not in st.session_state:
    st.session_state.alerts = []
if 'total' not in st.session_state:
    st.session_state.total = 0
if 'counts' not in st.session_state:
    st.session_state.counts = {c: 0 for c in ['DoS', 'Normal', 'Probe', 'R2L', 'U2R']}
if 'terminal_log' not in st.session_state:
    st.session_state.terminal_log = [
        "🛡  AI-Powered IDS — Online",
        "✅ Model loaded: DecisionTreeClassifier",
        "✅ 5 attack classes: DoS | Normal | Probe | R2L | U2R",
        "⏳ Waiting for traffic analysis…",
    ]

def add_alert(scenario_name, cls, conf, probas, desc):
    src_ips = ['192.168.1.' + str(random.randint(2, 254)),
               '10.0.0.' + str(random.randint(2, 100)),
               '172.16.' + str(random.randint(0,15)) + '.' + str(random.randint(2,254))]
    dst_ips = ['10.0.0.1', '10.0.0.5', '192.168.0.1']
    alert = {
        'id': st.session_state.total + 1,
        'time': datetime.now().strftime('%H:%M:%S'),
        'scenario': scenario_name,
        'class': cls,
        'confidence': conf,
        'probas': probas,
        'desc': desc,
        'src': random.choice(src_ips),
        'dst': random.choice(dst_ips),
        'threat': cls != 'Normal',
        'report': FALLBACK_REPORTS.get(cls, ''),
    }
    st.session_state.alerts.insert(0, alert)
    st.session_state.total += 1
    st.session_state.counts[cls] = st.session_state.counts.get(cls, 0) + 1

    icon = CLASS_ICONS.get(cls, '⚪')
    log_line = f"{icon} [{alert['time']}] {cls.upper()} — {scenario_name} ({conf:.1%})"
    st.session_state.terminal_log.append(log_line)
    if len(st.session_state.terminal_log) > 50:
        st.session_state.terminal_log = st.session_state.terminal_log[-50:]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:16px 0 20px; border-bottom:1px solid #1e3050; margin-bottom:20px">
      <div style="font-size:22px; font-weight:700; color:#e2e8f0; letter-spacing:-.5px">🛡️ AI-IDS</div>
      <div style="font-size:11px; color:#64748b; margin-top:4px; font-family:'JetBrains Mono',monospace">INTRUSION DETECTION SYSTEM</div>
    </div>
    """, unsafe_allow_html=True)

    # Model status
    status_color = "#00e676" if model_loaded else "#ff1744"
    status_text  = "Model Ready" if model_loaded else "Model Error"
    st.markdown(f"""
    <div style="background:#111c2e;border:1px solid #1e3050;border-radius:8px;padding:12px 14px;margin-bottom:16px">
      <div style="font-size:10px;color:#64748b;text-transform:uppercase;letter-spacing:.1em;margin-bottom:6px">System Status</div>
      <div style="display:flex;align-items:center;gap:8px">
        <div style="width:8px;height:8px;border-radius:50%;background:{status_color};box-shadow:0 0 6px {status_color}"></div>
        <span style="color:{status_color};font-size:13px;font-weight:600">{status_text}</span>
      </div>
      <div style="margin-top:8px;font-size:11px;color:#94a3b8">
        Model: DecisionTreeClassifier<br>
        Classes: 5 (DoS·Probe·R2L·U2R·Normal)<br>
        Features: 31 KDD-style
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Session stats
    threats = sum(v for k, v in st.session_state.counts.items() if k != 'Normal')
    anomaly = (threats / max(st.session_state.total, 1)) * 100
    st.markdown(f"""
    <div style="background:#111c2e;border:1px solid #1e3050;border-radius:8px;padding:12px 14px;margin-bottom:16px">
      <div style="font-size:10px;color:#64748b;text-transform:uppercase;letter-spacing:.1em;margin-bottom:10px">Session Stats</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
        <div><div style="font-size:10px;color:#64748b">Total</div><div style="font-size:20px;font-weight:700;color:#e2e8f0;font-family:'JetBrains Mono',monospace">{st.session_state.total}</div></div>
        <div><div style="font-size:10px;color:#64748b">Threats</div><div style="font-size:20px;font-weight:700;color:#ff1744;font-family:'JetBrains Mono',monospace">{threats}</div></div>
        <div><div style="font-size:10px;color:#64748b">Normal</div><div style="font-size:20px;font-weight:700;color:#00e676;font-family:'JetBrains Mono',monospace">{st.session_state.counts.get('Normal',0)}</div></div>
        <div><div style="font-size:10px;color:#64748b">Anomaly%</div><div style="font-size:20px;font-weight:700;color:#ffb300;font-family:'JetBrains Mono',monospace">{anomaly:.0f}%</div></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Class breakdown
    if st.session_state.total > 0:
        st.markdown('<div style="font-size:10px;color:#64748b;text-transform:uppercase;letter-spacing:.1em;margin-bottom:8px">Class Breakdown</div>', unsafe_allow_html=True)
        for cls, color in CLASS_COLORS.items():
            cnt = st.session_state.counts.get(cls, 0)
            pct = cnt / st.session_state.total * 100
            st.markdown(f"""
            <div style="margin-bottom:6px">
              <div style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:3px">
                <span style="color:#94a3b8">{CLASS_ICONS[cls]} {cls}</span>
                <span style="color:#e2e8f0;font-family:'JetBrains Mono',monospace">{cnt} ({pct:.0f}%)</span>
              </div>
              <div style="height:4px;background:#1e3050;border-radius:2px">
                <div style="height:4px;width:{pct}%;background:{color};border-radius:2px"></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🗑️ Clear Session", use_container_width=True):
        st.session_state.alerts = []
        st.session_state.total = 0
        st.session_state.counts = {c: 0 for c in ['DoS', 'Normal', 'Probe', 'R2L', 'U2R']}
        st.session_state.terminal_log = ["🛡  Session cleared — ready for new analysis"]
        st.rerun()

# ── Main header ───────────────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:24px">
  <div>
    <h1 style="margin:0;font-size:28px;font-weight:700;color:#e2e8f0;letter-spacing:-.5px">
      🛡️ AI-Powered Intrusion Detection System
    </h1>
    <p style="margin:4px 0 0;color:#64748b;font-size:14px">
      ML-based network traffic classifier • Random Forest + Decision Tree + Gradient Boosting • KDD-style features
    </p>
  </div>
  <div style="text-align:right;font-size:12px;color:#64748b;font-family:'JetBrains Mono',monospace">
    """ + datetime.now().strftime('%Y-%m-%d') + """
  </div>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Attack Simulator",
    "📊 Live Feed",
    "🔍 Custom Analyzer",
    "📈 Model Insights",
    "📋 Alert History",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Attack Simulator
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-hdr">Select & Run Attack Scenario</div>', unsafe_allow_html=True)

    cols = st.columns([2, 1])
    with cols[0]:
        scenario_name = st.selectbox(
            "Choose attack scenario",
            list(ATTACK_SCENARIOS.keys()),
            label_visibility="collapsed"
        )
        scenario = ATTACK_SCENARIOS[scenario_name]
        st.markdown(f"""
        <div style="background:#111c2e;border:1px solid #1e3050;border-radius:8px;padding:14px 16px;margin:8px 0">
          <div style="font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:.1em">Scenario</div>
          <div style="color:#e2e8f0;margin-top:4px">{scenario['desc']}</div>
          <div style="margin-top:8px;font-size:12px;color:#64748b">Expected class: 
            <span style="color:{CLASS_COLORS[scenario['expected']]};font-weight:600">{scenario['expected']}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with cols[1]:
        st.markdown("<br>", unsafe_allow_html=True)
        run_single = st.button("▶ Analyze Traffic", use_container_width=True, type="primary")
        run_all    = st.button("⚡ Run All Scenarios", use_container_width=True)

    if run_single and model_loaded:
        cls, conf, probas = predict(scenario['features'])
        add_alert(scenario_name, cls, conf, probas, scenario['desc'])

        # Result card
        color = CLASS_COLORS.get(cls, '#e2e8f0')
        icon  = CLASS_ICONS.get(cls, '⚪')
        match = "✅ Correct" if cls == scenario['expected'] else f"⚠️ Got {cls}, expected {scenario['expected']}"
        st.markdown(f"""
        <div style="background:#111c2e;border:2px solid {color};border-radius:10px;padding:20px;margin:16px 0">
          <div style="display:flex;align-items:center;gap:12px;margin-bottom:12px">
            <span style="font-size:32px">{icon}</span>
            <div>
              <div style="font-size:24px;font-weight:700;color:{color};font-family:'JetBrains Mono',monospace">{cls.upper()}</div>
              <div style="font-size:14px;color:#94a3b8">{conf:.1%} confidence &nbsp;|&nbsp; {match}</div>
            </div>
          </div>
        """, unsafe_allow_html=True)

        # Prob bars
        for c, p in sorted(probas.items(), key=lambda x: -x[1]):
            col_fill = CLASS_COLORS.get(c, '#2979ff')
            st.markdown(f"""
            <div class="prob-row">
              <span class="prob-lbl">{c}</span>
              <div class="prob-bar"><div class="prob-fill" style="width:{p*100:.1f}%;background:{col_fill}"></div></div>
              <span class="prob-pct">{p*100:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # Report
        with st.expander("📄 AI Threat Report", expanded=True):
            st.markdown(FALLBACK_REPORTS.get(cls, ''), unsafe_allow_html=False)

        st.rerun()

    if run_all and model_loaded:
        st.markdown('<div class="section-hdr">Running All Scenarios…</div>', unsafe_allow_html=True)
        progress = st.progress(0)
        results_placeholder = st.empty()
        rows = []
        for i, (name, s) in enumerate(ATTACK_SCENARIOS.items()):
            cls, conf, probas = predict(s['features'])
            add_alert(name, cls, conf, probas, s['desc'])
            rows.append({
                'Scenario': name,
                'Expected': s['expected'],
                'Detected': cls,
                'Confidence': f"{conf:.1%}",
                'Match': '✅' if cls == s['expected'] else '❌'
            })
            progress.progress((i + 1) / len(ATTACK_SCENARIOS))
            time.sleep(0.1)
        df_r = pd.DataFrame(rows)
        accuracy = (df_r['Match'] == '✅').sum() / len(df_r) * 100
        st.success(f"✅ All {len(ATTACK_SCENARIOS)} scenarios analysed — detection accuracy: {accuracy:.0f}%")
        st.dataframe(df_r, use_container_width=True, hide_index=True)
        st.rerun()

    # SOC terminal
    st.markdown('<div class="section-hdr">SOC Terminal</div>', unsafe_allow_html=True)
    log_html = '<br>'.join(
        f'<span class="term-threat">{l}</span>' if any(x in l for x in ['DoS','Probe','R2L','U2R']) and 'Normal' not in l
        else f'<span class="term-warn">{l}</span>' if 'WARN' in l or 'ERROR' in l
        else l
        for l in st.session_state.terminal_log[-20:]
    )
    st.markdown(f'<div class="terminal">{log_html}</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Live Feed
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    if not st.session_state.alerts:
        st.markdown("""
        <div style="text-align:center;padding:60px 20px;color:#475569">
          <div style="font-size:48px;margin-bottom:16px">📡</div>
          <div style="font-size:18px;font-weight:600;color:#64748b">No alerts yet</div>
          <div style="font-size:13px;margin-top:8px">Run a scenario in the Attack Simulator tab to see live alerts</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for a in st.session_state.alerts[:30]:
            color = CLASS_COLORS.get(a['class'], '#e2e8f0')
            icon  = CLASS_ICONS.get(a['class'], '⚪')
            cls_key = a['class'].lower()
            st.markdown(f"""
            <div class="alert-card {'threat' if a['threat'] else 'normal'}">
              <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
                <span class="badge badge-{cls_key}">{icon} {a['class'].upper()}</span>
                <span style="color:{color};font-family:'JetBrains Mono',monospace;font-size:13px">{a['confidence']:.1%}</span>
                <span style="color:#94a3b8;font-size:12px">{a['src']} → {a['dst']}</span>
                <span style="color:#64748b;font-size:12px;margin-left:auto">{a['time']}</span>
              </div>
              <div style="margin-top:6px;font-size:12px;color:#64748b">{a['scenario']} — {a['desc']}</div>
            </div>
            """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Custom Analyzer
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-hdr">Custom Traffic Feature Analyzer</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#64748b;font-size:13px;margin-bottom:16px">Enter raw network connection features and get an instant ML-powered classification.</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        duration     = st.number_input("duration (s)", value=0.0, min_value=0.0)
        protocol     = st.selectbox("protocol_type", ['tcp', 'udp', 'icmp'])
        service      = st.selectbox("service", ['http', 'ftp', 'smtp', 'ssh', 'telnet', 'dns', 'other'])
        flag         = st.selectbox("flag", ['SF', 'S0', 'REJ', 'RSTO', 'SH'])
        src_bytes    = st.number_input("src_bytes", value=0, min_value=0)
        dst_bytes    = st.number_input("dst_bytes", value=0, min_value=0)
        land         = st.selectbox("land", [0, 1])
        wrong_frag   = st.number_input("wrong_fragment", value=0, min_value=0)

    with c2:
        urgent       = st.number_input("urgent", value=0, min_value=0)
        hot          = st.number_input("hot", value=0, min_value=0)
        failed_logins= st.number_input("num_failed_logins", value=0, min_value=0)
        logged_in    = st.selectbox("logged_in", [0, 1])
        num_comp     = st.number_input("num_compromised", value=0, min_value=0)
        root_shell   = st.selectbox("root_shell", [0, 1])
        su_attempted = st.selectbox("su_attempted", [0, 1])
        num_root     = st.number_input("num_root", value=0, min_value=0)

    with c3:
        count        = st.number_input("count", value=1, min_value=0, max_value=511)
        srv_count    = st.number_input("srv_count", value=1, min_value=0, max_value=511)
        serror_rate  = st.slider("serror_rate", 0.0, 1.0, 0.0)
        rerror_rate  = st.slider("rerror_rate", 0.0, 1.0, 0.0)
        same_srv     = st.slider("same_srv_rate", 0.0, 1.0, 1.0)
        diff_srv     = st.slider("diff_srv_rate", 0.0, 1.0, 0.0)
        dst_host_cnt = st.number_input("dst_host_count", value=1, min_value=0, max_value=255)
        dst_serr     = st.slider("dst_host_serror_rate", 0.0, 1.0, 0.0)

    if st.button("🔍 Analyze", type="primary") and model_loaded:
        custom_features = {
            'duration': duration, 'protocol_type': protocol,
            'service': service, 'flag': flag,
            'src_bytes': src_bytes, 'dst_bytes': dst_bytes,
            'land': land, 'wrong_fragment': wrong_frag, 'urgent': urgent,
            'hot': hot, 'num_failed_logins': failed_logins, 'logged_in': logged_in,
            'num_compromised': num_comp, 'root_shell': root_shell,
            'su_attempted': su_attempted, 'num_root': num_root,
            'num_file_creations': 0, 'num_shells': 0, 'num_access_files': 0,
            'is_guest_login': 0, 'count': count, 'srv_count': srv_count,
            'serror_rate': serror_rate, 'rerror_rate': rerror_rate,
            'same_srv_rate': same_srv, 'diff_srv_rate': diff_srv,
            'dst_host_count': dst_host_cnt, 'dst_host_srv_count': dst_host_cnt,
            'dst_host_same_srv_rate': same_srv,
            'dst_host_serror_rate': dst_serr, 'dst_host_rerror_rate': rerror_rate,
        }
        cls, conf, probas = predict(custom_features)
        color = CLASS_COLORS.get(cls, '#e2e8f0')
        icon  = CLASS_ICONS.get(cls, '⚪')

        st.markdown(f"""
        <div style="background:#111c2e;border:2px solid {color};border-radius:10px;padding:20px;margin:16px 0">
          <div style="font-size:28px;font-weight:700;color:{color};font-family:'JetBrains Mono',monospace">{icon} {cls.upper()}</div>
          <div style="color:#94a3b8;margin-top:4px">Confidence: {conf:.1%}</div>
          <div style="margin-top:14px">
        """, unsafe_allow_html=True)
        for c_name, p in sorted(probas.items(), key=lambda x: -x[1]):
            col_fill = CLASS_COLORS.get(c_name, '#2979ff')
            st.markdown(f"""
            <div class="prob-row">
              <span class="prob-lbl">{c_name}</span>
              <div class="prob-bar"><div class="prob-fill" style="width:{p*100:.1f}%;background:{col_fill}"></div></div>
              <span class="prob-pct">{p*100:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div></div>", unsafe_allow_html=True)
        with st.expander("📄 AI Threat Report"):
            st.markdown(FALLBACK_REPORTS.get(cls, ''))

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Model Insights
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-hdr">Model Performance</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Confusion Matrix — Random Forest**")
        st.image('/mnt/user-data/uploads/confusion_matrix.png', use_container_width=True)
    with c2:
        st.markdown("**Top 15 Feature Importances**")
        st.image('/mnt/user-data/uploads/feature_importance.png', use_container_width=True)

    st.markdown('<div class="section-hdr">Attack Classes Explained</div>', unsafe_allow_html=True)
    attack_info = {
        "🔴 DoS (Denial of Service)": "Floods the target with traffic to exhaust resources. Examples: SYN flood, ICMP Smurf, UDP storm. Key signals: high count, serror_rate → 1.0, zero dst_bytes.",
        "🟡 Probe (Reconnaissance)": "Systematic network scanning to discover hosts and services. Examples: Nmap, portsweep, ipsweep. Key signals: high diff_srv_rate, high rerror_rate.",
        "🟣 R2L (Remote-to-Local)": "Attacker exploits authentication to gain local access from outside. Examples: SSH brute force, FTP exploit. Key signals: multiple failed logins, byte mismatch without login.",
        "🟠 U2R (User-to-Root)": "Attacker already inside escalates privileges to root/admin. Examples: buffer overflow, rootkit. Key signals: root_shell=1, su_attempted=1, hot indicators.",
        "🟢 Normal": "Legitimate network traffic. Web browsing, file transfers, email, DNS. No anomalous patterns detected.",
    }
    for title, desc in attack_info.items():
        with st.expander(title):
            st.write(desc)

    st.markdown('<div class="section-hdr">31 KDD Features Used</div>', unsafe_allow_html=True)
    feature_df = pd.DataFrame([
        {"Feature": "duration", "Description": "Connection length in seconds"},
        {"Feature": "protocol_type", "Description": "TCP / UDP / ICMP"},
        {"Feature": "service", "Description": "Network service (http, ftp, ssh…)"},
        {"Feature": "flag", "Description": "TCP status: SF=normal, S0=no response, REJ=rejected"},
        {"Feature": "src_bytes", "Description": "Bytes sent from source to destination"},
        {"Feature": "dst_bytes", "Description": "Bytes sent from destination to source"},
        {"Feature": "serror_rate", "Description": "% connections with SYN errors (DoS indicator)"},
        {"Feature": "rerror_rate", "Description": "% connections with REJ errors (Probe indicator)"},
        {"Feature": "diff_srv_rate", "Description": "% connections to different services (scan indicator)"},
        {"Feature": "root_shell", "Description": "Root shell obtained (U2R indicator)"},
        {"Feature": "num_failed_logins", "Description": "Failed login attempts (R2L indicator)"},
        {"Feature": "count", "Description": "Connections to same host in past 2 seconds"},
    ])
    st.dataframe(feature_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Alert History
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    if not st.session_state.alerts:
        st.info("No alerts yet — run some attack scenarios first.")
    else:
        df_alerts = pd.DataFrame([{
            '#': a['id'],
            'Time': a['time'],
            'Class': a['class'],
            'Confidence': f"{a['confidence']:.1%}",
            'Scenario': a['scenario'],
            'Src IP': a['src'],
            'Dst IP': a['dst'],
            'Threat': '🔴' if a['threat'] else '🟢',
        } for a in st.session_state.alerts])
        st.dataframe(df_alerts, use_container_width=True, hide_index=True)

        # Download
        csv = df_alerts.to_csv(index=False)
        st.download_button("⬇️ Download CSV", csv, "ids_alerts.csv", "text/csv")
