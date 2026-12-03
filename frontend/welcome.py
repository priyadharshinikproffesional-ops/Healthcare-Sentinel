"""
Healthcare Sentinel - Interactive Welcome / Landing Experience
Module: frontend/welcome.py

Provides a futuristic animated holographic medical AI assistant,
interactive capability exploration panels, and transition to the dashboard.

FIX: HTML comments inside st.markdown() f-strings break Streamlit's markdown
parser and cause raw HTML source to appear. The animated hologram stage now
uses st.components.v1.html() which renders in an isolated iframe and never
touches the markdown parser.
"""

import streamlit as st
import streamlit.components.v1 as components

# ------------------------------------------------------------------
# CSS - injected via st.markdown (no HTML comments inside)
# ------------------------------------------------------------------
WELCOME_CSS = """
<style>
[data-testid="stSidebar"] { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }

.welcome-container {
    max-width: 1050px;
    margin: 0 auto;
    padding: 10px 10px 10px 10px;
    text-align: center;
}

.welcome-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 16px;
    background: rgba(14, 165, 233, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: #38BDF8;
    text-transform: uppercase;
    margin-bottom: 16px;
    box-shadow: 0 0 20px rgba(56, 189, 248, 0.2);
}

.welcome-badge-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #38BDF8;
    box-shadow: 0 0 8px #38BDF8;
    animation: statusPulse 2s infinite ease-in-out;
}

.welcome-title {
    font-size: 48px;
    font-weight: 900;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #FFFFFF 20%, #38BDF8 60%, #818CF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 10px 0;
    text-transform: uppercase;
}

.welcome-subtitle {
    font-size: 18px;
    font-weight: 600;
    color: #93C5FD;
    letter-spacing: 0.02em;
    margin-bottom: 8px;
}

.welcome-tagline {
    font-size: 13px;
    font-weight: 700;
    color: #38BDF8;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.welcome-support {
    font-size: 14px;
    color: #94A3B8;
    max-width: 620px;
    margin: 0 auto 20px auto;
    line-height: 1.6;
}

.capability-card {
    background: linear-gradient(145deg, rgba(30, 41, 59, 0.6) 0%, rgba(15, 23, 42, 0.8) 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 20px;
    text-align: left;
    transition: all 0.25s ease;
    height: 100%;
}

.capability-card:hover {
    transform: translateY(-4px);
    border-color: rgba(56, 189, 248, 0.4);
    box-shadow: 0 12px 30px rgba(56, 189, 248, 0.12);
}

.capability-num {
    font-size: 12px;
    font-weight: 800;
    color: #38BDF8;
    letter-spacing: 0.1em;
    margin-bottom: 6px;
}

.capability-title {
    font-size: 16px;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 8px;
}

.capability-desc {
    font-size: 12px;
    color: #94A3B8;
    line-height: 1.5;
}

.detail-panel {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(30, 41, 59, 0.85) 100%);
    border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 14px;
    padding: 20px 24px;
    margin: 20px auto 30px auto;
    text-align: left;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
}

.welcome-footer {
    margin-top: 30px;
    padding-top: 18px;
    border-top: 1px solid rgba(255, 255, 255, 0.06);
    font-size: 12px;
    color: #64748B;
    line-height: 1.6;
    text-align: center;
}

@keyframes statusPulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.85); }
}
</style>
"""

# ------------------------------------------------------------------
# HOLOGRAM STAGE - self-contained HTML/CSS/JS block
# Rendered via st.components.v1.html() to avoid markdown parser issues.
# The entire block is isolated in an iframe with no parser interference.
# ------------------------------------------------------------------
HOLOGRAM_STAGE_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }

  body {
    background: transparent;
    display: flex;
    justify-content: center;
    align-items: center;
    height: 360px;
    overflow: hidden;
  }

  .hologram-stage {
    position: relative;
    width: 700px;
    height: 340px;
    display: flex;
    justify-content: center;
    align-items: center;
  }

  .hologram-backdrop {
    position: absolute;
    width: 320px;
    height: 320px;
    background: radial-gradient(circle, rgba(56,189,248,0.18) 0%, rgba(99,102,241,0.12) 45%, transparent 70%);
    filter: blur(28px);
    z-index: 1;
    animation: auraPulse 4s infinite alternate ease-in-out;
  }

  .sentinel-ai-avatar {
    position: relative;
    z-index: 2;
    animation: floatIdle 4.5s ease-in-out infinite;
  }

  .data-signal {
    position: absolute;
    z-index: 3;
    padding: 7px 14px;
    background: rgba(15, 23, 42, 0.88);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 20px;
    font-family: 'Segoe UI', system-ui, sans-serif;
    font-size: 11px;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: 0.05em;
    box-shadow: 0 8px 24px rgba(0,0,0,0.5), 0 0 16px rgba(56,189,248,0.2);
    backdrop-filter: blur(10px);
    display: flex;
    align-items: center;
    gap: 8px;
    white-space: nowrap;
  }

  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    animation: statusPulse 1.8s infinite ease-in-out;
    flex-shrink: 0;
  }

  .sig-1 { top: 22px;    left: 8%;  animation: orbit1 6s   infinite ease-in-out; }
  .sig-2 { top: 22px;    right: 8%; animation: orbit2 5.5s infinite ease-in-out; }
  .sig-3 { bottom: 68px; left: 5%;  animation: orbit3 6.5s infinite ease-in-out; }
  .sig-4 { bottom: 68px; right: 5%; animation: orbit4 5.8s infinite ease-in-out; }
  .sig-5 { bottom: 14px; left: 37%; animation: orbit5 6.2s infinite ease-in-out; }

  .status-pill {
    position: absolute;
    bottom: 28px;
    z-index: 4;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(16, 185, 129, 0.5);
    padding: 4px 14px;
    border-radius: 20px;
    font-family: 'Segoe UI', system-ui, sans-serif;
    font-size: 11px;
    font-weight: 700;
    color: #34D399;
    letter-spacing: 0.08em;
    box-shadow: 0 0 15px rgba(16,185,129,0.25);
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }

  .status-dot-green {
    width: 6px; height: 6px; border-radius: 50%;
    background: #34D399;
    box-shadow: 0 0 8px #34D399;
    animation: statusPulse 1.5s infinite ease-in-out;
    flex-shrink: 0;
  }

  @keyframes floatIdle {
    0%, 100% { transform: translateY(0px); }
    50%       { transform: translateY(-12px); }
  }
  @keyframes auraPulse {
    0%   { transform: scale(0.9); opacity: 0.6; }
    100% { transform: scale(1.15); opacity: 0.95; }
  }
  @keyframes statusPulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%       { opacity: 0.35; transform: scale(0.8); }
  }
  @keyframes orbit1 {
    0%, 100% { transform: translate(0, 0); }
    50%       { transform: translate(6px, 8px); }
  }
  @keyframes orbit2 {
    0%, 100% { transform: translate(0, 0); }
    50%       { transform: translate(-8px, 6px); }
  }
  @keyframes orbit3 {
    0%, 100% { transform: translate(0, 0); }
    50%       { transform: translate(8px, -6px); }
  }
  @keyframes orbit4 {
    0%, 100% { transform: translate(0, 0); }
    50%       { transform: translate(-6px, -8px); }
  }
  @keyframes orbit5 {
    0%, 100% { transform: translate(0, 0); }
    50%       { transform: translate(0, -6px); }
  }

  @media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transform: none !important; }
  }
</style>

<script>
  var labels = [
    { text: 'INITIALIZING\u2026',     color: '#F59E0B' },
    { text: 'ANALYZING DATA\u2026',   color: '#38BDF8' },
    { text: 'SENTINEL AI READY',      color: '#34D399' }
  ];
  var idx = 0;
  function cycleStatus() {
    var pill = document.getElementById('status-pill');
    var dot  = document.getElementById('status-dot');
    var txt  = document.getElementById('status-text');
    if (!pill || !dot || !txt) return;
    var state = labels[idx % labels.length];
    pill.style.color = state.color;
    pill.style.borderColor = state.color + '80';
    dot.style.background  = state.color;
    dot.style.boxShadow   = '0 0 8px ' + state.color;
    txt.textContent = state.text;
    idx++;
  }
  window.addEventListener('load', function() {
    cycleStatus();
    setInterval(cycleStatus, 2000);
  });
</script>
</head>
<body>
<div class="hologram-stage">

  <div class="hologram-backdrop"></div>

  <div class="data-signal sig-1">
    <span class="dot" style="background:#38BDF8;"></span>
    <span>PATIENT DEMAND</span>
  </div>
  <div class="data-signal sig-2">
    <span class="dot" style="background:#F59E0B;"></span>
    <span>BED CAPACITY</span>
  </div>
  <div class="data-signal sig-3">
    <span class="dot" style="background:#10B981;"></span>
    <span>STAFFING TIERS</span>
  </div>
  <div class="data-signal sig-4">
    <span class="dot" style="background:#EF4444;"></span>
    <span>OPERATIONAL RISK</span>
  </div>
  <div class="data-signal sig-5">
    <span class="dot" style="background:#C084FC;"></span>
    <span>RESOURCE PRESSURE</span>
  </div>

  <div class="sentinel-ai-avatar">
    <svg width="220" height="230" viewBox="0 0 220 230" fill="none" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="bodyGrad" x1="110" y1="70" x2="110" y2="210" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#1E293B"/>
          <stop offset="100%" stop-color="#0F172A"/>
        </linearGradient>
        <linearGradient id="visorGrad" x1="75" y1="58" x2="145" y2="78" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#00F2FE"/>
          <stop offset="100%" stop-color="#38BDF8"/>
        </linearGradient>
        <radialGradient id="chestCore" cx="110" cy="140" r="28" gradientUnits="userSpaceOnUse">
          <stop offset="0%"   stop-color="#38BDF8" stop-opacity="0.9"/>
          <stop offset="60%"  stop-color="#0284C7" stop-opacity="0.5"/>
          <stop offset="100%" stop-color="#0F172A" stop-opacity="0"/>
        </radialGradient>
        <filter id="neonGlow" x="-20%" y="-20%" width="140%" height="140%">
          <feGaussianBlur stdDeviation="3" result="blur"/>
          <feComposite in="SourceGraphic" in2="blur" operator="over"/>
        </filter>
      </defs>

      <ellipse cx="110" cy="205" rx="65" ry="12" stroke="#38BDF8" stroke-opacity="0.3" stroke-width="1.5" stroke-dasharray="4 4"/>
      <ellipse cx="110" cy="205" rx="42" ry="8"  stroke="#818CF8" stroke-opacity="0.5" stroke-width="1.5"/>
      <line x1="80" y1="205" x2="140" y2="205" stroke="#00F2FE" stroke-opacity="0.8" stroke-width="2"/>

      <path d="M72 120 C72 105 85 95 110 95 C135 95 148 105 148 120 L156 165 C156 182 142 195 125 195 L95 195 C78 195 64 182 64 165 Z"
            fill="url(#bodyGrad)" stroke="#38BDF8" stroke-opacity="0.4" stroke-width="1.5"/>

      <path d="M52 122 C52 112 62 106 72 108 L72 135 L56 138 C53 138 52 132 52 122 Z" fill="#1E293B" stroke="#38BDF8" stroke-opacity="0.3"/>
      <path d="M168 122 C168 112 158 106 148 108 L148 135 L164 138 C167 138 168 132 168 122 Z" fill="#1E293B" stroke="#38BDF8" stroke-opacity="0.3"/>

      <circle cx="110" cy="142" r="22" fill="url(#chestCore)"/>
      <polygon points="110,128 122,135 122,149 110,156 98,149 98,135" stroke="#38BDF8" stroke-width="1.5" fill="rgba(15,23,42,0.7)"/>
      <path d="M107 137 H113 V147 H107 Z M104 140 H116 V144 H104 Z" fill="#38BDF8" filter="url(#neonGlow)"/>

      <rect x="102" y="80" width="16" height="18" rx="3" fill="#0F172A" stroke="#38BDF8" stroke-opacity="0.3"/>

      <path d="M76 56 C76 34 91 22 110 22 C129 22 144 34 144 56 C144 76 134 88 110 88 C86 88 76 76 76 56 Z"
            fill="url(#bodyGrad)" stroke="#38BDF8" stroke-opacity="0.5" stroke-width="1.5"/>

      <rect x="71" y="48" width="6" height="18" rx="2" fill="#0F172A" stroke="#818CF8" stroke-width="1.2"/>
      <rect x="143" y="48" width="6" height="18" rx="2" fill="#0F172A" stroke="#818CF8" stroke-width="1.2"/>

      <path d="M84 48 C84 44 94 42 110 42 C126 42 136 44 136 48 L134 64 C134 68 124 70 110 70 C96 70 86 68 86 64 Z"
            fill="rgba(15,23,42,0.9)" stroke="#00F2FE" stroke-width="1.5"/>
      <rect x="90" y="52" width="40" height="7" rx="3.5" fill="url(#visorGrad)" filter="url(#neonGlow)"/>
      <circle cx="110" cy="55.5" r="2" fill="#FFFFFF"/>

      <circle cx="110" cy="110" r="88"  stroke="#38BDF8" stroke-opacity="0.15" stroke-width="1" stroke-dasharray="6 8"/>
      <circle cx="110" cy="110" r="102" stroke="#818CF8" stroke-opacity="0.10" stroke-width="0.8"/>
      <circle cx="28"  cy="85"  r="2.5" fill="#38BDF8" opacity="0.6"/>
      <circle cx="192" cy="72"  r="3"   fill="#818CF8" opacity="0.7"/>
    </svg>
  </div>

  <div class="status-pill" id="status-pill">
    <span class="status-dot-green" id="status-dot"></span>
    <span id="status-text">INITIALIZING&#8230;</span>
  </div>

</div>
</body>
</html>
"""


# ------------------------------------------------------------------
# PUBLIC FUNCTION
# ------------------------------------------------------------------
def render_welcome_screen():
    """
    Renders the professional interactive Welcome / Landing screen.
    The animated hologram stage is rendered via st.components.v1.html()
    to avoid Streamlit's markdown parser interfering with complex HTML.
    """

    # 1 - Inject CSS
    st.markdown(WELCOME_CSS, unsafe_allow_html=True)

    # 2 - Header
    st.markdown("""
        <div class="welcome-container">
            <div class="welcome-badge">
                <span class="welcome-badge-dot"></span>
                <span>AI Hospital Operations Platform</span>
            </div>
            <h1 class="welcome-title">HEALTHCARE SENTINEL</h1>
            <div class="welcome-subtitle">AI-Powered Hospital Operations Intelligence</div>
            <div class="welcome-tagline">Detect &bull; Predict &bull; Optimize &bull; Act</div>
            <div class="welcome-support">
                Detect operational pressure. Understand resource needs. Make better decisions.
            </div>
        </div>
    """, unsafe_allow_html=True)

    # 3 - Hologram Stage (iframe-isolated to avoid markdown parser issues)
    components.html(HOLOGRAM_STAGE_HTML, height=365, scrolling=False)

    # 4 - Capabilities label
    st.markdown("""
        <div style="text-align:center; margin: 6px 0 14px 0;">
            <div style="font-size:11px; font-weight:700; color:#94A3B8;
                        text-transform:uppercase; letter-spacing:0.1em;">
                Core Platform Capabilities
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Capability selection state
    if "welcome_capability" not in st.session_state:
        st.session_state["welcome_capability"] = "detect"

    card_col1, card_col2, card_col3 = st.columns(3)

    with card_col1:
        st.markdown("""
            <div class="capability-card">
                <div class="capability-num">01 &mdash; DETECT</div>
                <div class="capability-title">Anomaly Detection</div>
                <div class="capability-desc">Detect unusual operational pressure, patient volume surges,
                and emerging care bottlenecks before saturation.</div>
            </div>
        """, unsafe_allow_html=True)
        if st.button("Inspect Detection \u2192", key="btn_cap_1", use_container_width=True):
            st.session_state["welcome_capability"] = "detect"

    with card_col2:
        st.markdown("""
            <div class="capability-card">
                <div class="capability-num">02 &mdash; PREDICT</div>
                <div class="capability-title">Demand Forecasting</div>
                <div class="capability-desc">Analyze historical departmental patterns and estimate
                future patient arrivals using autoregressive AI models.</div>
            </div>
        """, unsafe_allow_html=True)
        if st.button("Inspect Forecasting \u2192", key="btn_cap_2", use_container_width=True):
            st.session_state["welcome_capability"] = "predict"

    with card_col3:
        st.markdown("""
            <div class="capability-card">
                <div class="capability-num">03 &mdash; OPTIMIZE</div>
                <div class="capability-title">Resource Balancing</div>
                <div class="capability-desc">Identify staffing deficits, simulate allocation scenarios,
                and prioritize operational staff-float recommendations.</div>
            </div>
        """, unsafe_allow_html=True)
        if st.button("Inspect Optimization \u2192", key="btn_cap_3", use_container_width=True):
            st.session_state["welcome_capability"] = "optimize"

    # 5 - Interactive detail panel
    active_cap = st.session_state["welcome_capability"]
    if active_cap == "detect":
        st.markdown("""
            <div class="detail-panel">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span style="font-weight:700; color:#38BDF8; font-size:14px;">01 &mdash; ANOMALY &amp; RISK DETECTION ENGINE</span>
                    <span style="font-size:11px; color:#94A3B8; background:rgba(15,23,42,0.6);
                                 padding:3px 8px; border-radius:6px;">Isolation Forest + Departmental Z-Scores</span>
                </div>
                <div style="font-size:13px; color:#CBD5E1; line-height:1.6;">
                    The Sentinel engine continuously screens weekly department metrics across
                    <b>patients admitted, peak occupancy, length of stay, and care satisfaction</b>.
                    Multivariate anomalies are flagged with explicit operational root-cause attributions
                    (e.g. <i>"Surgery: Admissions Surge (+2.2&sigma; above baseline)"</i>).
                </div>
            </div>
        """, unsafe_allow_html=True)
    elif active_cap == "predict":
        st.markdown("""
            <div class="detail-panel">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span style="font-weight:700; color:#818CF8; font-size:14px;">02 &mdash; DEMAND &amp; OCCUPANCY FORECASTING</span>
                    <span style="font-size:11px; color:#94A3B8; background:rgba(15,23,42,0.6);
                                 padding:3px 8px; border-radius:6px;">Autoregressive Ridge Regression</span>
                </div>
                <div style="font-size:13px; color:#CBD5E1; line-height:1.6;">
                    Provides forward-looking estimates of next week's patient admissions and peak bed occupancy.
                    Uses departmental autoregressive lags, 3-week rolling momentum, and temporal harmonics with
                    evaluated <b>1.77 MAE test accuracy</b>, flagging when admissions will cross the safe staffing
                    threshold (&ge; 6 patients).
                </div>
            </div>
        """, unsafe_allow_html=True)
    elif active_cap == "optimize":
        st.markdown("""
            <div class="detail-panel">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span style="font-weight:700; color:#34D399; font-size:14px;">03 &mdash; CONSTRAINED RESOURCE ALLOCATION</span>
                    <span style="font-size:11px; color:#94A3B8; background:rgba(15,23,42,0.6);
                                 padding:3px 8px; border-radius:6px;">Inter-Departmental Float Balancing</span>
                </div>
                <div style="font-size:13px; color:#CBD5E1; line-height:1.6;">
                    Translates predictive insights into concrete operational directives. Pairs low-utilization
                    units (occupancy &le; 70%, Tier 1) with surge units (Tier 2) to dynamically float staff,
                    or activates on-call reserves when hospital buffers are depleted. Includes an interactive
                    <b>What-If Simulator</b> to test reinforcement impact prior to deployment.
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 6 - CTA button
    btn_col1, btn_col2, btn_col3 = st.columns([1, 1.8, 1])
    with btn_col2:
        if st.button("\U0001f680  ENTER COMMAND CENTER  \u2192", type="primary", use_container_width=True):
            st.session_state["entered"] = True
            st.rerun()

    # 7 - Footer
    st.markdown("""
        <div class="welcome-footer">
            <div style="font-weight:600; color:#94A3B8; margin-bottom:4px;">
                AI &amp; Data Science Hackathon &bull; Operational Decision-Support Prototype
            </div>
            <div>
                Built for hospital operational intelligence &mdash; not medical diagnosis.
                Powered by verified department operational summary data.
            </div>
        </div>
    """, unsafe_allow_html=True)

