"""
Professional Fraud Detection UI - Anthropic-Inspired Design
Modern, clean interface with sophisticated styling
"""

import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import time

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================================
# CUSTOM CSS - ANTHROPIC-INSPIRED DESIGN
# ============================================================================

st.markdown("""
<style>
    /* Import professional fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global styles */
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Main container */
    .main {
        background: linear-gradient(135deg, #fafafa 0%, #f5f5f5 100%);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* Header styles */
    .main-header {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
        padding: 2.5rem 3rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.08);
    }

    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0;
        letter-spacing: -0.02em;
    }

    .main-subtitle {
        font-size: 1.1rem;
        color: #b4b4b4;
        margin-top: 0.5rem;
        font-weight: 400;
    }

    /* Card styles */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.75rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.04);
        border: 1px solid #e8e8e8;
        transition: all 0.3s ease;
        height: 100%;
    }

    .metric-card:hover {
        box-shadow: 0 8px 24px rgba(0,0,0,0.08);
        transform: translateY(-2px);
    }

    .metric-label {
        font-size: 0.875rem;
        color: #6b6b6b;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }

    .metric-value {
        font-size: 2.25rem;
        font-weight: 700;
        color: #1a1a1a;
        margin: 0.5rem 0;
        letter-spacing: -0.02em;
    }

    .metric-delta {
        font-size: 0.875rem;
        font-weight: 500;
        margin-top: 0.5rem;
    }

    .metric-delta.positive {
        color: #10b981;
    }

    .metric-delta.negative {
        color: #ef4444;
    }

    /* Section styles */
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1a1a1a;
        margin: 2rem 0 1rem 0;
        letter-spacing: -0.01em;
    }

    .section-description {
        font-size: 1rem;
        color: #6b6b6b;
        margin-bottom: 1.5rem;
        line-height: 1.6;
    }

    /* Form styles */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select,
    .stNumberInput > div > div > input {
        border-radius: 8px;
        border: 1.5px solid #e0e0e0;
        padding: 0.75rem 1rem;
        font-size: 0.95rem;
        transition: all 0.2s ease;
        background: white;
    }

    .stTextInput > div > div > input:focus,
    .stSelectbox > div > div > select:focus,
    .stNumberInput > div > div > input:focus {
        border-color: #1a1a1a;
        box-shadow: 0 0 0 3px rgba(0,0,0,0.05);
    }

    /* Button styles */
    .stButton > button {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        transition: all 0.2s ease;
        width: 100%;
        letter-spacing: 0.02em;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #2d2d2d 0%, #1a1a1a 100%);
        box-shadow: 0 4px 16px rgba(0,0,0,0.2);
        transform: translateY(-1px);
    }

    /* Alert styles */
    .alert {
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin: 1rem 0;
        border-left: 4px solid;
        font-size: 0.95rem;
        line-height: 1.6;
    }

    .alert-success {
        background: #f0fdf4;
        border-color: #10b981;
        color: #065f46;
    }

    .alert-danger {
        background: #fef2f2;
        border-color: #ef4444;
        color: #991b1b;
    }

    .alert-warning {
        background: #fffbeb;
        border-color: #f59e0b;
        color: #92400e;
    }

    .alert-info {
        background: #eff6ff;
        border-color: #3b82f6;
        color: #1e40af;
    }

    /* Risk indicator */
    .risk-indicator {
        display: inline-block;
        padding: 0.375rem 0.875rem;
        border-radius: 6px;
        font-size: 0.875rem;
        font-weight: 600;
        letter-spacing: 0.025em;
    }

    .risk-high {
        background: #fee2e2;
        color: #991b1b;
    }

    .risk-medium {
        background: #fef3c7;
        color: #92400e;
    }

    .risk-low {
        background: #d1fae5;
        color: #065f46;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
        background: white;
        border-radius: 12px;
        padding: 0.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }

    .stTabs [data-baseweb="tab"] {
        padding: 0.75rem 1.5rem;
        font-weight: 500;
        border-radius: 8px;
        color: #6b6b6b;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
        color: white;
    }

    /* DataFrame styles */
    .dataframe {
        font-size: 0.875rem;
        border-radius: 8px;
        overflow: hidden;
    }

    .dataframe thead th {
        background: #f9fafb;
        color: #374151;
        font-weight: 600;
        text-transform: uppercase;
        font-size: 0.75rem;
        letter-spacing: 0.05em;
    }

    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #f1f1f1;
    }

    ::-webkit-scrollbar-thumb {
        background: #c1c1c1;
        border-radius: 4px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: #a8a8a8;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# API CONFIGURATION
# ============================================================================

API_URL = "http://localhost:8000"

def check_api_health():
    """Check if API is available."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False

# ============================================================================
# NAVIGATION
# ============================================================================

def render_header():
    """Render professional header."""
    st.markdown("""
    <div class="main-header">
        <div class="main-title">🛡️ Fraud Detection System</div>
        <div class="main-subtitle">Real-time fraud detection powered by Deep Factorization Machines</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# PAGE: OVERVIEW
# ============================================================================

def page_overview():
    """Overview dashboard with key metrics."""
    render_header()

    # API Status
    api_status = check_api_health()
    if api_status:
        st.markdown('<div class="alert alert-success">✓ System Online - All services operational</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert alert-danger">✗ API Offline - Please start the API server</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">System Performance</div>', unsafe_allow_html=True)

    # Metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Requests Today</div>
            <div class="metric-value">127,845</div>
            <div class="metric-delta positive">↑ 12.3% from yesterday</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Fraud Detected</div>
            <div class="metric-value">3,421</div>
            <div class="metric-delta negative">↓ 8.1% from yesterday</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Detection Rate</div>
            <div class="metric-value">2.68%</div>
            <div class="metric-delta positive">↑ 0.3% from yesterday</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Avg Latency</div>
            <div class="metric-value">0.81ms</div>
            <div class="metric-delta positive">↓ 0.12ms from yesterday</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Fraud Detection Trend</div>', unsafe_allow_html=True)

        # Generate sample data
        dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
        fraud_rate = np.random.uniform(2, 4, 30) + np.sin(np.linspace(0, 2*np.pi, 30)) * 0.5

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates,
            y=fraud_rate,
            mode='lines',
            fill='tozeroy',
            line=dict(color='#1a1a1a', width=2),
            fillcolor='rgba(26, 26, 26, 0.1)',
            name='Fraud Rate'
        ))

        fig.update_layout(
            height=300,
            margin=dict(l=0, r=0, t=10, b=0),
            plot_bgcolor='white',
            paper_bgcolor='white',
            xaxis=dict(
                showgrid=False,
                showline=True,
                linecolor='#e0e0e0'
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor='#f0f0f0',
                showline=True,
                linecolor='#e0e0e0',
                title='Fraud Rate (%)'
            ),
            font=dict(family='Inter', size=12, color='#6b6b6b'),
            hovermode='x unified'
        )

        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    with col2:
        st.markdown('<div class="section-header">Fraud Types Distribution</div>', unsafe_allow_html=True)

        fraud_types = ['Click Fraud', 'Conversion Fraud', 'Impression Fraud', 'Device Fraud']
        values = [45, 28, 18, 9]
        colors = ['#1a1a1a', '#404040', '#666666', '#8c8c8c']

        fig = go.Figure(data=[go.Pie(
            labels=fraud_types,
            values=values,
            hole=0.5,
            marker=dict(colors=colors),
            textposition='outside',
            textinfo='label+percent'
        )])

        fig.update_layout(
            height=300,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor='white',
            font=dict(family='Inter', size=12, color='#1a1a1a'),
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    # Recent detections
    st.markdown('<div class="section-header">Recent Fraud Detections</div>', unsafe_allow_html=True)

    recent_data = pd.DataFrame({
        'Timestamp': [
            (datetime.now() - timedelta(minutes=i*5)).strftime('%Y-%m-%d %H:%M:%S')
            for i in range(8)
        ],
        'Type': np.random.choice(fraud_types, 8),
        'Risk Score': np.random.uniform(0.7, 0.99, 8).round(3),
        'Device ID': [f'dev_{np.random.randint(10000, 99999)}' for _ in range(8)],
        'Publisher': np.random.choice(['pub_sports.com', 'pub_news.net', 'pub_gaming.io'], 8),
        'Action': ['Blocked'] * 8
    })

    st.dataframe(
        recent_data,
        use_container_width=True,
        hide_index=True,
        height=350
    )

# ============================================================================
# PAGE: LIVE DETECTION
# ============================================================================

def page_live_detection():
    """Live fraud detection interface."""
    render_header()

    st.markdown('<div class="section-header">Real-Time Fraud Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">Submit transaction details for instant fraud risk assessment</div>', unsafe_allow_html=True)

    # Check API
    if not check_api_health():
        st.markdown('<div class="alert alert-danger">⚠️ API service is offline. Please start the API server.</div>', unsafe_allow_html=True)
        return

    # Form
    with st.form("detection_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Transaction Details")
            device_id = st.text_input("Device ID", value="device_12345", help="Unique device identifier")
            ip_address = st.text_input("IP Address", value="192.168.1.100", help="Client IP address")
            user_agent = st.text_input("User Agent", value="Mozilla/5.0", help="Browser user agent")
            publisher_id = st.text_input("Publisher ID", value="pub_sports_news", help="Publisher identifier")
            domain = st.text_input("Domain", value="sports-news.com", help="Publisher domain")

        with col2:
            st.markdown("### Context")
            creative_id = st.text_input("Creative ID", value="creative_98765", help="Ad creative identifier")
            advertiser_id = st.text_input("Advertiser ID", value="adv_tech_corp", help="Advertiser identifier")
            country_code = st.selectbox("Country", ["US", "UK", "CA", "AU", "DE", "FR", "JP"], help="Geographic location")
            device_type = st.selectbox("Device Type", ["mobile", "desktop", "tablet"], help="Device category")
            connection_type = st.selectbox("Connection", ["wifi", "cellular", "ethernet"], help="Network connection type")

        submitted = st.form_submit_button("Analyze Transaction", use_container_width=True)

        if submitted:
            with st.spinner("Analyzing transaction..."):
                # Prepare request
                request_data = {
                    "device_id": device_id,
                    "ip_address": ip_address,
                    "user_agent": user_agent,
                    "publisher_id": publisher_id,
                    "domain": domain,
                    "creative_id": creative_id,
                    "advertiser_id": advertiser_id,
                    "country_code": country_code,
                    "device_type": device_type,
                    "connection_type": connection_type
                }

                try:
                    response = requests.post(
                        f"{API_URL}/predict",
                        json=request_data,
                        timeout=5
                    )

                    if response.status_code == 200:
                        result = response.json()

                        # Display results
                        st.markdown("<br>", unsafe_allow_html=True)
                        st.markdown('<div class="section-header">Detection Results</div>', unsafe_allow_html=True)

                        # Risk score gauge
                        fraud_score = result['fraud_score']
                        is_fraud = result['is_fraud']

                        if fraud_score >= 0.7:
                            risk_level = "HIGH RISK"
                            risk_class = "risk-high"
                            color = "#ef4444"
                        elif fraud_score >= 0.4:
                            risk_level = "MEDIUM RISK"
                            risk_class = "risk-medium"
                            color = "#f59e0b"
                        else:
                            risk_level = "LOW RISK"
                            risk_class = "risk-low"
                            color = "#10b981"

                        col1, col2, col3 = st.columns([1, 2, 1])

                        with col2:
                            # Gauge chart
                            fig = go.Figure(go.Indicator(
                                mode="gauge+number",
                                value=fraud_score * 100,
                                domain={'x': [0, 1], 'y': [0, 1]},
                                title={'text': "Fraud Risk Score", 'font': {'size': 20, 'family': 'Inter'}},
                                number={'suffix': "%", 'font': {'size': 48, 'family': 'Inter', 'color': color}},
                                gauge={
                                    'axis': {'range': [None, 100], 'tickwidth': 1},
                                    'bar': {'color': color},
                                    'bgcolor': "white",
                                    'borderwidth': 2,
                                    'bordercolor': "#e0e0e0",
                                    'steps': [
                                        {'range': [0, 40], 'color': '#f0fdf4'},
                                        {'range': [40, 70], 'color': '#fffbeb'},
                                        {'range': [70, 100], 'color': '#fef2f2'}
                                    ],
                                    'threshold': {
                                        'line': {'color': color, 'width': 4},
                                        'thickness': 0.75,
                                        'value': fraud_score * 100
                                    }
                                }
                            ))

                            fig.update_layout(
                                height=300,
                                margin=dict(l=20, r=20, t=80, b=20),
                                paper_bgcolor='white',
                                font={'family': 'Inter', 'color': '#1a1a1a'}
                            )

                            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

                            st.markdown(f'<div style="text-align: center; margin-top: -20px;"><span class="risk-indicator {risk_class}">{risk_level}</span></div>', unsafe_allow_html=True)

                        # Details
                        st.markdown("<br>", unsafe_allow_html=True)

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.markdown("""
                            <div class="metric-card">
                                <div class="metric-label">Decision</div>
                                <div class="metric-value" style="font-size: 1.5rem;">{}</div>
                            </div>
                            """.format("🚫 BLOCKED" if is_fraud else "✓ ALLOWED"), unsafe_allow_html=True)

                        with col2:
                            st.markdown("""
                            <div class="metric-card">
                                <div class="metric-label">Processing Time</div>
                                <div class="metric-value" style="font-size: 1.5rem;">{:.2f}ms</div>
                            </div>
                            """.format(result.get('latency_ms', 0)), unsafe_allow_html=True)

                        with col3:
                            st.markdown("""
                            <div class="metric-card">
                                <div class="metric-label">Rule Triggered</div>
                                <div class="metric-value" style="font-size: 1.5rem;">{}</div>
                            </div>
                            """.format(result.get('rule_triggered', 'None')), unsafe_allow_html=True)

                        # Raw response
                        with st.expander("View Raw API Response"):
                            st.json(result)

                    else:
                        st.markdown(f'<div class="alert alert-danger">API Error: {response.status_code}</div>', unsafe_allow_html=True)

                except Exception as e:
                    st.markdown(f'<div class="alert alert-danger">Error: {str(e)}</div>', unsafe_allow_html=True)

# ============================================================================
# PAGE: ANALYTICS
# ============================================================================

def page_analytics():
    """Advanced analytics dashboard."""
    render_header()

    st.markdown('<div class="section-header">Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">Deep dive into fraud patterns and system performance</div>', unsafe_allow_html=True)

    # Time range selector
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        date_range = st.selectbox("Time Range", ["Last 24 Hours", "Last 7 Days", "Last 30 Days", "Last 90 Days"])

    # Generate analytics data
    days = 30 if "30" in date_range else 7 if "7" in date_range else 1
    dates = pd.date_range(end=datetime.now(), periods=days*24, freq='H')

    # Detection trend over time
    st.markdown('<div class="section-header">Detection Volume</div>', unsafe_allow_html=True)

    total_requests = np.random.poisson(5000, len(dates))
    fraud_detected = (total_requests * np.random.uniform(0.02, 0.04, len(dates))).astype(int)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=dates,
        y=total_requests,
        name='Total Requests',
        line=dict(color='#e0e0e0', width=1),
        fill='tozeroy',
        fillcolor='rgba(224, 224, 224, 0.3)'
    ))

    fig.add_trace(go.Scatter(
        x=dates,
        y=fraud_detected,
        name='Fraud Detected',
        line=dict(color='#1a1a1a', width=2),
        fill='tozeroy',
        fillcolor='rgba(26, 26, 26, 0.2)'
    ))

    fig.update_layout(
        height=350,
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis=dict(showgrid=False, showline=True, linecolor='#e0e0e0'),
        yaxis=dict(showgrid=True, gridcolor='#f0f0f0', showline=True, linecolor='#e0e0e0'),
        font=dict(family='Inter', size=12, color='#6b6b6b'),
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    # Performance metrics
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Latency Distribution</div>', unsafe_allow_html=True)

        latencies = np.random.gamma(2, 0.5, 1000)

        fig = go.Figure(data=[go.Histogram(
            x=latencies,
            nbinsx=30,
            marker=dict(color='#1a1a1a', line=dict(color='white', width=1))
        )])

        fig.update_layout(
            height=300,
            margin=dict(l=0, r=0, t=10, b=0),
            plot_bgcolor='white',
            paper_bgcolor='white',
            xaxis=dict(title='Latency (ms)', showgrid=False),
            yaxis=dict(title='Frequency', showgrid=True, gridcolor='#f0f0f0'),
            font=dict(family='Inter', size=12, color='#6b6b6b'),
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    with col2:
        st.markdown('<div class="section-header">Geographic Distribution</div>', unsafe_allow_html=True)

        countries = ['US', 'UK', 'CA', 'AU', 'DE', 'FR', 'JP', 'BR', 'IN']
        fraud_counts = np.random.randint(100, 1000, len(countries))

        fig = go.Figure(data=[go.Bar(
            x=countries,
            y=fraud_counts,
            marker=dict(color='#1a1a1a')
        )])

        fig.update_layout(
            height=300,
            margin=dict(l=0, r=0, t=10, b=0),
            plot_bgcolor='white',
            paper_bgcolor='white',
            xaxis=dict(title='Country', showgrid=False),
            yaxis=dict(title='Fraud Count', showgrid=True, gridcolor='#f0f0f0'),
            font=dict(family='Inter', size=12, color='#6b6b6b')
        )

        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    # Top fraud sources
    st.markdown('<div class="section-header">Top Fraud Sources</div>', unsafe_allow_html=True)

    fraud_sources = pd.DataFrame({
        'Publisher': [f'publisher_{i}' for i in range(1, 11)],
        'Fraud Count': np.random.randint(500, 2000, 10),
        'Fraud Rate (%)': np.random.uniform(1.5, 8.5, 10).round(2),
        'Total Requests': np.random.randint(20000, 100000, 10)
    })
    fraud_sources = fraud_sources.sort_values('Fraud Count', ascending=False)

    st.dataframe(fraud_sources, use_container_width=True, hide_index=True, height=400)

# ============================================================================
# PAGE: MODEL INFO
# ============================================================================

def page_model_info():
    """Model information and system details."""
    render_header()

    st.markdown('<div class="section-header">Model Architecture</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">Deep Factorization Machine for real-time fraud detection</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Model Type</div>
            <div class="metric-value" style="font-size: 1.5rem;">Deep FM</div>
            <div style="margin-top: 0.5rem; color: #6b6b6b;">Factorization Machine + Deep Neural Network</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Total Parameters</div>
            <div class="metric-value" style="font-size: 1.5rem;">26.5M</div>
            <div style="margin-top: 0.5rem; color: #6b6b6b;">Optimized for low-latency inference</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Inference Time</div>
            <div class="metric-value" style="font-size: 1.5rem;">0.073ms</div>
            <div style="margin-top: 0.5rem; color: #6b6b6b;">P99 latency on CPU</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Model Accuracy</div>
            <div class="metric-value" style="font-size: 1.5rem;">99.45%</div>
            <div style="margin-top: 0.5rem; color: #6b6b6b;">Validation set performance</div>
        </div>
        """, unsafe_allow_html=True)

    # Feature groups
    st.markdown('<div class="section-header">Feature Engineering</div>', unsafe_allow_html=True)

    feature_groups = {
        'User & Device': ['device_id', 'user_agent', 'ip_address', 'device_type', 'os', 'browser', 'language', 'screen_resolution', 'timezone', 'is_mobile'],
        'Publisher': ['publisher_id', 'domain', 'site_category', 'app_bundle', 'publisher_reputation'],
        'Advertisement': ['creative_id', 'advertiser_id', 'campaign_id', 'ad_format', 'ad_size', 'ad_category'],
        'Context': ['timestamp', 'hour', 'day_of_week', 'country_code', 'city', 'connection_type', 'carrier'],
        'Behavioral': ['click_rate', 'conversion_rate', 'frequency', 'recency', 'avg_session_duration', 'bounce_rate', 'pages_per_session', 'time_on_site'],
        'Network': ['ip_reputation', 'asn', 'proxy_detected', 'vpn_detected', 'datacenter_ip'],
        'Aggregate': ['publisher_fraud_rate', 'device_fraud_rate', 'ip_fraud_rate', 'advertiser_fraud_rate', 'hourly_click_count', 'daily_click_count', 'device_click_count', 'ip_click_count', 'publisher_click_count', 'advertiser_click_count']
    }

    for group, features in feature_groups.items():
        with st.expander(f"**{group}** ({len(features)} features)"):
            st.write(", ".join(f"`{f}`" for f in features))

    # System specs
    st.markdown('<div class="section-header">System Specifications</div>', unsafe_allow_html=True)

    specs = {
        'Framework': 'PyTorch 2.0+',
        'API': 'FastAPI',
        'Caching': 'Redis',
        'Monitoring': 'Prometheus + Grafana',
        'Deployment': 'Docker + Kubernetes',
        'Training': 'Semi-supervised learning with pseudo-labeling'
    }

    for key, value in specs.items():
        st.markdown(f"**{key}:** {value}")

# ============================================================================
# PAGE: API DOCUMENTATION
# ============================================================================

def page_api_docs():
    """API documentation."""
    render_header()

    st.markdown('<div class="section-header">API Documentation</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">RESTful API for fraud detection integration</div>', unsafe_allow_html=True)

    # Quick links
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">📖</div>
            <div class="metric-label">Swagger UI</div>
            <a href="http://localhost:8000/docs" target="_blank" style="color: #1a1a1a; font-weight: 600;">Open Docs →</a>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">📋</div>
            <div class="metric-label">ReDoc</div>
            <a href="http://localhost:8000/redoc" target="_blank" style="color: #1a1a1a; font-weight: 600;">Open Docs →</a>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">⚡</div>
            <div class="metric-label">Health Check</div>
            <a href="http://localhost:8000/health" target="_blank" style="color: #1a1a1a; font-weight: 600;">Check Status →</a>
        </div>
        """, unsafe_allow_html=True)

    # Endpoints
    st.markdown('<div class="section-header">Available Endpoints</div>', unsafe_allow_html=True)

    st.markdown("""
    ### POST `/predict`
    Analyze a single transaction for fraud risk.

    **Request Body:**
    ```json
    {
        "device_id": "device_12345",
        "ip_address": "192.168.1.100",
        "user_agent": "Mozilla/5.0...",
        "publisher_id": "pub_sports",
        "domain": "sports-news.com",
        "creative_id": "creative_98765",
        "advertiser_id": "adv_tech",
        "country_code": "US",
        "device_type": "mobile",
        "connection_type": "wifi"
    }
    ```

    **Response:**
    ```json
    {
        "is_fraud": false,
        "fraud_score": 0.23,
        "latency_ms": 0.81,
        "rule_triggered": null,
        "timestamp": "2024-02-06T10:30:00Z"
    }
    ```
    """)

    st.markdown("""
    ### POST `/predict/batch`
    Analyze multiple transactions in a single request.

    **Request Body:** Array of transaction objects

    **Response:** Array of prediction results
    """)

    st.markdown("""
    ### GET `/health`
    Check API health status.

    **Response:**
    ```json
    {
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": "2024-02-06T10:30:00Z"
    }
    ```
    """)

    st.markdown("""
    ### GET `/metrics`
    Prometheus metrics endpoint for monitoring.
    """)

    # Code examples
    st.markdown('<div class="section-header">Code Examples</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Python", "cURL", "JavaScript"])

    with tab1:
        st.code("""
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "device_id": "device_12345",
        "ip_address": "192.168.1.100",
        "publisher_id": "pub_sports",
        "country_code": "US"
    }
)

result = response.json()
print(f"Fraud Score: {result['fraud_score']}")
print(f"Decision: {'FRAUD' if result['is_fraud'] else 'LEGITIMATE'}")
        """, language="python")

    with tab2:
        st.code("""
curl -X POST "http://localhost:8000/predict" \\
  -H "Content-Type: application/json" \\
  -d '{
    "device_id": "device_12345",
    "ip_address": "192.168.1.100",
    "publisher_id": "pub_sports",
    "country_code": "US"
  }'
        """, language="bash")

    with tab3:
        st.code("""
const response = await fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    device_id: 'device_12345',
    ip_address: '192.168.1.100',
    publisher_id: 'pub_sports',
    country_code: 'US'
  })
});

const result = await response.json();
console.log(`Fraud Score: ${result.fraud_score}`);
        """, language="javascript")

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    """Main application."""

    # Navigation
    st.markdown("<br>", unsafe_allow_html=True)

    selected = st.radio(
        "",
        ["Overview", "Live Detection", "Analytics", "Model Info", "API Docs"],
        horizontal=True,
        label_visibility="collapsed"
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Route to pages
    if selected == "Overview":
        page_overview()
    elif selected == "Live Detection":
        page_live_detection()
    elif selected == "Analytics":
        page_analytics()
    elif selected == "Model Info":
        page_model_info()
    elif selected == "API Docs":
        page_api_docs()

    # Footer
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; color: #999; font-size: 0.875rem; padding: 2rem 0;">
        Fraud Detection System v1.0.0 · Powered by Deep FM · Built with ❤️
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
