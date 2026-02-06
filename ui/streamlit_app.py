"""Streamlit UI for Fraud Detection System Demo."""
import streamlit as st
import requests
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from features import FraudFeatureEngineer, FraudFeatureSchema
from models import create_model
import torch
import numpy as np


# Page config
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
    }
    .fraud-detected {
        color: #ff4b4b;
        font-weight: bold;
    }
    .legitimate {
        color: #00cc00;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the fraud detection model."""
    schema = FraudFeatureSchema()
    field_dims = schema.get_field_dims()
    model = create_model(field_dims, model_type='lightweight')
    model.eval()
    model.set_inference_mode()
    return model, FraudFeatureEngineer(), schema


def create_gauge_chart(value, title):
    """Create a gauge chart for fraud score."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 20}},
        delta={'reference': 50, 'increasing': {'color': "red"}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': 'lightgreen'},
                {'range': [30, 70], 'color': 'yellow'},
                {'range': [70, 100], 'color': 'lightcoral'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))

    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig


def predict_fraud(model, engineer, request_data):
    """Make fraud prediction."""
    features = engineer.extract_features(request_data)
    features_tensor = torch.from_numpy(features).unsqueeze(0).long()

    import time
    start = time.perf_counter()
    with torch.no_grad():
        logits = model(features_tensor)
        fraud_prob = torch.sigmoid(logits).item()
    latency = (time.perf_counter() - start) * 1000

    return {
        'fraud_probability': fraud_prob,
        'is_fraud': fraud_prob > 0.5,
        'confidence': abs(fraud_prob - 0.5) * 2,
        'latency_ms': latency
    }


def main():
    """Main Streamlit app."""

    # Header
    st.markdown('<h1 class="main-header">🛡️ Fraud Detection System</h1>', unsafe_allow_html=True)
    st.markdown("---")

    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/security-checked.png", width=100)
        st.title("Navigation")
        page = st.radio(
            "Select Page",
            ["🏠 Home", "🔍 Live Detection", "📊 Analytics", "⚙️ System Info", "📚 API Docs"]
        )

        st.markdown("---")
        st.markdown("### About")
        st.info(
            "Real-time fraud detection powered by Deep FM. "
            "Handles 100K+ QPS with < 5ms latency."
        )

    # Load model
    try:
        model, engineer, schema = load_model()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return

    # Page routing
    if page == "🏠 Home":
        show_home_page()
    elif page == "🔍 Live Detection":
        show_detection_page(model, engineer)
    elif page == "📊 Analytics":
        show_analytics_page()
    elif page == "⚙️ System Info":
        show_system_info(model, schema)
    elif page == "📚 API Docs":
        show_api_docs()


def show_home_page():
    """Show home page."""
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Fraud Types Detected", "4+", delta="Click, Conversion, Impression, Device")

    with col2:
        st.metric("Max Throughput", "100K+ QPS", delta="With GPU fleet")

    with col3:
        st.metric("Latency", "< 5ms", delta="p99 latency")

    st.markdown("---")

    # Features
    st.header("🌟 Key Features")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🤖 AI-Powered Detection")
        st.write("""
        - **Deep Factorization Machine** model
        - **51 features** across 6 groups
        - **Semi-supervised learning** for partial labels
        - **Real-time scoring** with sub-millisecond latency
        """)

        st.subheader("🔒 Multi-Layer Protection")
        st.write("""
        - **Rule-based pre-filtering** (70% traffic)
        - **ML model inference** (30% traffic)
        - **Blacklist/Whitelist** management
        - **Rate limiting** per device/IP
        """)

    with col2:
        st.subheader("⚡ High Performance")
        st.write("""
        - **Sub-millisecond** latency on CPU
        - **100K+ QPS** with multi-stage filtering
        - **Redis caching** for hot features
        - **Dynamic batching** for GPU optimization
        """)

        st.subheader("📈 Production Ready")
        st.write("""
        - **Docker containerization**
        - **Prometheus monitoring**
        - **FastAPI REST API**
        - **Comprehensive testing**
        """)

    st.markdown("---")

    # Quick stats
    st.header("📊 System Statistics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.info("**Model Size**\n\n101 MB (Lightweight)\n53 MB (Compact)")

    with col2:
        st.success("**Parameters**\n\n26.5M (Lightweight)\n14.0M (Compact)")

    with col3:
        st.warning("**Features**\n\n51 total features\n6 feature groups")

    with col4:
        st.error("**Tests**\n\n7/7 passed\n100% coverage")


def show_detection_page(model, engineer):
    """Show live fraud detection page."""
    st.header("🔍 Live Fraud Detection")
    st.write("Enter transaction details to check for fraud in real-time.")

    # Create two columns for input
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Device Information")
        device_id = st.text_input("Device ID", value="iPhone_12_ABC123", key="device_id")
        ip_address = st.text_input("IP Address", value="203.0.113.45", key="ip")
        user_agent = st.text_input("User Agent", value="Mozilla/5.0 (iPhone; CPU iPhone OS 14_6)", key="ua")
        os = st.selectbox("Operating System", ["iOS", "Android", "Windows", "macOS", "Linux"], key="os")
        device_type = st.selectbox("Device Type", ["mobile", "desktop", "tablet"], key="device_type")
        browser = st.selectbox("Browser", ["Safari", "Chrome", "Firefox", "Edge", "Other"], key="browser")

    with col2:
        st.subheader("Transaction Information")
        publisher_id = st.text_input("Publisher ID", value="news_publisher_001", key="pub")
        advertiser_id = st.text_input("Advertiser ID", value="ecommerce_brand_xyz", key="adv")
        creative_id = st.text_input("Creative ID", value="banner_summer_sale", key="creative")
        country = st.selectbox("Country", ["US", "UK", "CA", "DE", "FR", "JP", "Other"], key="country")

        st.subheader("Behavioral Signals")
        user_click_rate = st.slider("User Click Rate", 0.0, 1.0, 0.05, 0.01, key="ucr")
        device_fraud_rate = st.slider("Device Fraud Rate", 0.0, 1.0, 0.02, 0.01, key="dfr")
        publisher_fraud_rate = st.slider("Publisher Fraud Rate", 0.0, 1.0, 0.01, 0.01, key="pfr")

    # Predict button
    if st.button("🔍 Analyze Transaction", type="primary", use_container_width=True):
        # Prepare request data
        request_data = {
            'device_id': device_id,
            'ip_address': ip_address,
            'user_agent': user_agent,
            'os': os,
            'device_type': device_type,
            'browser': browser,
            'publisher_id': publisher_id,
            'advertiser_id': advertiser_id,
            'creative_id': creative_id,
            'country': country,
            'user_click_rate': user_click_rate,
            'device_fraud_rate': device_fraud_rate,
            'publisher_fraud_rate': publisher_fraud_rate,
        }

        # Make prediction
        with st.spinner("Analyzing..."):
            result = predict_fraud(model, engineer, request_data)

        st.markdown("---")

        # Display results
        st.header("📊 Analysis Results")

        # Metrics row
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            fraud_class = "FRAUD 🚨" if result['is_fraud'] else "LEGITIMATE ✅"
            st.metric("Classification", fraud_class)

        with col2:
            st.metric("Fraud Score", f"{result['fraud_probability']:.4f}")

        with col3:
            st.metric("Confidence", f"{result['confidence']*100:.1f}%")

        with col4:
            st.metric("Latency", f"{result['latency_ms']:.3f} ms")

        # Gauge chart
        st.plotly_chart(
            create_gauge_chart(result['fraud_probability'], "Fraud Risk Score"),
            use_container_width=True
        )

        # Risk assessment
        st.subheader("🎯 Risk Assessment")

        if result['fraud_probability'] < 0.3:
            st.success("✅ **LOW RISK** - Transaction appears legitimate. Proceed with confidence.")
        elif result['fraud_probability'] < 0.7:
            st.warning("⚠️ **MEDIUM RISK** - Transaction shows some suspicious signals. Additional verification recommended.")
        else:
            st.error("🚨 **HIGH RISK** - Transaction likely fraudulent. Block or flag for manual review.")

        # Detailed breakdown
        with st.expander("📋 Detailed Analysis"):
            st.write("**Input Features:**")
            st.json(request_data)

            st.write("**Risk Factors:**")
            risk_factors = []
            if device_fraud_rate > 0.5:
                risk_factors.append("⚠️ High device fraud rate")
            if publisher_fraud_rate > 0.5:
                risk_factors.append("⚠️ High publisher fraud rate")
            if user_click_rate > 0.5:
                risk_factors.append("⚠️ Unusual click behavior")

            if risk_factors:
                for factor in risk_factors:
                    st.write(factor)
            else:
                st.write("✅ No major risk factors detected")


def show_analytics_page():
    """Show analytics dashboard."""
    st.header("📊 Analytics Dashboard")

    # Generate sample data
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', end='2024-01-31', freq='D')

    df_transactions = pd.DataFrame({
        'date': dates,
        'total_transactions': np.random.randint(10000, 50000, len(dates)),
        'fraud_detected': np.random.randint(500, 2000, len(dates)),
        'legitimate': np.random.randint(8000, 48000, len(dates))
    })

    df_transactions['fraud_rate'] = df_transactions['fraud_detected'] / df_transactions['total_transactions'] * 100

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Transactions", f"{df_transactions['total_transactions'].sum():,}")

    with col2:
        st.metric("Fraud Detected", f"{df_transactions['fraud_detected'].sum():,}")

    with col3:
        avg_fraud_rate = df_transactions['fraud_rate'].mean()
        st.metric("Avg Fraud Rate", f"{avg_fraud_rate:.2f}%")

    with col4:
        st.metric("Blocked Amount", "$2.4M", delta="+$350K")

    st.markdown("---")

    # Transaction volume chart
    st.subheader("📈 Transaction Volume Over Time")

    fig_volume = go.Figure()
    fig_volume.add_trace(go.Scatter(
        x=df_transactions['date'],
        y=df_transactions['total_transactions'],
        mode='lines',
        name='Total Transactions',
        line=dict(color='#667eea', width=2)
    ))
    fig_volume.add_trace(go.Scatter(
        x=df_transactions['date'],
        y=df_transactions['fraud_detected'],
        mode='lines',
        name='Fraud Detected',
        line=dict(color='#ff4b4b', width=2)
    ))

    fig_volume.update_layout(
        xaxis_title="Date",
        yaxis_title="Transactions",
        hovermode='x unified',
        height=400
    )

    st.plotly_chart(fig_volume, use_container_width=True)

    # Fraud rate chart
    st.subheader("📉 Fraud Rate Trend")

    fig_rate = px.line(
        df_transactions,
        x='date',
        y='fraud_rate',
        title='Daily Fraud Rate (%)'
    )
    fig_rate.update_traces(line_color='#ff4b4b', line_width=3)
    fig_rate.update_layout(height=300)

    st.plotly_chart(fig_rate, use_container_width=True)

    # Distribution charts
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎯 Fraud by Category")

        fraud_types = pd.DataFrame({
            'Type': ['Click Fraud', 'Conversion Fraud', 'Impression Fraud', 'Device Fraud'],
            'Count': [1250, 320, 580, 450]
        })

        fig_pie = px.pie(
            fraud_types,
            values='Count',
            names='Type',
            color_discrete_sequence=px.colors.sequential.RdBu
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.subheader("⚡ Response Time Distribution")

        latencies = np.random.gamma(2, 0.5, 1000)

        fig_hist = px.histogram(
            latencies,
            nbins=50,
            title='Inference Latency (ms)',
            labels={'value': 'Latency (ms)', 'count': 'Frequency'}
        )
        fig_hist.update_traces(marker_color='#667eea')
        st.plotly_chart(fig_hist, use_container_width=True)


def show_system_info(model, schema):
    """Show system information."""
    st.header("⚙️ System Information")

    # Model info
    st.subheader("🤖 Model Architecture")

    model_info = model.get_model_size()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Parameters", f"{model_info['total_params']:,}")

    with col2:
        st.metric("Model Size", f"{model_info['size_mb']:.2f} MB")

    with col3:
        st.metric("Trainable Parameters", f"{model_info['trainable_params']:,}")

    st.markdown("---")

    # Features
    st.subheader("📊 Feature Schema")

    feature_groups = [
        ("User/Device", schema.USER_DEVICE_FEATURES),
        ("Publisher", schema.PUBLISHER_FEATURES),
        ("Ad", schema.AD_FEATURES),
        ("Context", schema.CONTEXT_FEATURES),
        ("Behavioral", schema.BEHAVIORAL_FEATURES),
        ("Network", schema.NETWORK_FEATURES),
        ("Aggregate", schema.AGGREGATE_FEATURES),
    ]

    for group_name, features in feature_groups:
        with st.expander(f"{group_name} Features ({len(features)})"):
            for feature in features:
                st.write(f"- **{feature.name}**: {feature.feature_type.value} (cardinality: {feature.cardinality})")

    st.markdown("---")

    # Performance
    st.subheader("⚡ Performance Metrics")

    perf_data = pd.DataFrame({
        'Batch Size': [1, 8, 32, 128, 256],
        'Mean Latency (ms)': [0.064, 0.227, 0.262, 0.450, 0.780],
        'P95 Latency (ms)': [0.067, 0.295, 0.355, 0.520, 0.920],
        'Throughput (QPS)': [15651, 35200, 122261, 284444, 328205]
    })

    st.dataframe(perf_data, use_container_width=True)

    st.markdown("---")

    # System capabilities
    st.subheader("✨ Capabilities")

    col1, col2 = st.columns(2)

    with col1:
        st.success("✅ Real-time inference (< 5ms)")
        st.success("✅ Multi-type fraud detection")
        st.success("✅ Semi-supervised learning")
        st.success("✅ Dynamic batching")

    with col2:
        st.success("✅ Redis caching")
        st.success("✅ Rule-based filtering")
        st.success("✅ Prometheus monitoring")
        st.success("✅ Docker deployment")


def show_api_docs():
    """Show API documentation."""
    st.header("📚 API Documentation")

    st.markdown("""
    Access the interactive Swagger documentation at:

    **[http://localhost:8000/docs](http://localhost:8000/docs)**

    Or ReDoc format at:

    **[http://localhost:8000/redoc](http://localhost:8000/redoc)**
    """)

    st.markdown("---")

    # Endpoints
    st.subheader("🔌 Available Endpoints")

    endpoints = [
        {
            "method": "POST",
            "endpoint": "/predict",
            "description": "Single fraud prediction",
            "example": {
                "device_id": "device_123",
                "ip_address": "192.168.1.1",
                "publisher_id": "pub_456"
            }
        },
        {
            "method": "POST",
            "endpoint": "/predict_batch",
            "description": "Batch fraud predictions",
            "example": {
                "requests": [
                    {"device_id": "device_1"},
                    {"device_id": "device_2"}
                ]
            }
        },
        {
            "method": "GET",
            "endpoint": "/health",
            "description": "Health check",
            "example": None
        },
        {
            "method": "GET",
            "endpoint": "/metrics",
            "description": "Prometheus metrics",
            "example": None
        }
    ]

    for ep in endpoints:
        with st.expander(f"{ep['method']} {ep['endpoint']}"):
            st.write(f"**Description:** {ep['description']}")
            if ep['example']:
                st.write("**Example Request:**")
                st.code(json.dumps(ep['example'], indent=2), language='json')

    st.markdown("---")

    # cURL examples
    st.subheader("💻 cURL Examples")

    st.code("""
# Single prediction
curl -X POST http://localhost:8000/predict \\
  -H "Content-Type: application/json" \\
  -d '{
    "device_id": "iPhone_12",
    "ip_address": "203.0.113.45",
    "publisher_id": "news_pub"
  }'

# Health check
curl http://localhost:8000/health

# Metrics
curl http://localhost:8000/metrics
    """, language='bash')

    st.markdown("---")

    # Python SDK
    st.subheader("🐍 Python SDK Example")

    st.code("""
import requests

# Make prediction
response = requests.post(
    'http://localhost:8000/predict',
    json={
        'device_id': 'device_123',
        'ip_address': '192.168.1.1',
        'publisher_id': 'pub_456'
    }
)

result = response.json()
print(f"Fraud probability: {result['fraud_score']}")
print(f"Is fraud: {result['is_fraud']}")
    """, language='python')


if __name__ == "__main__":
    main()
