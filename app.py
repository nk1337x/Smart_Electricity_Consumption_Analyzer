"""
Smart Electricity Consumption Analyzer
Main Streamlit Application

A comprehensive tool for analyzing, predicting, and optimizing household electricity consumption.
Features Indian tariff slabs, ML-based predictions, and smart energy-saving insights.
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import os
import sys

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    DEFAULT_APPLIANCES,
    AVAILABLE_STATES,
    APP_CONFIG,
    ENERGY_SAVING_TIPS,
    IndianTariffStructure
)
from src.calculator import (
    Appliance,
    ConsumptionCalculator,
    create_appliance_from_dict
)
from src.data_generator import (
    SyntheticDataGenerator,
    create_ml_dataset,
    get_appliance_level_features
)
from src.models import ElectricityPredictor, create_simple_predictor
from src.visualizations import (
    create_consumption_pie_chart,
    create_consumption_bar_chart,
    create_category_breakdown_chart,
    create_monthly_trend_chart,
    create_prediction_chart,
    create_model_comparison_chart,
    create_feature_importance_chart,
    create_cost_breakdown_chart,
    create_tariff_slab_chart,
    create_savings_potential_chart,
    create_seasonal_consumption_chart,
    create_dashboard_metrics
)
from src.insights import SmartInsightsEngine, get_quick_insight


# Page configuration
st.set_page_config(
    page_title=APP_CONFIG["title"],
    page_icon=APP_CONFIG["icon"],
    layout=APP_CONFIG["layout"],
    initial_sidebar_state="expanded"
)


# Custom CSS for professional styling
def load_custom_css():
    """Load custom CSS styles for the application."""
    st.markdown("""
    <style>
    /* Dark theme - Main container styling */
    .main {
        background-color: #0e1117;
    }
    
    .stApp {
        background-color: #0e1117;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #1E88E5 0%, #1565C0 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(30, 136, 229, 0.3);
    }
    
    .main-header h1 {
        color: white !important;
        margin: 0;
        font-size: 2.2rem;
    }
    
    .main-header p {
        color: rgba(255, 255, 255, 0.9);
        margin: 0.5rem 0 0 0;
    }
    
    /* Metric card styling - Dark theme */
    .metric-card {
        background: #1a1f2e;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3);
        border-left: 4px solid #1E88E5;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 16px rgba(30, 136, 229, 0.3);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #4FC3F7;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Insight card styling - Dark theme */
    .insight-card {
        background: #1a1f2e;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        margin-bottom: 0.75rem;
        border-left: 4px solid #43A047;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.3);
    }
    
    .insight-card.high {
        border-left-color: #EF5350;
        background: #2d1b1b;
    }
    
    .insight-card.medium {
        border-left-color: #FFA726;
        background: #2d2517;
    }
    
    .insight-card.low {
        border-left-color: #43A047;
        background: #1a2d1d;
    }
    
    .insight-message {
        font-size: 1rem;
        font-weight: 500;
        color: #e2e8f0;
    }
    
    .insight-details {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 0.25rem;
    }
    
    .insight-action {
        font-size: 0.85rem;
        color: #4FC3F7;
        font-style: italic;
        margin-top: 0.25rem;
    }
    
    /* Section styling - Dark theme */
    .section-header {
        font-size: 1.4rem;
        font-weight: 600;
        color: #e2e8f0;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #334155;
    }
    
    /* Sidebar styling - Dark theme */
    .sidebar .sidebar-content {
        background-color: #1a1f2e;
    }
    
    [data-testid="stSidebar"] {
        background-color: #1a1f2e;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #1E88E5 0%, #1565C0 100%);
        color: white;
        border: none;
        padding: 0.5rem 1.5rem;
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(30, 136, 229, 0.4);
    }
    
    /* Table styling - Dark theme */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
    }
    
    /* Tab styling - Dark theme with better visibility */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #1a1f2e;
        padding: 0.5rem;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #262c3d;
        border-radius: 8px;
        padding: 12px 24px;
        color: #e2e8f0 !important;
        font-weight: 500;
        border: 1px solid #334155;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #334155;
        color: #ffffff !important;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #1E88E5 !important;
        color: #ffffff !important;
        border: 1px solid #1E88E5 !important;
        font-weight: 600;
    }
    
    .stTabs [data-baseweb="tab-panel"] {
        background-color: transparent;
    }
    
    /* Tab content text color fix */
    .stTabs button[role="tab"] p {
        color: #e2e8f0 !important;
    }
    
    .stTabs button[role="tab"][aria-selected="true"] p {
        color: #ffffff !important;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Expander styling - Dark theme */
    .streamlit-expanderHeader {
        background-color: #1a1f2e;
        border-radius: 8px;
        color: #e2e8f0;
    }
    
    /* Input fields - Dark theme */
    .stSelectbox > div > div,
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input {
        background-color: #1a1f2e;
        color: #e2e8f0;
        border-color: #334155;
    }
    
    /* Labels - Dark theme */
    .stSelectbox label,
    .stTextInput label,
    .stNumberInput label,
    .stSlider label,
    .stRadio label,
    .stCheckbox label {
        color: #e2e8f0 !important;
    }
    
    /* Info/Warning/Success boxes - Dark theme */
    .stAlert {
        background-color: #1a1f2e;
        border-radius: 8px;
    }
    
    /* DataFrame styling - Dark theme */
    [data-testid="stDataFrame"] {
        background-color: #1a1f2e;
        border-radius: 8px;
    }
    
    /* Markdown text - Dark theme */
    .stMarkdown {
        color: #e2e8f0;
    }
    
    /* Expander content - Dark theme */
    [data-testid="stExpander"] {
        background-color: #1a1f2e;
        border: 1px solid #334155;
        border-radius: 8px;
    }
    
    /* Metric widgets */
    [data-testid="stMetricValue"] {
        color: #4FC3F7;
    }
    
    [data-testid="stMetricLabel"] {
        color: #94a3b8;
    }
    </style>
    """, unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if "appliances" not in st.session_state:
        st.session_state.appliances = []
    
    if "calculator" not in st.session_state:
        st.session_state.calculator = ConsumptionCalculator(state="default")
    
    if "historical_data" not in st.session_state:
        st.session_state.historical_data = None
    
    if "ml_model" not in st.session_state:
        st.session_state.ml_model = None
    
    if "insights_engine" not in st.session_state:
        st.session_state.insights_engine = SmartInsightsEngine()


def render_header():
    """Render the main application header."""
    st.markdown("""
    <div class="main-header">
        <h1>⚡ Smart Electricity Consumption Analyzer</h1>
        <p>Analyze, predict, and optimize your household electricity consumption with AI-powered insights</p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Render the sidebar with input controls."""
    st.sidebar.markdown("## ⚙️ Configuration")
    
    # State selection for tariff
    st.sidebar.markdown("### 📍 Select State")
    selected_state = st.sidebar.selectbox(
        "Choose your state for tariff calculation",
        options=AVAILABLE_STATES,
        format_func=lambda x: x.replace("_", " ").title(),
        key="state_selector"
    )
    
    # Update calculator with selected state
    if st.session_state.calculator.tariff.state != selected_state:
        st.session_state.calculator = ConsumptionCalculator(state=selected_state)
    
    # Connection type
    st.sidebar.markdown("### 🔌 Connection Type")
    connection_type = st.sidebar.radio(
        "Select connection type",
        options=["single_phase", "three_phase"],
        format_func=lambda x: x.replace("_", " ").title(),
        key="connection_type"
    )
    
    st.sidebar.markdown("---")
    
    # Appliance input section
    st.sidebar.markdown("### 🏠 Add Appliances")
    
    # Preset appliance selection
    appliance_options = ["-- Select Preset --"] + list(DEFAULT_APPLIANCES.keys())
    selected_preset = st.sidebar.selectbox(
        "Choose from presets",
        options=appliance_options,
        key="preset_appliance"
    )
    
    # Auto-fill from preset
    if selected_preset != "-- Select Preset --":
        preset_data = DEFAULT_APPLIANCES[selected_preset]
        default_power = preset_data["power_rating"]
        default_hours = preset_data["typical_usage_hours"]
        default_category = preset_data["category"]
    else:
        default_power = 100
        default_hours = 4.0
        default_category = "general"
    
    # Manual input fields
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        appliance_name = st.text_input(
            "Name",
            value=selected_preset if selected_preset != "-- Select Preset --" else "",
            key="appliance_name"
        )
    
    with col2:
        quantity = st.number_input(
            "Quantity",
            min_value=1,
            max_value=20,
            value=1,
            key="appliance_qty"
        )
    
    col3, col4 = st.sidebar.columns(2)
    
    with col3:
        power_rating = st.number_input(
            "Power (Watts)",
            min_value=1,
            max_value=10000,
            value=default_power,
            key="power_rating"
        )
    
    with col4:
        usage_hours = st.number_input(
            "Hours/Day",
            min_value=0.1,
            max_value=24.0,
            value=float(default_hours),
            step=0.5,
            key="usage_hours"
        )
    
    days_per_month = st.sidebar.slider(
        "Days per Month",
        min_value=1,
        max_value=31,
        value=30,
        key="days_month"
    )
    
    # Category selection
    categories = ["cooling", "heating", "lighting", "kitchen", "laundry", 
                  "water_heating", "entertainment", "computing", "personal", "general"]
    category = st.sidebar.selectbox(
        "Category",
        options=categories,
        index=categories.index(default_category) if default_category in categories else 0,
        format_func=lambda x: x.replace("_", " ").title(),
        key="category"
    )
    
    # Add appliance button
    if st.sidebar.button("➕ Add Appliance", use_container_width=True):
        if appliance_name:
            new_appliance = Appliance(
                name=appliance_name,
                power_rating=power_rating,
                usage_hours=usage_hours,
                quantity=quantity,
                days_per_month=days_per_month,
                category=category
            )
            st.session_state.appliances.append(new_appliance)
            st.session_state.calculator.add_appliance(new_appliance)
            st.sidebar.success(f"Added: {appliance_name}")
            st.rerun()
        else:
            st.sidebar.error("Please enter appliance name")
    
    st.sidebar.markdown("---")
    
    # Quick actions
    st.sidebar.markdown("### 🚀 Quick Actions")
    
    col_a, col_b = st.sidebar.columns(2)
    
    with col_a:
        if st.button("🗑️ Clear All", use_container_width=True):
            st.session_state.appliances = []
            st.session_state.calculator.clear_appliances()
            st.rerun()
    
    with col_b:
        if st.button("📋 Load Demo", use_container_width=True):
            load_demo_appliances()
            st.rerun()
    
    return selected_state, connection_type


def load_demo_appliances():
    """Load a demo set of appliances."""
    demo_appliances = [
        ("Ceiling Fan", 3, 75, 8, "cooling"),
        ("Air Conditioner (1.5 Ton)", 1, 1500, 6, "cooling"),
        ("LED Bulb (9W)", 6, 9, 5, "lighting"),
        ("LED TV (43 inch)", 1, 80, 4, "entertainment"),
        ("Refrigerator (Double Door)", 1, 250, 24, "kitchen"),
        ("Washing Machine (Semi-Auto)", 1, 400, 1, "laundry"),
        ("Electric Geyser (15L)", 1, 2000, 0.5, "water_heating"),
        ("Microwave Oven", 1, 1200, 0.5, "kitchen"),
        ("WiFi Router", 1, 12, 24, "computing"),
        ("Laptop", 1, 65, 6, "computing"),
    ]
    
    st.session_state.appliances = []
    st.session_state.calculator.clear_appliances()
    
    for name, qty, power, hours, category in demo_appliances:
        appliance = Appliance(
            name=name,
            power_rating=power,
            usage_hours=hours,
            quantity=qty,
            days_per_month=30,
            category=category
        )
        st.session_state.appliances.append(appliance)
        st.session_state.calculator.add_appliance(appliance)


def render_metrics_dashboard(summary: dict):
    """Render the key metrics dashboard."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">⚡ Daily Consumption</div>
            <div class="metric-value">{summary['daily_consumption_kwh']:.2f}</div>
            <div class="metric-label">kWh</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #43A047;">
            <div class="metric-label">📊 Monthly Consumption</div>
            <div class="metric-value" style="color: #43A047;">{summary['monthly_consumption_kwh']:.1f}</div>
            <div class="metric-label">kWh</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #FFA726;">
            <div class="metric-label">💰 Monthly Bill</div>
            <div class="metric-value" style="color: #FFA726;">₹{summary['monthly_bill']['total_bill']:.0f}</div>
            <div class="metric-label">estimated</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #7E57C2;">
            <div class="metric-label">📈 Avg. Rate</div>
            <div class="metric-value" style="color: #7E57C2;">₹{summary['average_cost_per_unit']:.2f}</div>
            <div class="metric-label">per unit</div>
        </div>
        """, unsafe_allow_html=True)


def render_appliance_list():
    """Render the list of added appliances."""
    st.markdown('<div class="section-header">📱 Your Appliances</div>', unsafe_allow_html=True)
    
    if not st.session_state.appliances:
        st.info("👈 Add appliances from the sidebar to get started, or click 'Load Demo' for a sample household.")
        return
    
    # Create DataFrame for display
    appliance_df = st.session_state.calculator.get_appliance_breakdown()
    
    # Display with delete buttons
    for idx, appliance in enumerate(st.session_state.appliances):
        with st.expander(f"**{appliance.name}** × {appliance.quantity} | {appliance.monthly_consumption_kwh:.2f} kWh/month"):
            col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
            
            with col1:
                st.metric("Power", f"{appliance.power_rating} W")
            with col2:
                st.metric("Usage", f"{appliance.usage_hours} hrs/day")
            with col3:
                st.metric("Monthly", f"{appliance.monthly_consumption_kwh:.2f} kWh")
            with col4:
                if st.button("🗑️", key=f"del_{idx}"):
                    st.session_state.appliances.pop(idx)
                    st.session_state.calculator.remove_appliance(idx)
                    st.rerun()
    
    # Show summary table
    if not appliance_df.empty:
        st.markdown("#### 📊 Consumption Summary")
        st.dataframe(
            appliance_df[["Appliance", "Quantity", "Power (W)", "Hours/Day", "Monthly (kWh)", "Contribution (%)", "Est. Cost (₹)"]],
            use_container_width=True,
            hide_index=True
        )


def render_visualizations():
    """Render consumption visualizations."""
    st.markdown('<div class="section-header">📈 Consumption Analysis</div>', unsafe_allow_html=True)
    
    if not st.session_state.appliances:
        st.warning("Add appliances to see visualizations.")
        return
    
    appliance_df = st.session_state.calculator.get_appliance_breakdown()
    category_df = st.session_state.calculator.get_category_breakdown()
    
    tab1, tab2, tab3 = st.tabs(["🥧 Appliance Breakdown", "📊 Category Analysis", "💰 Bill Breakdown"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            fig_pie = create_consumption_pie_chart(
                appliance_df,
                values_col="Monthly (kWh)",
                names_col="Appliance"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            fig_bar = create_consumption_bar_chart(
                appliance_df,
                x_col="Appliance",
                y_col="Monthly (kWh)",
                color_col="Category",
                orientation="h"
            )
            st.plotly_chart(fig_bar, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            fig_cat = create_category_breakdown_chart(category_df)
            st.plotly_chart(fig_cat, use_container_width=True)
        
        with col2:
            # Category-wise cost breakdown
            if not category_df.empty:
                fig_cat_pie = create_consumption_pie_chart(
                    category_df,
                    values_col="Est. Cost (₹)",
                    names_col="Category",
                    title="Cost Distribution by Category"
                )
                st.plotly_chart(fig_cat_pie, use_container_width=True)
    
    with tab3:
        summary = st.session_state.calculator.get_consumption_summary()
        bill_data = summary["monthly_bill"]
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_bill = create_cost_breakdown_chart(bill_data)
            st.plotly_chart(fig_bill, use_container_width=True)
        
        with col2:
            if bill_data.get("slab_breakdown"):
                fig_slab = create_tariff_slab_chart(bill_data["slab_breakdown"])
                st.plotly_chart(fig_slab, use_container_width=True)


def render_insights():
    """Render smart insights section."""
    st.markdown('<div class="section-header">💡 Smart Insights</div>', unsafe_allow_html=True)
    
    if not st.session_state.appliances:
        st.warning("Add appliances to generate insights.")
        return
    
    # Generate insights
    insights_engine = st.session_state.insights_engine
    appliance_df = st.session_state.calculator.get_appliance_breakdown()
    category_df = st.session_state.calculator.get_category_breakdown()
    summary = st.session_state.calculator.get_consumption_summary()
    
    insights = insights_engine.generate_all_insights(
        appliance_df=appliance_df,
        category_df=category_df,
        bill_data=summary["monthly_bill"],
        monthly_data=st.session_state.historical_data,
        total_monthly_kwh=summary["monthly_consumption_kwh"]
    )
    
    if insights:
        for insight in insights[:8]:
            priority_class = insight.priority.value
            
            st.markdown(f"""
            <div class="insight-card {priority_class}">
                <div class="insight-message">{insight.message}</div>
                {f'<div class="insight-details">{insight.details}</div>' if insight.details else ''}
                {f'<div class="insight-action">💡 {insight.action}</div>' if insight.action else ''}
            </div>
            """, unsafe_allow_html=True)
        
        # Summary
        summary_data = insights_engine.get_insights_summary()
        if summary_data["total_savings_potential"] > 0:
            st.success(f"💰 **Total Potential Annual Savings: ₹{summary_data['total_savings_potential']:.0f}**")
    
    # Energy saving tips
    with st.expander("📚 General Energy Saving Tips"):
        tips = ENERGY_SAVING_TIPS["general"]
        for tip in tips:
            st.markdown(f"• {tip}")


def render_ml_section():
    """Render the Machine Learning prediction section."""
    st.markdown('<div class="section-header">🤖 AI-Powered Predictions</div>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["📊 Generate Data", "🎯 Train Models", "🔮 Predictions"])
    
    with tab1:
        st.markdown("#### Generate Synthetic Historical Data")
        st.info("Generate realistic consumption data for ML model training.")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            household_size = st.selectbox(
                "Household Size",
                options=["small", "medium", "large"],
                index=1,
                format_func=lambda x: x.title()
            )
        
        with col2:
            num_months = st.slider("Months of Data", 12, 36, 24)
        
        with col3:
            st.write("")
            st.write("")
            generate_btn = st.button("🔄 Generate Dataset", use_container_width=True)
        
        if generate_btn:
            with st.spinner("Generating synthetic data..."):
                generator = SyntheticDataGenerator(seed=42)
                data = generator.generate_historical_dataset(
                    household_size=household_size,
                    num_months=num_months
                )
                st.session_state.historical_data = data
                
                # Save dataset
                data_dir = os.path.join(os.path.dirname(__file__), "data")
                filepath = generator.save_dataset(data, "electricity_consumption", data_dir)
                
                st.success(f"✅ Generated {len(data)} records! Dataset saved.")
        
        if st.session_state.historical_data is not None:
            data = st.session_state.historical_data
            
            st.markdown("#### Dataset Preview")
            st.dataframe(data.head(20), use_container_width=True)
            
            # Monthly trend from historical data
            monthly_agg = data.groupby(["year", "month", "month_name"])["monthly_consumption_kwh"].sum().reset_index()
            fig_trend = create_monthly_trend_chart(
                monthly_agg,
                date_col="month_name",
                value_col="monthly_consumption_kwh",
                title="Historical Consumption Trend"
            )
            st.plotly_chart(fig_trend, use_container_width=True)
            
            # Seasonal analysis
            fig_seasonal = create_seasonal_consumption_chart(data)
            st.plotly_chart(fig_seasonal, use_container_width=True)
    
    with tab2:
        st.markdown("#### Train Machine Learning Models")
        
        if st.session_state.historical_data is None:
            st.warning("⚠️ Please generate historical data first in the 'Generate Data' tab.")
            return
        
        st.info("Train multiple ML models and compare their performance.")
        
        # Model selection
        available_models = [
            "Linear Regression", "Ridge Regression", "Random Forest",
            "Gradient Boosting", "Decision Tree", "K-Nearest Neighbors"
        ]
        
        selected_models = st.multiselect(
            "Select models to train",
            options=available_models,
            default=["Linear Regression", "Random Forest", "Gradient Boosting"]
        )
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            test_size = st.slider("Test Size (%)", 10, 40, 20) / 100
        
        with col2:
            tune_hyperparams = st.checkbox("Hyperparameter Tuning (slower)", value=False)
        
        if st.button("🚀 Train Models", use_container_width=True):
            with st.spinner("Training models... This may take a moment."):
                # Prepare ML dataset
                ml_data = create_ml_dataset(st.session_state.historical_data)
                
                # Initialize and train predictor
                predictor = ElectricityPredictor(random_state=42)
                
                if tune_hyperparams:
                    metrics = predictor.train_with_hyperparameter_tuning(
                        ml_data,
                        test_size=test_size
                    )
                else:
                    metrics = predictor.train(
                        ml_data,
                        test_size=test_size,
                        models_to_train=selected_models
                    )
                
                st.session_state.ml_model = predictor
                
                st.success(f"✅ Trained {len(metrics)} models successfully!")
                st.info(f"🏆 Best Model: **{predictor.best_model_name}**")
        
        # Show model comparison
        if st.session_state.ml_model is not None:
            predictor = st.session_state.ml_model
            comparison_df = predictor.get_model_comparison()
            
            st.markdown("#### Model Performance Comparison")
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)
            
            # Comparison chart
            fig_comparison = create_model_comparison_chart(comparison_df, "RMSE")
            st.plotly_chart(fig_comparison, use_container_width=True)
            
            # Feature importance
            importance_df = predictor.get_feature_importance()
            if not importance_df.empty:
                st.markdown("#### Feature Importance")
                fig_importance = create_feature_importance_chart(importance_df)
                st.plotly_chart(fig_importance, use_container_width=True)
    
    with tab3:
        st.markdown("#### Predict Future Consumption")
        
        if st.session_state.ml_model is None:
            st.warning("⚠️ Please train models first in the 'Train Models' tab.")
            return
        
        predictor = st.session_state.ml_model
        
        # Model selection for prediction
        model_options = list(predictor.trained_models.keys())
        selected_model = st.selectbox(
            "Select model for prediction",
            options=model_options,
            index=model_options.index(predictor.best_model_name) if predictor.best_model_name in model_options else 0
        )
        
        if st.button("🔮 Predict Next Month", use_container_width=True):
            with st.spinner("Generating prediction..."):
                ml_data = create_ml_dataset(st.session_state.historical_data)
                prediction = predictor.predict_next_month(ml_data, selected_model)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "Predicted Consumption",
                        f"{prediction['predicted_consumption_kwh']:.1f} kWh",
                        delta=None
                    )
                
                with col2:
                    # Calculate estimated bill
                    tariff = IndianTariffStructure()
                    bill = tariff.calculate_bill(prediction['predicted_consumption_kwh'])
                    st.metric(
                        "Estimated Bill",
                        f"₹{bill['total_bill']:.0f}",
                        delta=None
                    )
                
                with col3:
                    st.metric(
                        "Confidence Range",
                        f"{prediction['confidence_interval']['lower']:.0f} - {prediction['confidence_interval']['upper']:.0f} kWh"
                    )
                
                # Show predictions from all models
                st.markdown("#### All Model Predictions")
                pred_df = pd.DataFrame([
                    {"Model": k, "Predicted kWh": v}
                    for k, v in prediction["all_model_predictions"].items()
                ])
                pred_df = pred_df.sort_values("Predicted kWh")
                st.dataframe(pred_df, use_container_width=True, hide_index=True)
        
        # Actual vs Predicted comparison (using test data)
        if st.session_state.historical_data is not None:
            st.markdown("#### Prediction Accuracy Visualization")
            
            ml_data = create_ml_dataset(st.session_state.historical_data)
            
            # Get actual values
            X, y, _ = predictor.prepare_features(ml_data)
            
            # Scale if needed
            if predictor.scaler is not None:
                X_scaled = predictor.scaler.transform(X)
            else:
                X_scaled = X
            
            # Get predictions
            predictions = predictor.trained_models[selected_model].predict(X_scaled)
            predictions = np.maximum(predictions, 0)
            
            # Create labels
            labels = [f"Month {i+1}" for i in range(len(y))]
            
            fig_pred = create_prediction_chart(
                actual_values=y.tolist(),
                predicted_values=predictions.tolist(),
                labels=labels,
                title=f"Actual vs Predicted ({selected_model})"
            )
            st.plotly_chart(fig_pred, use_container_width=True)


def render_state_comparison():
    """Render state-wise tariff comparison."""
    st.markdown('<div class="section-header">🗺️ State Tariff Comparison</div>', unsafe_allow_html=True)
    
    if not st.session_state.appliances:
        st.warning("Add appliances to compare tariffs across states.")
        return
    
    comparison_df = st.session_state.calculator.compare_tariff_states()
    
    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )
    
    # Highlight best and worst
    min_bill = comparison_df["Total Bill"].min()
    max_bill = comparison_df["Total Bill"].max()
    
    col1, col2 = st.columns(2)
    
    with col1:
        cheapest = comparison_df[comparison_df["Total Bill"] == min_bill].iloc[0]
        st.success(f"💚 **Lowest Bill**: {cheapest['State']} - ₹{cheapest['Total Bill']:.0f}")
    
    with col2:
        expensive = comparison_df[comparison_df["Total Bill"] == max_bill].iloc[0]
        st.warning(f"🔴 **Highest Bill**: {expensive['State']} - ₹{expensive['Total Bill']:.0f}")


def main():
    """Main application entry point."""
    # Load custom CSS
    load_custom_css()
    
    # Initialize session state
    initialize_session_state()
    
    # Render header
    render_header()
    
    # Render sidebar and get configuration
    selected_state, connection_type = render_sidebar()
    
    # Main content area
    if st.session_state.appliances:
        # Get consumption summary
        summary = st.session_state.calculator.get_consumption_summary()
        
        # Render metrics dashboard
        render_metrics_dashboard(summary)
    
    # Tabs for main content
    main_tab1, main_tab2, main_tab3, main_tab4 = st.tabs([
        "🏠 My Appliances", "📊 Analytics", "🤖 AI Predictions", "💡 Insights"
    ])
    
    with main_tab1:
        render_appliance_list()
        
        if st.session_state.appliances:
            render_state_comparison()
    
    with main_tab2:
        render_visualizations()
    
    with main_tab3:
        render_ml_section()
    
    with main_tab4:
        render_insights()
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #64748b; padding: 1rem;">
            <p>⚡ Smart Electricity Consumption Analyzer | Built with Streamlit & Python</p>
            <p>💡 Make smarter energy choices and save money!</p>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
