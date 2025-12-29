"""
Visualization Module for Smart Electricity Consumption Analyzer
Creates interactive charts and graphs using Plotly.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import APP_CONFIG


# Color palettes for consistent styling
COLORS = {
    "primary": "#1E88E5",
    "secondary": "#43A047",
    "warning": "#FFA726",
    "danger": "#EF5350",
    "purple": "#7E57C2",
    "cyan": "#26C6DA",
    "pink": "#EC407A",
    "teal": "#26A69A",
    "orange": "#FF7043",
    "indigo": "#5C6BC0",
}

CATEGORY_COLORS = {
    "cooling": "#1E88E5",
    "lighting": "#FFC107",
    "kitchen": "#4CAF50",
    "entertainment": "#9C27B0",
    "laundry": "#00BCD4",
    "water_heating": "#FF5722",
    "heating": "#E91E63",
    "computing": "#3F51B5",
    "ventilation": "#009688",
    "personal": "#795548",
    "cleaning": "#607D8B",
    "general": "#9E9E9E",
}


def create_consumption_pie_chart(
    df: pd.DataFrame,
    values_col: str = "Monthly (kWh)",
    names_col: str = "Appliance",
    title: str = "Consumption Breakdown by Appliance"
) -> go.Figure:
    """
    Create an interactive pie chart showing consumption distribution.
    
    Args:
        df: DataFrame with appliance consumption data
        values_col: Column name for values
        names_col: Column name for labels
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if df.empty:
        return go.Figure().add_annotation(
            text="No data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
    
    fig = px.pie(
        df,
        values=values_col,
        names=names_col,
        title=title,
        hole=0.4,  # Donut chart
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    
    fig.update_traces(
        textposition='inside',
        textinfo='percent+label',
        hovertemplate='<b>%{label}</b><br>Consumption: %{value:.2f} kWh<br>Percentage: %{percent:.1%}<extra></extra>'
    )
    
    fig.update_layout(
        font=dict(family="Inter, sans-serif"),
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="middle",
            y=0.5,
            xanchor="left",
            x=1.02
        ),
        margin=dict(t=60, b=40, l=40, r=120),
        height=450,
    )
    
    return fig


def create_consumption_bar_chart(
    df: pd.DataFrame,
    x_col: str = "Appliance",
    y_col: str = "Monthly (kWh)",
    color_col: Optional[str] = "Category",
    title: str = "Consumption by Appliance",
    orientation: str = "v"
) -> go.Figure:
    """
    Create an interactive bar chart for consumption comparison.
    
    Args:
        df: DataFrame with consumption data
        x_col: Column for x-axis
        y_col: Column for y-axis
        color_col: Column for color grouping
        title: Chart title
        orientation: 'v' for vertical, 'h' for horizontal
        
    Returns:
        Plotly figure
    """
    if df.empty:
        return go.Figure().add_annotation(
            text="No data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
    
    # Sort by consumption
    df_sorted = df.sort_values(y_col, ascending=True if orientation == 'h' else False)
    
    if orientation == 'h':
        fig = px.bar(
            df_sorted,
            x=y_col,
            y=x_col,
            color=color_col if color_col and color_col in df.columns else None,
            title=title,
            orientation='h',
            color_discrete_map=CATEGORY_COLORS if color_col == "Category" else None,
        )
    else:
        fig = px.bar(
            df_sorted,
            x=x_col,
            y=y_col,
            color=color_col if color_col and color_col in df.columns else None,
            title=title,
            color_discrete_map=CATEGORY_COLORS if color_col == "Category" else None,
        )
    
    fig.update_layout(
        font=dict(family="Inter, sans-serif"),
        xaxis_title=y_col if orientation == 'h' else x_col,
        yaxis_title=x_col if orientation == 'h' else y_col,
        showlegend=True if color_col else False,
        height=max(400, len(df) * 25) if orientation == 'h' else 450,
        margin=dict(t=60, b=80, l=150 if orientation == 'h' else 40, r=40),
    )
    
    if orientation == 'v':
        fig.update_xaxes(tickangle=-45)
    
    return fig


def create_category_breakdown_chart(
    df: pd.DataFrame,
    values_col: str = "Monthly (kWh)",
    names_col: str = "Category"
) -> go.Figure:
    """
    Create a category-wise consumption breakdown chart.
    
    Args:
        df: DataFrame with category data
        values_col: Column for values
        names_col: Column for category names
        
    Returns:
        Plotly figure
    """
    if df.empty:
        return go.Figure().add_annotation(
            text="No data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
    
    # Get colors for categories
    colors = [CATEGORY_COLORS.get(cat.lower().replace(" ", "_"), "#9E9E9E") 
              for cat in df[names_col]]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=df[names_col],
        y=df[values_col],
        marker_color=colors,
        text=df[values_col].round(1),
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>Consumption: %{y:.2f} kWh<extra></extra>'
    ))
    
    fig.update_layout(
        title="Consumption by Category",
        font=dict(family="Inter, sans-serif"),
        xaxis_title="Category",
        yaxis_title="Monthly Consumption (kWh)",
        height=400,
        margin=dict(t=60, b=80, l=60, r=40),
        showlegend=False,
    )
    
    fig.update_xaxes(tickangle=-30)
    
    return fig


def create_monthly_trend_chart(
    df: pd.DataFrame,
    date_col: str = "month_name",
    value_col: str = "monthly_consumption_kwh",
    title: str = "Monthly Consumption Trend"
) -> go.Figure:
    """
    Create a line chart showing monthly consumption trends.
    
    Args:
        df: DataFrame with monthly data
        date_col: Column for dates/months
        value_col: Column for consumption values
        title: Chart title
        
    Returns:
        Plotly figure
    """
    if df.empty:
        return go.Figure().add_annotation(
            text="No data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
    
    # Aggregate if needed
    if "year" in df.columns and "month" in df.columns:
        monthly_agg = df.groupby(["year", "month", date_col])[value_col].sum().reset_index()
        monthly_agg = monthly_agg.sort_values(["year", "month"])
        monthly_agg["date_label"] = monthly_agg.apply(
            lambda x: f"{x[date_col][:3]} {x['year']}", axis=1
        )
    else:
        monthly_agg = df.copy()
        monthly_agg["date_label"] = monthly_agg[date_col]
    
    fig = go.Figure()
    
    # Main line
    fig.add_trace(go.Scatter(
        x=monthly_agg["date_label"],
        y=monthly_agg[value_col],
        mode='lines+markers',
        name='Consumption',
        line=dict(color=COLORS["primary"], width=3),
        marker=dict(size=10, color=COLORS["primary"]),
        hovertemplate='<b>%{x}</b><br>Consumption: %{y:.2f} kWh<extra></extra>'
    ))
    
    # Add trend line
    if len(monthly_agg) > 2:
        z = np.polyfit(range(len(monthly_agg)), monthly_agg[value_col], 1)
        p = np.poly1d(z)
        trend_y = p(range(len(monthly_agg)))
        
        fig.add_trace(go.Scatter(
            x=monthly_agg["date_label"],
            y=trend_y,
            mode='lines',
            name='Trend',
            line=dict(color=COLORS["secondary"], width=2, dash='dash'),
            hoverinfo='skip'
        ))
    
    # Add average line
    avg = monthly_agg[value_col].mean()
    fig.add_hline(
        y=avg,
        line_dash="dot",
        line_color=COLORS["warning"],
        annotation_text=f"Average: {avg:.1f} kWh",
        annotation_position="right"
    )
    
    fig.update_layout(
        title=title,
        font=dict(family="Inter, sans-serif"),
        xaxis_title="Month",
        yaxis_title="Consumption (kWh)",
        height=450,
        margin=dict(t=60, b=80, l=60, r=100),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        hovermode='x unified'
    )
    
    fig.update_xaxes(tickangle=-45)
    
    return fig


def create_prediction_chart(
    actual_values: List[float],
    predicted_values: List[float],
    labels: List[str],
    title: str = "Actual vs Predicted Consumption"
) -> go.Figure:
    """
    Create a chart comparing actual vs predicted values.
    
    Args:
        actual_values: List of actual consumption values
        predicted_values: List of predicted values
        labels: Labels for x-axis
        title: Chart title
        
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    # Actual values
    fig.add_trace(go.Scatter(
        x=labels,
        y=actual_values,
        mode='lines+markers',
        name='Actual',
        line=dict(color=COLORS["primary"], width=3),
        marker=dict(size=10),
        hovertemplate='<b>%{x}</b><br>Actual: %{y:.2f} kWh<extra></extra>'
    ))
    
    # Predicted values
    fig.add_trace(go.Scatter(
        x=labels,
        y=predicted_values,
        mode='lines+markers',
        name='Predicted',
        line=dict(color=COLORS["secondary"], width=3),
        marker=dict(size=10, symbol='diamond'),
        hovertemplate='<b>%{x}</b><br>Predicted: %{y:.2f} kWh<extra></extra>'
    ))
    
    # Add shaded area between actual and predicted
    fig.add_trace(go.Scatter(
        x=labels + labels[::-1],
        y=list(actual_values) + list(predicted_values)[::-1],
        fill='toself',
        fillcolor='rgba(30, 136, 229, 0.1)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo='skip',
        showlegend=False
    ))
    
    fig.update_layout(
        title=title,
        font=dict(family="Inter, sans-serif"),
        xaxis_title="Period",
        yaxis_title="Consumption (kWh)",
        height=450,
        margin=dict(t=60, b=80, l=60, r=40),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        hovermode='x unified'
    )
    
    fig.update_xaxes(tickangle=-45)
    
    return fig


def create_model_comparison_chart(
    metrics_df: pd.DataFrame,
    metric_col: str = "RMSE"
) -> go.Figure:
    """
    Create a bar chart comparing model performance.
    
    Args:
        metrics_df: DataFrame with model metrics
        metric_col: Which metric to display
        
    Returns:
        Plotly figure
    """
    if metrics_df.empty:
        return go.Figure().add_annotation(
            text="No model data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
    
    df_sorted = metrics_df.sort_values(metric_col)
    
    # Color best model differently
    colors = [COLORS["secondary"] if i == 0 else COLORS["primary"] 
              for i in range(len(df_sorted))]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=df_sorted["Model"],
        y=df_sorted[metric_col],
        marker_color=colors,
        text=df_sorted[metric_col].round(2),
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>' + f'{metric_col}: ' + '%{y:.4f}<extra></extra>'
    ))
    
    fig.update_layout(
        title=f"Model Comparison by {metric_col}",
        font=dict(family="Inter, sans-serif"),
        xaxis_title="Model",
        yaxis_title=metric_col,
        height=400,
        margin=dict(t=60, b=100, l=60, r=40),
    )
    
    fig.update_xaxes(tickangle=-30)
    
    return fig


def create_feature_importance_chart(
    df: pd.DataFrame,
    feature_col: str = "Feature",
    importance_col: str = "Importance",
    top_n: int = 10
) -> go.Figure:
    """
    Create a horizontal bar chart for feature importance.
    
    Args:
        df: DataFrame with feature importance data
        feature_col: Column for feature names
        importance_col: Column for importance values
        top_n: Number of top features to show
        
    Returns:
        Plotly figure
    """
    if df.empty:
        return go.Figure().add_annotation(
            text="Feature importance not available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
    
    # Get top N features
    df_top = df.nlargest(top_n, importance_col)
    df_top = df_top.sort_values(importance_col, ascending=True)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=df_top[importance_col],
        y=df_top[feature_col],
        orientation='h',
        marker_color=COLORS["purple"],
        text=df_top[importance_col].round(4),
        textposition='outside',
        hovertemplate='<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>'
    ))
    
    fig.update_layout(
        title=f"Top {top_n} Feature Importance",
        font=dict(family="Inter, sans-serif"),
        xaxis_title="Importance",
        yaxis_title="Feature",
        height=max(350, top_n * 35),
        margin=dict(t=60, b=40, l=180, r=60),
    )
    
    return fig


def create_cost_breakdown_chart(
    bill_data: Dict,
    title: str = "Bill Breakdown"
) -> go.Figure:
    """
    Create a waterfall/bar chart showing bill breakdown.
    
    Args:
        bill_data: Dictionary with bill components
        title: Chart title
        
    Returns:
        Plotly figure
    """
    # Prepare data for waterfall
    labels = ["Energy Charges", "Fixed Charges", "Fuel Adjustment", 
              "Meter Rent", "Connection Charge", "Electricity Duty", "Total Bill"]
    
    values = [
        bill_data.get("energy_charges", 0),
        bill_data.get("fixed_charge", 0),
        bill_data.get("fuel_adjustment", 0),
        bill_data.get("meter_rent", 0),
        bill_data.get("connection_charge", 0),
        bill_data.get("electricity_duty", 0),
        bill_data.get("total_bill", 0)
    ]
    
    # Create waterfall chart
    fig = go.Figure(go.Waterfall(
        name="Bill Breakdown",
        orientation="v",
        measure=["relative", "relative", "relative", "relative", "relative", "relative", "total"],
        x=labels,
        y=values[:-1] + [0],  # Last is total
        textposition="outside",
        text=[f"₹{v:.0f}" for v in values],
        connector={"line": {"color": "rgb(63, 63, 63)"}},
        increasing={"marker": {"color": COLORS["primary"]}},
        decreasing={"marker": {"color": COLORS["danger"]}},
        totals={"marker": {"color": COLORS["secondary"]}}
    ))
    
    fig.update_layout(
        title=title,
        font=dict(family="Inter, sans-serif"),
        yaxis_title="Amount (₹)",
        height=400,
        margin=dict(t=60, b=100, l=60, r=40),
        showlegend=False
    )
    
    fig.update_xaxes(tickangle=-30)
    
    return fig


def create_tariff_slab_chart(slab_breakdown: List[Dict]) -> go.Figure:
    """
    Create a chart showing tariff slab breakdown.
    
    Args:
        slab_breakdown: List of slab dictionaries
        
    Returns:
        Plotly figure
    """
    if not slab_breakdown:
        return go.Figure().add_annotation(
            text="No slab data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
    
    df = pd.DataFrame(slab_breakdown)
    
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "bar"}, {"type": "pie"}]],
        subplot_titles=["Units per Slab", "Cost Distribution"]
    )
    
    # Bar chart for units
    fig.add_trace(
        go.Bar(
            x=df["slab"],
            y=df["units"],
            name="Units",
            marker_color=COLORS["primary"],
            text=df["units"].round(1),
            textposition='outside'
        ),
        row=1, col=1
    )
    
    # Pie chart for cost
    fig.add_trace(
        go.Pie(
            labels=df["slab"],
            values=df["cost"],
            name="Cost",
            hole=0.3,
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        title="Tariff Slab Analysis",
        font=dict(family="Inter, sans-serif"),
        height=400,
        margin=dict(t=80, b=60, l=60, r=60),
        showlegend=True
    )
    
    return fig


def create_savings_potential_chart(
    appliances: List[Dict],
    savings_data: List[Dict]
) -> go.Figure:
    """
    Create a chart showing potential savings by appliance.
    
    Args:
        appliances: List of appliance dictionaries
        savings_data: List of savings potential data
        
    Returns:
        Plotly figure
    """
    if not savings_data:
        return go.Figure().add_annotation(
            text="No savings data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
    
    df = pd.DataFrame(savings_data)
    df_sorted = df.sort_values("yearly_savings", ascending=True)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=df_sorted["yearly_savings"],
        y=df_sorted["appliance"],
        orientation='h',
        marker_color=COLORS["secondary"],
        text=[f"₹{v:.0f}" for v in df_sorted["yearly_savings"]],
        textposition='outside',
        hovertemplate='<b>%{y}</b><br>Yearly Savings: ₹%{x:.0f}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Potential Yearly Savings by Reducing Usage (1 hr/day)",
        font=dict(family="Inter, sans-serif"),
        xaxis_title="Yearly Savings (₹)",
        yaxis_title="Appliance",
        height=max(400, len(df) * 40),
        margin=dict(t=60, b=40, l=200, r=80),
    )
    
    return fig


def create_seasonal_consumption_chart(
    df: pd.DataFrame,
    season_col: str = "season",
    value_col: str = "monthly_consumption_kwh"
) -> go.Figure:
    """
    Create a chart showing seasonal consumption patterns.
    
    Args:
        df: DataFrame with seasonal data
        season_col: Column for season names
        value_col: Column for consumption values
        
    Returns:
        Plotly figure
    """
    if df.empty:
        return go.Figure().add_annotation(
            text="No seasonal data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
    
    # Aggregate by season
    seasonal_agg = df.groupby(season_col)[value_col].agg(['mean', 'std', 'count']).reset_index()
    
    # Order seasons
    season_order = ["winter", "summer", "monsoon", "autumn"]
    seasonal_agg["order"] = seasonal_agg[season_col].map(
        {s: i for i, s in enumerate(season_order)}
    )
    seasonal_agg = seasonal_agg.sort_values("order")
    
    season_colors = {
        "winter": "#2196F3",
        "summer": "#FF9800",
        "monsoon": "#4CAF50",
        "autumn": "#795548"
    }
    
    colors = [season_colors.get(s, "#9E9E9E") for s in seasonal_agg[season_col]]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=seasonal_agg[season_col].str.title(),
        y=seasonal_agg["mean"],
        marker_color=colors,
        error_y=dict(
            type='data',
            array=seasonal_agg["std"],
            visible=True
        ),
        text=seasonal_agg["mean"].round(1),
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>Avg: %{y:.1f} kWh<br>Std: %{error_y.array:.1f}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Average Consumption by Season",
        font=dict(family="Inter, sans-serif"),
        xaxis_title="Season",
        yaxis_title="Average Consumption (kWh)",
        height=400,
        margin=dict(t=60, b=60, l=60, r=40),
    )
    
    return fig


def create_dashboard_metrics(
    metrics: Dict,
    prefix: str = ""
) -> List[Dict]:
    """
    Create metric cards data for dashboard display.
    
    Args:
        metrics: Dictionary with metric values
        prefix: Prefix for metric keys
        
    Returns:
        List of metric dictionaries for display
    """
    return [
        {
            "label": "Daily Consumption",
            "value": f"{metrics.get('daily_consumption_kwh', 0):.2f}",
            "unit": "kWh",
            "icon": "⚡",
            "color": COLORS["primary"]
        },
        {
            "label": "Monthly Consumption",
            "value": f"{metrics.get('monthly_consumption_kwh', 0):.2f}",
            "unit": "kWh",
            "icon": "📊",
            "color": COLORS["secondary"]
        },
        {
            "label": "Monthly Bill",
            "value": f"₹{metrics.get('monthly_bill', {}).get('total_bill', 0):.0f}",
            "unit": "",
            "icon": "💰",
            "color": COLORS["warning"]
        },
        {
            "label": "Avg Rate",
            "value": f"₹{metrics.get('average_cost_per_unit', 0):.2f}",
            "unit": "/unit",
            "icon": "📈",
            "color": COLORS["purple"]
        },
    ]
