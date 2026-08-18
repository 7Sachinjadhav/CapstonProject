"""
Visualization Utilities using Plotly for Radar Charts, Donut Charts, and Bar Charts.
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# Sleek Dark Terminal Color Palette
DARK_BG = "#0E1117"
CARD_BG = "#1E222A"
PRIMARY_COLOR = "#00E5FF"  # Cyan glow
SECONDARY_COLOR = "#7C4DFF" # Purple glow
SUCCESS_COLOR = "#00E676"  # Bright Green
WARNING_COLOR = "#FF9100"  # Amber Orange
TEXT_COLOR = "#E0E6ED"

def create_skills_radar_chart(scores: dict) -> go.Figure:
    """Creates a sleek Plotly Radar (Spider) chart of candidate resume quality dimensions.
    
    Args:
        scores (dict): Dictionary with keys ['impact', 'relevance', 'structure', 'ats_readiness']
        
    Returns:
        go.Figure: Configured Plotly figure.
    """
    categories = ['Impact & Metrics', 'JD Relevance', 'Structure & Clarity', 'ATS Readiness']
    values = [
        scores.get('impact', 65),
        scores.get('relevance', 70),
        scores.get('structure', 80),
        scores.get('ats_readiness', 75)
    ]
    
    # Close the radar loop
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=values_closed,
        theta=categories_closed,
        fill='toself',
        name='Resume Profile',
        fillcolor='rgba(0, 229, 255, 0.25)',
        line=dict(color=PRIMARY_COLOR, width=3),
        marker=dict(size=8, color=PRIMARY_COLOR)
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                showticklabels=True,
                ticksuffix="%",
                gridcolor="#2D323E",
                color=TEXT_COLOR
            ),
            angularaxis=dict(
                gridcolor="#2D323E",
                color=TEXT_COLOR,
                tickfont=dict(size=12, color="#00E5FF")
            ),
            bgcolor=CARD_BG
        ),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        margin=dict(l=40, r=40, t=30, b=30),
        showlegend=False,
        height=320
    )
    
    return fig

def create_keyword_donut_chart(matched: int, missing: int, extra: int) -> go.Figure:
    """Creates a Plotly Donut chart displaying ATS Keyword breakdown."""
    labels = ['Matched Skills', 'Missing JD Skills', 'Extra Candidate Skills']
    values = [max(0, matched), max(0, missing), max(0, extra)]
    colors = [SUCCESS_COLOR, WARNING_COLOR, SECONDARY_COLOR]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(colors=colors, line=dict(color='#0E1117', width=2)),
        textinfo='percent+value',
        textfont=dict(color='#FFFFFF', size=13),
        hoverinfo='label+value+percent'
    )])

    fig.update_layout(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_COLOR),
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5,
            font=dict(color=TEXT_COLOR)
        ),
        height=300
    )
    
    return fig

def create_category_breakdown_bar(df: pd.DataFrame) -> go.Figure:
    """Creates a horizontal stacked bar chart showing skill match status by Category."""
    if df.empty or "Category" not in df.columns:
        fig = go.Figure()
        fig.update_layout(paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG, height=250)
        return fig

    # Group by Category and Status
    grouped = df.groupby(['Category', 'Status']).size().unstack(fill_value=0)
    
    fig = go.Figure()
    
    if "✅ Matched" in grouped.columns:
        fig.add_trace(go.Bar(
            y=grouped.index,
            x=grouped["✅ Matched"],
            name="Matched Skills",
            orientation='h',
            marker=dict(color=SUCCESS_COLOR)
        ))
        
    if "⚠️ Missing in Resume" in grouped.columns:
        fig.add_trace(go.Bar(
            y=grouped.index,
            x=grouped["⚠️ Missing in Resume"],
            name="Missing Skills",
            orientation='h',
            marker=dict(color=WARNING_COLOR)
        ))
        
    fig.update_layout(
        barmode='stack',
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_COLOR),
        xaxis=dict(title="Number of Skills", gridcolor="#2D323E", color=TEXT_COLOR),
        yaxis=dict(gridcolor="#2D323E", color=TEXT_COLOR),
        margin=dict(l=20, r=20, t=30, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=280
    )
    
    return fig
