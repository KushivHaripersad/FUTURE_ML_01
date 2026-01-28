import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px

def format_currency(value):
    """Format number as currency"""
    return f"${value:,.2f}"

def create_interactive_chart(data, x_col, y_col, chart_type='line', title='', color=None):
    """Create interactive chart based on type"""
    if chart_type == 'line':
        fig = px.line(data, x=x_col, y=y_col, title=title, color=color)
    elif chart_type == 'bar':
        fig = px.bar(data, x=x_col, y=y_col, title=title, color=color)
    elif chart_type == 'area':
        fig = px.area(data, x=x_col, y=y_col, title=title, color=color)
    elif chart_type == 'scatter':
        fig = px.scatter(data, x=x_col, y=y_col, title=title, color=color)
    else:
        fig = px.line(data, x=x_col, y=y_col, title=title, color=color)
    
    fig.update_layout(
        template='plotly_white',
        hovermode='x unified'
    )
    return fig

def calculate_business_metrics(df):
    """Calculate key business metrics"""
    metrics = {
        'total_revenue': df['Sales'].sum(),
        'total_profit': df['Profit'].sum(),
        'profit_margin': (df['Profit'].sum() / df['Sales'].sum()) * 100 if df['Sales'].sum() > 0 else 0,
        'avg_order_value': df['Sales'].mean(),
        'total_orders': len(df),
        'unique_customers': df['Customer ID'].nunique(),
        'avg_discount': df['Discount'].mean() * 100,
        'most_popular_category': df['Category'].mode()[0] if not df['Category'].mode().empty else 'N/A',
        'best_region': df['Region'].mode()[0] if not df['Region'].mode().empty else 'N/A'
    }
    return metrics

def create_time_series_analysis(df, date_col='Order Date', value_col='Sales', freq='D'):
    """Create time series analysis"""
    # Resample data
    df.set_index(date_col, inplace=True)
    ts_data = df[value_col].resample(freq).sum().reset_index()
    
    # Calculate moving averages
    ts_data['MA_7'] = ts_data[value_col].rolling(window=7).mean()
    ts_data['MA_30'] = ts_data[value_col].rolling(window=30).mean()
    
    return ts_data

def generate_forecast_report(forecast_df, historical_data, summary):
    """Generate a comprehensive forecast report"""
    report = {
        'summary': summary,
        'forecast_period': len(forecast_df),
        'forecast_dates': {
            'start': forecast_df['Date'].min().strftime('%Y-%m-%d'),
            'end': forecast_df['Date'].max().strftime('%Y-%m-%d')
        },
        'key_metrics': {
            'total_forecast': forecast_df['Predicted_Sales'].sum(),
            'average_daily': forecast_df['Predicted_Sales'].mean(),
            'peak_value': forecast_df['Predicted_Sales'].max(),
            'peak_date': forecast_df.loc[forecast_df['Predicted_Sales'].idxmax(), 'Date'].strftime('%Y-%m-%d'),
            'growth_rate': summary.get('growth_rate', 0)
        },
        'recommendations': [
            "Monitor inventory levels closely",
            "Plan marketing campaigns around peak sales days",
            "Consider regional promotions for underperforming areas",
            "Review discount strategies to maximize profit"
        ]
    }
    return report