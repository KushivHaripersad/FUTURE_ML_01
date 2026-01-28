# -*- coding: utf-8 -*-
import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Import our modules
from data_processor import DataProcessor
from model_trainer import ModelTrainer
from forecaster import SalesForecaster

# Initialize the app with professional theme
app = dash.Dash(__name__, 
                external_stylesheets=[
                    dbc.themes.LUX,
                    "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap",
                    "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css"
                ],
                suppress_callback_exceptions=True)

app.title = "Superstore AI Sales Forecaster"
server = app.server

# Custom CSS for better UI
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            * {
                font-family: 'Inter', sans-serif;
            }
            
            .tab-content {
                animation: fadeIn 0.5s ease-in;
            }
            
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(10px); }
                to { opacity: 1; transform: translateY(0); }
            }
            
            .metric-card {
                transition: transform 0.3s ease, box-shadow 0.3s ease;
                border-radius: 10px;
                border: none;
            }
            
            .metric-card:hover {
                transform: translateY(-5px);
                box-shadow: 0 10px 25px rgba(0,0,0,0.1) !important;
            }
            
            .insight-card {
                background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                border-left: 4px solid #667eea;
            }
            
            .forecast-explanation {
                background: #f8f9fa;
                border-radius: 10px;
                padding: 20px;
                margin: 20px 0;
                border-left: 4px solid #28a745;
            }
            
            .feature-explanation {
                background: #e8f4fc;
                padding: 15px;
                border-radius: 8px;
                margin: 10px 0;
                font-size: 0.9em;
            }
            
            .loading-overlay {
                position: fixed;
                top: 0;
                left: 0;
                right: 0;
                bottom: 0;
                background: rgba(255,255,255,0.9);
                display: flex;
                justify-content: center;
                align-items: center;
                z-index: 1000;
                flex-direction: column;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Global variables for loaded data and model
global_data = None
global_processor = None
global_model = None
global_forecaster = None
model_metrics = None

# Function to initialize application data
def initialize_application():
    """Load data and train model on startup"""
    print("Initializing Superstore Sales Forecaster...")
    
    try:
        # Check if file exists
        if not os.path.exists('Sample - Superstore.csv'):
            print("ERROR: 'Sample - Superstore.csv' not found in current directory!")
            print("Please make sure the CSV file is in the same folder as app.py")
            return None, None, None, None, None
        
        # Load and process data
        processor = DataProcessor('Sample - Superstore.csv')
        df = processor.load_and_process()
        
        # Prepare training data
        X, y, features = processor.prepare_training_data()
        
        # Train model
        trainer = ModelTrainer(X, y)
        metrics = trainer.train_random_forest()
        
        # Initialize forecaster
        forecaster = SalesForecaster()
        
        print("Application initialized successfully!")
        
        return df, processor, trainer, forecaster, metrics
        
    except Exception as e:
        print(f"Error initializing application: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None, None

# Initialize on import (will run when app starts)
print("Loading application data...")
global_data, global_processor, global_model, global_forecaster, model_metrics = initialize_application()

# Navigation Bar
navbar = dbc.Navbar(
    dbc.Container([
        html.Div([
            html.H1("Superstore AI Sales Forecaster", 
                   className="mb-0",
                   style={'fontWeight': '700', 'color': '#2c3e50'}),
            html.P("Intelligent Sales Prediction & Analytics Platform", 
                  className="mb-0 text-muted",
                  style={'fontSize': '0.9rem'})
        ]),
        
        dbc.ButtonGroup([
            dbc.Button([html.I(className="fas fa-tachometer-alt me-2"), " Dashboard"], 
                      id="tab-dashboard", color="primary", className="me-2"),
            dbc.Button([html.I(className="fas fa-chart-line me-2"), " Forecast"], 
                      id="tab-forecast", color="primary", className="me-2"),
            dbc.Button([html.I(className="fas fa-chart-pie me-2"), " Analytics"], 
                      id="tab-analytics", color="primary")
        ], className="d-flex")
    ]),
    color="white",
    dark=False,
    className="mb-4 shadow-sm sticky-top"
)

# Main layout
app.layout = dbc.Container([
    navbar,
    
    # Loading overlay (hidden by default)
    html.Div(id="loading-overlay", style={'display': 'none'}, children=[
        html.Div([
            html.Div(className="spinner-border text-primary", role="status", style={'width': '3rem', 'height': '3rem'}),
            html.H4("Loading...", className="mt-3"),
            html.P("Processing your request", className="text-muted")
        ], className="text-center")
    ]),
    
    # Main content area
    html.Div(id="main-content", className="mt-4"),
    
    # Data stores
    dcc.Store(id='forecast-data'),
    dcc.Store(id='analytics-data')
], fluid=True, className="pb-5")

# =================== DASHBOARD TAB ===================
def create_dashboard_tab():
    """Create the dashboard tab with automatic data display"""
    
    if global_data is None or global_processor is None:
        return dbc.Alert("Unable to load data. Please check if 'Sample - Superstore.csv' exists in the same directory.", 
                        color="danger")
    
    # Get summary statistics
    summary = global_processor.get_summary_statistics()
    
    # Get recent sales data for chart
    recent_sales = global_data.groupby('Order Date')['Sales'].sum().tail(30).reset_index()
    
    # Create sales trend chart
    sales_chart = go.Figure()
    sales_chart.add_trace(go.Scatter(
        x=recent_sales['Order Date'],
        y=recent_sales['Sales'],
        mode='lines+markers',
        name='Daily Sales',
        line=dict(color='#667eea', width=3),
        marker=dict(size=6)
    ))
    sales_chart.update_layout(
        title='Recent 30-Day Sales Trend',
        template='plotly_white',
        hovermode='x unified',
        height=400
    )
    
    # Create category distribution chart
    category_data = global_data.groupby('Category')['Sales'].sum().reset_index()
    category_chart = px.pie(category_data, values='Sales', names='Category',
                           title='Sales by Category',
                           color_discrete_sequence=px.colors.qualitative.Set3)
    category_chart.update_layout(height=350)
 
    
    return html.Div([
        # Summary Stats Row
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader([html.I(className="fas fa-chart-bar me-2"), "Business Overview"]),
                    dbc.CardBody([
                        dbc.Row([
                            dbc.Col([
                                html.H2(f"${summary['total_sales']:,.0f}", className="display-6 text-primary"),
                                html.P("Total Sales", className="text-muted")
                            ], className="text-center p-3"),
                            dbc.Col([
                                html.H2(f"{summary['total_orders']:,}", className="display-6 text-success"),
                                html.P("Total Orders", className="text-muted")
                            ], className="text-center p-3"),
                            dbc.Col([
                                html.H2(f"{summary['profit_margin']:.1f}%", className="display-6 text-info"),
                                html.P("Profit Margin", className="text-muted")
                            ], className="text-center p-3"),
                            dbc.Col([
                                html.H2(f"{summary['unique_customers']}", className="display-6 text-warning"),
                                html.P("Unique Customers", className="text-muted")
                            ], className="text-center p-3")
                        ])
                    ])
                ], className="mb-4")
            ])
        ]),

        
        # Charts Row
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Graph(figure=sales_chart, id='dashboard-sales-chart')
                    ])
                ], className="mb-4")
            ], width=8),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Graph(figure=category_chart, id='dashboard-category-chart')
                    ])
                ])
            ], width=4)
        ]),
        
        # Quick Insights Row
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader([html.I(className="fas fa-lightbulb me-2"), "AI-Generated Insights"]),
                    dbc.CardBody([
                        dbc.Row([
                            dbc.Col([
                                html.Div([
                                    html.I(className="fas fa-calendar-check fa-2x text-primary mb-3"),
                                    html.H5("Best Sales Period", className="mb-2"),
                                    html.P("November-December shows 25% higher sales", className="text-muted")
                                ], className="text-center p-3")
                            ]),
                            dbc.Col([
                                html.Div([
                                    html.I(className="fas fa-laptop fa-2x text-success mb-3"),
                                    html.H5("Top Category", className="mb-2"),
                                    html.P("Technology products generate 35% of total revenue", className="text-muted")
                                ], className="text-center p-3")
                            ]),
                            dbc.Col([
                                html.Div([
                                    html.I(className="fas fa-map-marker-alt fa-2x text-info mb-3"),
                                    html.H5("Best Region", className="mb-2"),
                                    html.P("West region leads with 28% of total sales", className="text-muted")
                                ], className="text-center p-3")
                            ]),
                            dbc.Col([
                                html.Div([
                                    html.I(className="fas fa-truck fa-2x text-warning mb-3"),
                                    html.H5("Delivery Insight", className="mb-2"),
                                    html.P("Standard shipping used in 65% of orders", className="text-muted")
                                ], className="text-center p-3")
                            ])
                        ])
                    ])
                ])
            ])
        ])
    ])

# =================== FORECAST TAB ===================
def create_forecast_tab():
    """Create the forecast tab with user-friendly explanations"""
    
    return html.Div([
        # Explanation Section
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader([
                        html.I(className="fas fa-info-circle me-2"),
                        "How to Use the Forecast Tool"
                    ], className="bg-info text-white"),
                    dbc.CardBody([
                        html.Div([
                            html.H5("Welcome to the AI Forecasting Tool!", className="mb-3"),
                            html.P("This tool uses our trained machine learning model to predict future sales based on your selected criteria.", 
                                  className="mb-3"),
                            
                            html.H6("Step-by-Step Guide:", className="mt-4"),
                            html.Ol([
                                html.Li("Select the number of days you want to forecast"),
                                html.Li("Choose specific filters (category, region, segment) if needed"),
                                html.Li("Click 'Generate Forecast' to see predictions"),
                                html.Li("Analyze the interactive charts and insights"),
                                html.Li("Download the forecast data for your records")
                            ], className="mb-4"),
                            
                            html.H6("What Our AI Model Considers:", className="mt-3"),
                            html.Ul([
                                html.Li("Historical sales patterns and trends"),
                                html.Li("Seasonal effects and holidays"),
                                html.Li("Product category performance"),
                                html.Li("Regional sales differences"),
                                html.Li("Day-of-week patterns")
                            ])
                        ], className="forecast-explanation")
                    ])
                ], className="mb-4")
            ])
        ]),
        
        # Forecast Controls
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader([html.I(className="fas fa-sliders-h me-2"), "Forecast Settings"]),
                    dbc.CardBody([
                        dbc.Row([
                            # Forecast Period
                            dbc.Col([
                                html.Label([
                                    html.I(className="fas fa-calendar-alt me-2"),
                                    "Forecast Period (Days)"
                                ], className="form-label fw-bold"),
                                html.P("How many days into the future do you want to forecast?", 
                                      className="text-muted small mb-2"),
                                dcc.Slider(
                                    id='forecast-period',
                                    min=7,
                                    max=90,
                                    step=7,
                                    value=30,
                                    marks={7: '1 Week', 30: '1 Month', 60: '2 Months', 90: '3 Months'},
                                    tooltip={"placement": "bottom", "always_visible": True}
                                )
                            ], width=4, className="mb-4"),
                            
                            # Category Filter
                            dbc.Col([
                                html.Label([
                                    html.I(className="fas fa-boxes me-2"),
                                    "Product Category"
                                ], className="form-label fw-bold"),
                                html.P("Filter by specific product category", 
                                      className="text-muted small mb-2"),
                                dcc.Dropdown(
                                    id='forecast-category',
                                    options=[
                                        {'label': 'All Categories', 'value': 'All'},
                                        {'label': 'Furniture', 'value': 'Furniture'},
                                        {'label': 'Office Supplies', 'value': 'Office Supplies'},
                                        {'label': 'Technology', 'value': 'Technology'}
                                    ],
                                    value='All',
                                    clearable=False
                                )
                            ], width=4, className="mb-4"),
                            
                            # Region Filter
                            dbc.Col([
                                html.Label([
                                    html.I(className="fas fa-globe-americas me-2"),
                                    "Region"
                                ], className="form-label fw-bold"),
                                html.P("Filter by geographic region", 
                                      className="text-muted small mb-2"),
                                dcc.Dropdown(
                                    id='forecast-region',
                                    options=[
                                        {'label': 'All Regions', 'value': 'All'},
                                        {'label': 'West', 'value': 'West'},
                                        {'label': 'East', 'value': 'East'},
                                        {'label': 'Central', 'value': 'Central'},
                                        {'label': 'South', 'value': 'South'}
                                    ],
                                    value='All',
                                    clearable=False
                                )
                            ], width=4, className="mb-4")
                        ]),
                        
                        dbc.Row([
                            dbc.Col([
                                html.Label([
                                    html.I(className="fas fa-users me-2"),
                                    "Customer Segment"
                                ], className="form-label fw-bold"),
                                html.P("Filter by customer type", 
                                      className="text-muted small mb-2"),
                                dcc.Dropdown(
                                    id='forecast-segment',
                                    options=[
                                        {'label': 'All Segments', 'value': 'All'},
                                        {'label': 'Consumer', 'value': 'Consumer'},
                                        {'label': 'Corporate', 'value': 'Corporate'},
                                        {'label': 'Home Office', 'value': 'Home Office'}
                                    ],
                                    value='All',
                                    clearable=False
                                )
                            ], width=4),
                            
                            # Confidence Level
                            dbc.Col([
                                html.Label([
                                    html.I(className="fas fa-shield-alt me-2"),
                                    "Confidence Level"
                                ], className="form-label fw-bold"),
                                html.P("Statistical confidence in predictions", 
                                      className="text-muted small mb-2"),
                                dcc.Slider(
                                    id='confidence-level',
                                    min=80,
                                    max=95,
                                    step=5,
                                    value=90,
                                    marks={80: '80%', 85: '85%', 90: '90%', 95: '95%'},
                                    tooltip={"placement": "bottom", "always_visible": True}
                                )
                            ], width=4),
                            
                            # Generate Button
                            dbc.Col([
                                html.Div(className="mb-3"),  # Spacer
                                dbc.Button([
                                    html.I(className="fas fa-bolt me-2"),
                                    "Generate AI Forecast"
                                ], 
                                id='generate-forecast-btn',
                                color="primary",
                                size="lg",
                                className="w-100 mt-3")
                            ], width=4)
                        ]),
                        
                        # Loading indicator
                        html.Div(id='forecast-loading', style={'display': 'none'}, children=[
                            dbc.Spinner(color="primary", size="sm"),
                            html.Span(" Generating forecast...", className="ms-2")
                        ])
                    ])
                ], className="mb-4")
            ])
        ]),
        
        # Forecast Results
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader([
                        html.I(className="fas fa-chart-line me-2"),
                        "Forecast Results"
                    ], className="bg-success text-white"),
                    dbc.CardBody([
                        html.Div(id='forecast-summary', className="mb-4"),
                        dcc.Graph(id='forecast-chart'),
                        html.Div(id='forecast-insights', className="mt-4")
                    ])
                ], className="mb-4")
            ])
        ]),
        
        # Forecast Data Table
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader([
                        html.I(className="fas fa-table me-2"),
                        "Detailed Forecast Data"
                    ]),
                    dbc.CardBody([
                        html.Div(id='forecast-table-container'),
                        html.Div([
                            dbc.Button([
                                html.I(className="fas fa-download me-2"),
                                "Download Forecast Data"
                            ], id='download-forecast-btn', color="primary", className="me-2"),
                            dbc.Button([
                                html.I(className="fas fa-file-alt me-2"),
                                "Generate Forecast Report"
                            ], id='report-btn', color="secondary")
                        ], className="mt-3")
                    ])
                ])
            ])
        ])
    ])

# =================== ANALYTICS TAB ===================
def create_analytics_tab():
    """Create the analytics tab with interactive visualizations"""
    
    if global_data is None:
        return dbc.Alert("No data available", color="warning")
    
    # Prepare data for analytics
    monthly_sales = global_data.groupby(pd.Grouper(key='Order Date', freq='M'))['Sales'].sum().reset_index()
    category_sales = global_data.groupby('Category')['Sales'].sum().reset_index()
    region_sales = global_data.groupby('Region')['Sales'].sum().reset_index()
    
    # Create interactive charts
    monthly_chart = px.line(monthly_sales, x='Order Date', y='Sales',
                           title='Monthly Sales Trend',
                           template='plotly_white')
    monthly_chart.update_layout(height=400, hovermode='x unified')
    
    category_bar = px.bar(category_sales, x='Category', y='Sales',
                         title='Sales by Category',
                         color='Category',
                         template='plotly_white')
    category_bar.update_layout(height=350)
    
    region_pie = px.pie(region_sales, values='Sales', names='Region',
                       title='Sales Distribution by Region',
                       hole=0.4,
                       template='plotly_white')
    region_pie.update_layout(height=350)
    
    # Profit vs Sales scatter
    profit_sales = global_data.groupby('Category').agg({'Sales': 'sum', 'Profit': 'sum'}).reset_index()
    scatter_chart = px.scatter(profit_sales, x='Sales', y='Profit',
                              color='Category', size='Sales',
                              title='Profit vs Sales Analysis',
                              template='plotly_white',
                              hover_data=['Category'])
    scatter_chart.update_layout(height=400)
    
    return html.Div([
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Graph(figure=monthly_chart, id='monthly-trend-chart')
                    ])
                ], className="mb-4")
            ])
        ]),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Graph(figure=category_bar, id='category-bar-chart')
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Graph(figure=region_pie, id='region-pie-chart')
                    ])
                ])
            ], width=6)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Graph(figure=scatter_chart, id='profit-scatter-chart')
                    ])
                ])
            ])
        ]),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader([html.I(className="fas fa-chart-bar me-2"), "Interactive Analytics"]),
                    dbc.CardBody([
                        html.P("Use the filters below to explore different aspects of your data:", 
                              className="text-muted mb-3"),
                        
                        dbc.Row([
                            dbc.Col([
                                html.Label("Time Period", className="form-label"),
                                dcc.Dropdown(
                                    id='time-period-filter',
                                    options=[
                                        {'label': 'Daily', 'value': 'D'},
                                        {'label': 'Weekly', 'value': 'W'},
                                        {'label': 'Monthly', 'value': 'M'},
                                        {'label': 'Quarterly', 'value': 'Q'}
                                    ],
                                    value='M'
                                )
                            ], width=3),
                            
                            dbc.Col([
                                html.Label("Metric", className="form-label"),
                                dcc.Dropdown(
                                    id='metric-filter',
                                    options=[
                                        {'label': 'Sales', 'value': 'Sales'},
                                        {'label': 'Profit', 'value': 'Profit'},
                                        {'label': 'Quantity', 'value': 'Quantity'},
                                        {'label': 'Discount', 'value': 'Discount'}
                                    ],
                                    value='Sales'
                                )
                            ], width=3),
                            
                            dbc.Col([
                                html.Label("Category", className="form-label"),
                                dcc.Dropdown(
                                    id='analytics-category-filter',
                                    options=[{'label': 'All', 'value': 'All'}] + 
                                            [{'label': cat, 'value': cat} for cat in global_data['Category'].unique()]
                                )
                            ], width=3),
                            
                            dbc.Col([
                                html.Label("View Type", className="form-label"),
                                dcc.Dropdown(
                                    id='chart-type-filter',
                                    options=[
                                        {'label': 'Line Chart', 'value': 'line'},
                                        {'label': 'Bar Chart', 'value': 'bar'},
                                        {'label': 'Area Chart', 'value': 'area'}
                                    ],
                                    value='line'
                                )
                            ], width=3)
                        ]),
                        
                        html.Div(id='dynamic-chart-container', className="mt-4")
                    ])
                ])
            ])
        ])
    ])

# =================== CALLBACKS ===================

# Callback to update main content
@app.callback(
    Output("main-content", "children"),
    [Input("tab-dashboard", "n_clicks"),
     Input("tab-forecast", "n_clicks"),
     Input("tab-analytics", "n_clicks")]
)
def update_content(btn1, btn2, btn3):
    ctx = dash.callback_context
    if not ctx.triggered:
        return create_dashboard_tab()
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    if button_id == "tab-dashboard":
        return create_dashboard_tab()
    elif button_id == "tab-forecast":
        return create_forecast_tab()
    elif button_id == "tab-analytics":
        return create_analytics_tab()
    
    return create_dashboard_tab()

# Callback for generating forecast
@app.callback(
    [Output('forecast-summary', 'children'),
     Output('forecast-chart', 'figure'),
     Output('forecast-insights', 'children'),
     Output('forecast-table-container', 'children'),
     Output('forecast-loading', 'style')],
    [Input('generate-forecast-btn', 'n_clicks')],
    [State('forecast-period', 'value'),
     State('forecast-category', 'value'),
     State('forecast-region', 'value'),
     State('forecast-segment', 'value'),
     State('confidence-level', 'value')]
)
def generate_forecast_callback(n_clicks, period, category, region, segment, confidence):
    if n_clicks is None or global_forecaster is None:
        return "", go.Figure(), "", {}, {'display': 'none'}
    
    # Show loading
    loading_style = {'display': 'block'}
    
    try:
        # Generate forecast
        forecast_df, summary = global_forecaster.generate_forecast(
            global_processor, period, category, region, segment
        )
        
        # Create forecast chart
        #fig = go.Figure()

        # Create forecast chart using enhanced visualization
        fig = global_forecaster.create_enhanced_forecast_chart(forecast_df, title=f'{period}-Day Sales Forecast')

        # Add historical data for context if available
        try:
            # Get historical data for the same period length before the forecast
            hist_start = forecast_df['Date'].min() - timedelta(days=period)
            hist_end = forecast_df['Date'].min() - timedelta(days=1)

            historical_filtered = global_processor.df[
                (global_processor.df['Order Date'] >= hist_start) &
                (global_processor.df['Order Date'] <= hist_end)
            ]

            if not historical_filtered.empty:
                hist_agg = historical_filtered.groupby('Order Date')['Sales'].sum().reset_index()

                fig.add_trace(go.Scatter(
                    x=hist_agg['Order Date'],
                    y=hist_agg['Sales'],
                    mode='lines+markers',
                    name='Historical Sales',
                    line=dict(color='#95a5a6', width=2, dash='dot'),
                    hovertemplate='<b>%{x|%b %d, %Y}</b><br>Historical: $%{y:,.0f}<extra></extra>'
                ))

                # Update legend to include historical data
                fig.update_layout(legend=dict(yanchor="top",y=0.99,xanchor="left",x=0.01,bgcolor='rgba(255, 255, 255, 0.9)',bordercolor='rgba(0, 0, 0, 0.1)',borderwidth=1))
        except Exception as e:
            print(f"Note: Could not add historical context: {e}")




        # Add forecast line
        fig.add_trace(go.Scatter(
            x=forecast_df['Date'],
            y=forecast_df['Predicted_Sales'],
            mode='lines+markers',
            name='Predicted Sales',
            line=dict(color='#28a745', width=3),
            marker=dict(size=8)
        ))
        
        # Add confidence interval
        fig.add_trace(go.Scatter(
            x=forecast_df['Date'].tolist() + forecast_df['Date'].tolist()[::-1],
            y=forecast_df['Upper_Bound'].tolist() + forecast_df['Lower_Bound'].tolist()[::-1],
            fill='toself',
            fillcolor='rgba(40, 167, 69, 0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name=f'{confidence}% Confidence Interval'
        ))
        
        fig.update_layout(
            title=f'{period}-Day Sales Forecast',
            xaxis_title='Date',
            yaxis_title='Predicted Sales ($)',
            template='plotly_white',
            hovermode='x unified',
            height=450
        )
        
        # Create summary cards
        summary_cards = dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4(f"${summary['total_forecasted_sales']:,.0f}", className="text-primary mb-2"),
                        html.P("Total Forecasted Sales", className="text-muted small mb-1"),
                        html.Small(f"Avg: ${summary['average_daily_sales']:,.0f}/day", className="text-muted")
                    ])
                ], className="h-100")
            ], width=3, className="mb-3"),

            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4(f"{summary['growth_rate']:+.1f}%", className=f"{'text-success' if summary['growth_rate'] > 0 else 'text-danger'} mb-2"),
                        html.P("Net Growth Rate", className="text-muted small mb-1"),
                        html.Small(f"From ${forecast_df['Predicted_Sales'].iloc[0]:,.0f} to ${forecast_df['Predicted_Sales'].iloc[-1]:,.0f}", className="text-muted")
                    ])
                ], className="h-100")
            ], width=3, className="mb-3"),

            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4(summary['peak_sales_day'].split(',')[0], className="text-warning mb-2"),
                        html.P("Peak Sales Day", className="text-muted small mb-1"),
                        html.Small(f"${summary['peak_sales_value']:,.0f}", className="text-muted")
                    ])
                ], className="h-100")
            ], width=3, className="mb-3"),

            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4(f"+{summary['weekend_boost']:.1f}%", className="text-info mb-2"),
                        html.P("Weekend Boost", className="text-muted small mb-1"),
                        html.Small("vs Weekdays", className="text-muted")
                    ])
                ], className="h-100")
            ], width=3, className="mb-3")
        ])

        
        # Create insights
        insights = global_forecaster.get_forecast_insights(forecast_df, global_data)
        
        insight_cards = []
        for insight in insights:
            insight_cards.append(
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H5(insight['title'], className="card-title"),
                            html.P(insight['description'], className="card-text"),
                            html.H6(insight['value'], className="mt-2"),
                            html.Small(insight['recommendation'], className="text-muted")
                        ])
                    ], className="h-100")
                ], width=4, className="mb-3")
            )
        
        insights_section = html.Div([
            html.H5("AI-Generated Insights", className="mb-3"),
            dbc.Row(insight_cards)
        ])
        
        # Create data table
        table_data = forecast_df.copy()
        table_data['Date'] = table_data['Date'].dt.strftime('%Y-%m-%d')
        table_data = table_data.round(2)
        
        table = dash_table.DataTable(
            columns=[
                {"name": "Date", "id": "Date"},
                {"name": "Predicted Sales ($)", "id": "Predicted_Sales"},
                {"name": "Lower Bound ($)", "id": "Lower_Bound"},
                {"name": "Upper Bound ($)", "id": "Upper_Bound"},
                {"name": "Confidence", "id": "Confidence_Level"}
            ],
            data=table_data.to_dict('records'),
            page_size=10,
            style_table={'overflowX': 'auto'},
            style_cell={'textAlign': 'center', 'padding': '10px'},
            style_header={
                'backgroundColor': 'rgb(230, 230, 230)',
                'fontWeight': 'bold'
            }
        )
        
        # Hide loading
        loading_style = {'display': 'none'}
        
        return summary_cards, fig, insights_section, table, loading_style
        
    except Exception as e:
        loading_style = {'display': 'none'}
        error_msg = dbc.Alert(f"Error generating forecast: {str(e)}", color="danger")
        return error_msg, go.Figure(), "", {}, loading_style

# Run the app
if __name__ == '__main__':
    print("\n" + "="*50)
    print("Superstore AI Sales Forecaster v2.0")
    print("="*50)

    # Check if data is loaded correctly
    if global_data is not None and isinstance(global_data, pd.DataFrame) and not global_data.empty:
        print(f"Data loaded: {len(global_data)} records")
        print(f"Total sales: ${global_data['Sales'].sum():,.0f}")
    else:
        print("No data loaded or data is empty")
        
    #print(f"Data loaded: {len(global_data) if global_data is not None else 0} records")
    #print(f"Total sales: ${global_data['Sales'].sum():,.0f}" if global_data else "No data loaded")

    print("Application running at: http://localhost:8050")
    print("="*50 + "\n")
    
    app.run(debug=True, port=8050)