import pandas as pd
import numpy as np
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    def __init__(self, file_path='Sample - Superstore.csv'):
        self.file_path = file_path
        self.df = None
        self.processed_df = None
        self.time_series_data = None
        
    def load_and_process(self):
        """Load and automatically process the dataset"""
        print(f"Loading dataset from: {self.file_path}")
        
        # Check if file exists
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Dataset file '{self.file_path}' not found!")
        
        # Try different encodings
        self.df = self._load_csv_with_encoding()
        
        print(f"Loaded {len(self.df)} records with {len(self.df.columns)} columns")
        
        # Create comprehensive time-based features
        self._create_time_features()
        
        # Create aggregated time series data
        self.time_series_data = self.df.groupby('Order Date')['Sales'].sum().reset_index()
        self.time_series_data.columns = ['ds', 'y']
        
        # Create lag features for time series analysis
        self._create_lag_features()
        
        # Add seasonal indicators
        self._add_seasonal_features()
        
        print("Data processing completed successfully!")
        return self.df
    
    def _load_csv_with_encoding(self):
        """Try different encodings to load the CSV file"""
        encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252', 'utf-16']
        
        for encoding in encodings:
            try:
                df = pd.read_csv(
                    self.file_path, 
                    encoding=encoding,
                    parse_dates=['Order Date', 'Ship Date'],
                    dayfirst=False,  # Assuming MM/DD/YYYY format
                    infer_datetime_format=True
                )
                print(f"Successfully loaded with {encoding} encoding")
                return df
            except UnicodeDecodeError:
                print(f"Failed with {encoding} encoding, trying next...")
                continue
            except Exception as e:
                print(f"Error with {encoding}: {str(e)}")
                continue
        
        # If all encodings fail, use error handling
        print("Trying with UTF-8 error handling...")
        try:
            df = pd.read_csv(
                self.file_path,
                encoding='utf-8',
                errors='replace',
                parse_dates=['Order Date', 'Ship Date']
            )
            return df
        except Exception as e:
            print(f"All encoding attempts failed: {str(e)}")
            raise
    
    def _create_time_features(self):
        """Create comprehensive time-based features"""
        print("Creating time features...")
        
        # Ensure datetime columns are properly formatted
        for col in ['Order Date', 'Ship Date']:
            if col in self.df.columns:
                # If not already datetime, convert
                if not pd.api.types.is_datetime64_any_dtype(self.df[col]):
                    self.df[col] = pd.to_datetime(self.df[col], errors='coerce')
        
        self.df['Year'] = self.df['Order Date'].dt.year
        self.df['Month'] = self.df['Order Date'].dt.month
        self.df['Quarter'] = self.df['Order Date'].dt.quarter
        self.df['DayOfWeek'] = self.df['Order Date'].dt.dayofweek
        self.df['DayOfMonth'] = self.df['Order Date'].dt.day
        self.df['WeekOfYear'] = self.df['Order Date'].dt.isocalendar().week
        self.df['DayOfYear'] = self.df['Order Date'].dt.dayofyear
        
        # Weekend indicator
        self.df['IsWeekend'] = (self.df['DayOfWeek'] >= 5).astype(int)
        
        # Month-Year combination
        self.df['MonthYear'] = self.df['Order Date'].dt.to_period('M').astype(str)
        
        # Financial quarter
        self.df['FinancialQuarter'] = ((self.df['Month'] - 1) // 3) + 1
        
        print("Time features created")
    
    def _create_lag_features(self):
        """Create lag features for time series analysis"""
        print("Creating lag features...")
        
        # Create sales aggregates for lag calculations
        daily_sales = self.df.groupby('Order Date').agg({
            'Sales': 'sum',
            'Quantity': 'sum',
            'Profit': 'sum'
        }).reset_index()
        
        daily_sales = daily_sales.sort_values('Order Date')
        
        # Create lag features
        for lag in [1, 7, 14, 30]:
            daily_sales[f'Sales_Lag_{lag}'] = daily_sales['Sales'].shift(lag)
            daily_sales[f'Sales_Rolling_Mean_{lag}'] = daily_sales['Sales'].rolling(lag).mean().shift(1)
        
        # Merge back with original dataframe
        self.df = pd.merge(self.df, daily_sales, on='Order Date', how='left', suffixes=('', '_Daily'))
        
        print("Lag features created")
    
    def _add_seasonal_features(self):
        """Add seasonal indicators"""
        print("Adding seasonal features...")
        
        # Season mapping
        def get_season(month):
            if month in [12, 1, 2]:
                return 'Winter'
            elif month in [3, 4, 5]:
                return 'Spring'
            elif month in [6, 7, 8]:
                return 'Summer'
            else:
                return 'Fall'
        
        self.df['Season'] = self.df['Month'].apply(get_season)
        
        # Holiday season indicator (Nov-Dec)
        self.df['IsHolidaySeason'] = ((self.df['Month'] == 11) | (self.df['Month'] == 12)).astype(int)
        
        # End of quarter indicator
        self.df['IsEndOfQuarter'] = (self.df['DayOfMonth'] >= 25).astype(int)
        
        print("Seasonal features added")
    
    def prepare_training_data(self, target_column='Sales'):
        """Prepare data for model training"""
        print("Preparing training data...")
        
        # Ensure all required columns are present
        required_columns = ['Quantity', 'Discount', 'Profit', 'Order Date', 'Sales']
        missing_columns = [col for col in required_columns if col not in self.df.columns]
        
        if missing_columns:
            print(f"Missing columns: {missing_columns}")
            # Try to create missing columns or use defaults
            if 'Quantity' not in self.df.columns:
                self.df['Quantity'] = 1
            if 'Discount' not in self.df.columns:
                self.df['Discount'] = 0
            if 'Profit' not in self.df.columns:
                self.df['Profit'] = self.df['Sales'] * 0.2  # Assume 20% profit
        
        # Select relevant features
        numerical_features = [
            'Quantity', 'Discount', 'Profit', 'Year', 'Month', 'Quarter',
            'DayOfWeek', 'DayOfMonth', 'WeekOfYear', 'IsWeekend',
            'Sales_Lag_1', 'Sales_Lag_7', 'Sales_Lag_14',
            'Sales_Rolling_Mean_7', 'Sales_Rolling_Mean_14',
            'IsHolidaySeason', 'IsEndOfQuarter'
        ]
        
        categorical_features = ['Category', 'Sub-Category', 'Region', 'Segment', 'Season']
        
        # Check which categorical features exist
        available_categorical = [f for f in categorical_features if f in self.df.columns]
        
        # Create feature matrix
        features = [f for f in numerical_features if f in self.df.columns]
        
        # Add dummy variables for categorical features
        for cat_feature in available_categorical:
            try:
                dummies = pd.get_dummies(self.df[cat_feature], prefix=cat_feature, drop_first=True)
                self.df = pd.concat([self.df, dummies], axis=1)
                features.extend(dummies.columns.tolist())
            except Exception as e:
                print(f"Could not create dummies for {cat_feature}: {e}")
        
        # Remove rows with missing values
        self.processed_df = self.df.dropna(subset=features + [target_column])
        
        X = self.processed_df[features]
        y = self.processed_df[target_column]
        
        print(f"Training data prepared: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y, features
    
    def get_summary_statistics(self):
        """Get comprehensive summary statistics"""
        if self.df is None or len(self.df) == 0:
            return {
                'total_sales': 0,
                'average_sales': 0,
                'total_orders': 0,
                'average_profit': 0,
                'profit_margin': 0,
                'unique_customers': 0,
                'start_date': 'N/A',
                'end_date': 'N/A',
                'total_days': 0,
                'categories': [],
                'regions': []
            }
        
        summary = {
            'total_sales': float(self.df['Sales'].sum()),
            'average_sales': float(self.df['Sales'].mean()),
            'total_orders': len(self.df),
            'average_profit': float(self.df['Profit'].mean()),
            'profit_margin': float((self.df['Profit'].sum() / self.df['Sales'].sum()) * 100) if self.df['Sales'].sum() > 0 else 0,
            'unique_customers': int(self.df['Customer ID'].nunique()) if 'Customer ID' in self.df.columns else 0,
            'start_date': self.df['Order Date'].min().strftime('%Y-%m-%d') if not self.df['Order Date'].empty else 'N/A',
            'end_date': self.df['Order Date'].max().strftime('%Y-%m-%d') if not self.df['Order Date'].empty else 'N/A',
            'total_days': int((self.df['Order Date'].max() - self.df['Order Date'].min()).days) if len(self.df) > 1 else 0,
            'categories': list(self.df['Category'].unique()) if 'Category' in self.df.columns else [],
            'regions': list(self.df['Region'].unique()) if 'Region' in self.df.columns else []
        }
        return summary