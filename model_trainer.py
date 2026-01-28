# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.model = None
        self.scaler = StandardScaler()
        self.feature_importance = None
        self.model_metrics = {}
        
    def train_random_forest(self):
        """Train Random Forest model - our primary algorithm"""
        print("Training Random Forest Model...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest
        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        self.model_metrics = self._calculate_metrics(y_test, y_pred)
        
        # Get feature importance
        self.feature_importance = pd.DataFrame({
            'feature': self.X.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Use ASCII-safe label here
        print(f"Model trained successfully! R2 Score: {self.model_metrics['R2']:.4f}")
        
        # Save model and scaler
        joblib.dump(self.model, 'trained_model.pkl')
        joblib.dump(self.scaler, 'scaler.pkl')
        joblib.dump(self.X.columns.tolist(), 'feature_columns.pkl')
        
        return self.model_metrics
    
    def _calculate_metrics(self, y_true, y_pred):
        """Calculate evaluation metrics"""
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true != 0, y_true, 1))) * 100
        
        return {
            'MAE': round(mae, 2),
            'MSE': round(mse, 2),
            'RMSE': round(rmse, 2),
            'R2': round(r2, 4),
            'MAPE': round(mape, 2),
            'Accuracy': round((1 - mape/100) * 100, 2)
        }
    
    def get_feature_importance(self, top_n=15):
        """Get top N feature importance"""
        if self.feature_importance is not None:
            return self.feature_importance.head(top_n)
        return None
    
    def predict(self, X_new):
        """Make predictions on new data"""
        if self.model is not None:
            X_scaled = self.scaler.transform(X_new)
            return self.model.predict(X_scaled)
        return None