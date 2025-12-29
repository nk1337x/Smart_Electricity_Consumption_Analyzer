"""
Machine Learning Models Module for Smart Electricity Consumption Analyzer
Implements multiple ML models for electricity consumption prediction.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import pickle
import os
from datetime import datetime

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PolynomialFeatures
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    TimeSeriesSplit,
    GridSearchCV
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)
from sklearn.pipeline import Pipeline


@dataclass
class ModelMetrics:
    """Container for model evaluation metrics."""
    mae: float  # Mean Absolute Error
    rmse: float  # Root Mean Square Error
    mse: float  # Mean Square Error
    r2: float  # R-squared
    mape: float  # Mean Absolute Percentage Error
    cv_scores: Optional[List[float]] = None
    
    def to_dict(self) -> Dict:
        """Convert metrics to dictionary."""
        return {
            "MAE": round(self.mae, 4),
            "RMSE": round(self.rmse, 4),
            "MSE": round(self.mse, 4),
            "R²": round(self.r2, 4),
            "MAPE (%)": round(self.mape * 100, 2),
            "CV Mean": round(np.mean(self.cv_scores), 4) if self.cv_scores else None,
            "CV Std": round(np.std(self.cv_scores), 4) if self.cv_scores else None,
        }


class ElectricityPredictor:
    """
    Machine Learning predictor for electricity consumption.
    Supports multiple models with automatic selection based on performance.
    """
    
    def __init__(self, random_state: int = 42):
        """Initialize predictor with random state."""
        self.random_state = random_state
        self.models: Dict[str, Any] = {}
        self.trained_models: Dict[str, Any] = {}
        self.model_metrics: Dict[str, ModelMetrics] = {}
        self.best_model_name: Optional[str] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: List[str] = []
        self.is_trained: bool = False
        
        # Initialize available models
        self._initialize_models()
    
    def _initialize_models(self) -> None:
        """Initialize all available ML models with optimized hyperparameters."""
        self.models = {
            "Linear Regression": LinearRegression(),
            
            "Ridge Regression": Ridge(
                alpha=1.0,
                random_state=self.random_state
            ),
            
            "Lasso Regression": Lasso(
                alpha=0.1,
                random_state=self.random_state,
                max_iter=5000
            ),
            
            "ElasticNet": ElasticNet(
                alpha=0.1,
                l1_ratio=0.5,
                random_state=self.random_state,
                max_iter=5000
            ),
            
            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=-1
            ),
            
            "Gradient Boosting": GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state
            ),
            
            "Decision Tree": DecisionTreeRegressor(
                max_depth=8,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state
            ),
            
            "K-Nearest Neighbors": KNeighborsRegressor(
                n_neighbors=5,
                weights='distance',
                algorithm='auto'
            ),
            
            "AdaBoost": AdaBoostRegressor(
                n_estimators=50,
                learning_rate=0.1,
                random_state=self.random_state
            ),
        }
    
    def prepare_features(
        self,
        df: pd.DataFrame,
        target_col: str = "monthly_consumption_kwh",
        feature_cols: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare features and target for model training.
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            feature_cols: List of feature column names (optional)
            
        Returns:
            Tuple of (features, target, feature_names)
        """
        if feature_cols is None:
            # Default feature columns for electricity prediction
            feature_cols = [
                "month", "season_encoded", "month_sin", "month_cos",
                "consumption_lag_1", "consumption_lag_2", "consumption_lag_3",
                "consumption_rolling_mean_3", "consumption_rolling_std_3",
                "is_peak_season", "quarter", "days_in_month"
            ]
        
        # Filter to available columns
        available_features = [col for col in feature_cols if col in df.columns]
        
        if not available_features:
            raise ValueError("No valid feature columns found in DataFrame")
        
        X = df[available_features].values
        y = df[target_col].values
        
        self.feature_names = available_features
        
        return X, y, available_features
    
    def _evaluate_model(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        X_train: np.ndarray = None,
        y_train: np.ndarray = None,
        cv_folds: int = 5
    ) -> ModelMetrics:
        """
        Evaluate model performance with multiple metrics.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            X_train: Training features (for CV)
            y_train: Training target (for CV)
            cv_folds: Number of CV folds
            
        Returns:
            ModelMetrics object
        """
        y_pred = model.predict(X_test)
        
        # Ensure non-negative predictions for consumption
        y_pred = np.maximum(y_pred, 0)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        # Handle division by zero in MAPE
        with np.errstate(divide='ignore', invalid='ignore'):
            mape = mean_absolute_percentage_error(y_test, y_pred)
            if not np.isfinite(mape):
                mape = 0.0
        
        # Cross-validation scores if training data provided
        cv_scores = None
        if X_train is not None and y_train is not None:
            try:
                tscv = TimeSeriesSplit(n_splits=min(cv_folds, len(y_train) // 3))
                cv_scores = cross_val_score(
                    model, X_train, y_train,
                    cv=tscv, scoring='neg_mean_absolute_error'
                )
                cv_scores = -cv_scores  # Convert to positive MAE
            except Exception:
                cv_scores = None
        
        return ModelMetrics(
            mae=mae,
            rmse=rmse,
            mse=mse,
            r2=r2,
            mape=mape,
            cv_scores=list(cv_scores) if cv_scores is not None else None
        )
    
    def train(
        self,
        df: pd.DataFrame,
        target_col: str = "monthly_consumption_kwh",
        feature_cols: Optional[List[str]] = None,
        test_size: float = 0.2,
        scale_features: bool = True,
        models_to_train: Optional[List[str]] = None
    ) -> Dict[str, ModelMetrics]:
        """
        Train multiple models and evaluate performance.
        
        Args:
            df: Training DataFrame
            target_col: Target column name
            feature_cols: Feature column names
            test_size: Proportion for test set
            scale_features: Whether to scale features
            models_to_train: Specific models to train (None for all)
            
        Returns:
            Dictionary of model names to their metrics
        """
        # Prepare data
        X, y, features = self.prepare_features(df, target_col, feature_cols)
        
        # Split data (maintaining time order for time series)
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Scale features if requested
        if scale_features:
            self.scaler = StandardScaler()
            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)
        
        # Select models to train
        if models_to_train is None:
            models_to_train = list(self.models.keys())
        
        # Train and evaluate each model
        for name in models_to_train:
            if name not in self.models:
                continue
                
            model = self.models[name]
            
            try:
                # Clone model for fresh training
                from sklearn.base import clone
                model = clone(model)
                
                # Train model
                model.fit(X_train, y_train)
                
                # Evaluate
                metrics = self._evaluate_model(
                    model, X_test, y_test,
                    X_train, y_train
                )
                
                # Store trained model and metrics
                self.trained_models[name] = model
                self.model_metrics[name] = metrics
                
            except Exception as e:
                print(f"Error training {name}: {str(e)}")
                continue
        
        # Select best model based on RMSE
        if self.model_metrics:
            self.best_model_name = min(
                self.model_metrics.keys(),
                key=lambda x: self.model_metrics[x].rmse
            )
            self.is_trained = True
        
        return self.model_metrics
    
    def train_with_hyperparameter_tuning(
        self,
        df: pd.DataFrame,
        target_col: str = "monthly_consumption_kwh",
        feature_cols: Optional[List[str]] = None,
        test_size: float = 0.2
    ) -> Dict[str, ModelMetrics]:
        """
        Train models with hyperparameter tuning using GridSearchCV.
        
        Args:
            df: Training DataFrame
            target_col: Target column name
            feature_cols: Feature column names
            test_size: Proportion for test set
            
        Returns:
            Dictionary of model names to their metrics
        """
        # Prepare data
        X, y, features = self.prepare_features(df, target_col, feature_cols)
        
        # Split data
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Scale features
        self.scaler = StandardScaler()
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        
        # Define parameter grids for tuning
        param_grids = {
            "Random Forest": {
                "n_estimators": [50, 100, 150],
                "max_depth": [5, 10, 15],
                "min_samples_split": [2, 5, 10],
            },
            "Gradient Boosting": {
                "n_estimators": [50, 100],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.05, 0.1, 0.2],
            },
            "Ridge Regression": {
                "alpha": [0.1, 1.0, 10.0, 100.0],
            },
        }
        
        # Train with tuning
        for name, param_grid in param_grids.items():
            if name not in self.models:
                continue
            
            try:
                tscv = TimeSeriesSplit(n_splits=3)
                grid_search = GridSearchCV(
                    self.models[name],
                    param_grid,
                    cv=tscv,
                    scoring='neg_mean_squared_error',
                    n_jobs=-1
                )
                grid_search.fit(X_train, y_train)
                
                # Store best model
                best_model = grid_search.best_estimator_
                metrics = self._evaluate_model(
                    best_model, X_test, y_test,
                    X_train, y_train
                )
                
                self.trained_models[name] = best_model
                self.model_metrics[name] = metrics
                
            except Exception as e:
                print(f"Error tuning {name}: {str(e)}")
                continue
        
        # Train remaining models without tuning
        for name in self.models:
            if name not in self.trained_models:
                try:
                    from sklearn.base import clone
                    model = clone(self.models[name])
                    model.fit(X_train, y_train)
                    
                    metrics = self._evaluate_model(
                        model, X_test, y_test,
                        X_train, y_train
                    )
                    
                    self.trained_models[name] = model
                    self.model_metrics[name] = metrics
                except Exception:
                    continue
        
        # Select best model
        if self.model_metrics:
            self.best_model_name = min(
                self.model_metrics.keys(),
                key=lambda x: self.model_metrics[x].rmse
            )
            self.is_trained = True
        
        return self.model_metrics
    
    def predict(
        self,
        features: np.ndarray,
        model_name: Optional[str] = None
    ) -> np.ndarray:
        """
        Make predictions using trained model.
        
        Args:
            features: Input features
            model_name: Specific model to use (None for best)
            
        Returns:
            Predicted values
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        model_name = model_name or self.best_model_name
        
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not found")
        
        # Scale features if scaler exists
        if self.scaler is not None:
            features = self.scaler.transform(features)
        
        predictions = self.trained_models[model_name].predict(features)
        
        # Ensure non-negative predictions
        return np.maximum(predictions, 0)
    
    def predict_next_month(
        self,
        historical_data: pd.DataFrame,
        model_name: Optional[str] = None
    ) -> Dict:
        """
        Predict next month's consumption based on historical data.
        
        Args:
            historical_data: DataFrame with historical consumption
            model_name: Specific model to use
            
        Returns:
            Dictionary with prediction details
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Get the last row as template for next month features
        last_row = historical_data.iloc[-1].copy()
        
        # Prepare next month features
        next_month = (last_row.get("month", 1) % 12) + 1
        next_year = last_row.get("year", 2024)
        if next_month == 1:
            next_year += 1
        
        # Create feature dictionary
        feature_dict = {
            "month": next_month,
            "season_encoded": {"winter": 0, "summer": 1, "monsoon": 2, "autumn": 3}.get(
                self._get_season(next_month), 1
            ),
            "month_sin": np.sin(2 * np.pi * next_month / 12),
            "month_cos": np.cos(2 * np.pi * next_month / 12),
            "consumption_lag_1": historical_data["monthly_consumption_kwh"].iloc[-1],
            "consumption_lag_2": historical_data["monthly_consumption_kwh"].iloc[-2] if len(historical_data) > 1 else 0,
            "consumption_lag_3": historical_data["monthly_consumption_kwh"].iloc[-3] if len(historical_data) > 2 else 0,
            "consumption_rolling_mean_3": historical_data["monthly_consumption_kwh"].tail(3).mean(),
            "consumption_rolling_std_3": historical_data["monthly_consumption_kwh"].tail(3).std(),
            "is_peak_season": 1 if next_month in [4, 5, 6] else 0,
            "quarter": (next_month - 1) // 3 + 1,
            "days_in_month": 30,  # Approximate
        }
        
        # Build feature array in correct order
        features = []
        for col in self.feature_names:
            if col in feature_dict:
                features.append(feature_dict[col])
            else:
                features.append(0)
        
        features = np.array(features).reshape(1, -1)
        
        # Make prediction
        prediction = self.predict(features, model_name)[0]
        
        # Get prediction from all models for comparison
        all_predictions = {}
        for name in self.trained_models:
            try:
                pred = self.predict(features, name)[0]
                all_predictions[name] = round(pred, 2)
            except Exception:
                continue
        
        return {
            "predicted_month": next_month,
            "predicted_year": next_year,
            "predicted_consumption_kwh": round(prediction, 2),
            "model_used": model_name or self.best_model_name,
            "all_model_predictions": all_predictions,
            "confidence_interval": {
                "lower": round(prediction * 0.9, 2),
                "upper": round(prediction * 1.1, 2)
            }
        }
    
    def _get_season(self, month: int) -> str:
        """Get season for a given month."""
        season_map = {
            1: "winter", 2: "winter", 3: "summer",
            4: "summer", 5: "summer", 6: "monsoon",
            7: "monsoon", 8: "monsoon", 9: "monsoon",
            10: "autumn", 11: "autumn", 12: "winter"
        }
        return season_map.get(month, "summer")
    
    def get_feature_importance(self, model_name: Optional[str] = None) -> pd.DataFrame:
        """
        Get feature importance for tree-based models.
        
        Args:
            model_name: Specific model name
            
        Returns:
            DataFrame with feature importance
        """
        model_name = model_name or self.best_model_name
        
        if model_name not in self.trained_models:
            return pd.DataFrame()
        
        model = self.trained_models[model_name]
        
        # Check if model has feature_importances_
        if not hasattr(model, 'feature_importances_'):
            # For linear models, use coefficients
            if hasattr(model, 'coef_'):
                importance = np.abs(model.coef_)
            else:
                return pd.DataFrame()
        else:
            importance = model.feature_importances_
        
        df = pd.DataFrame({
            "Feature": self.feature_names,
            "Importance": importance
        })
        
        return df.sort_values("Importance", ascending=False).reset_index(drop=True)
    
    def get_model_comparison(self) -> pd.DataFrame:
        """
        Get comparison of all trained models.
        
        Returns:
            DataFrame with model comparison
        """
        if not self.model_metrics:
            return pd.DataFrame()
        
        data = []
        for name, metrics in self.model_metrics.items():
            metrics_dict = metrics.to_dict()
            metrics_dict["Model"] = name
            metrics_dict["Best"] = "✓" if name == self.best_model_name else ""
            data.append(metrics_dict)
        
        df = pd.DataFrame(data)
        
        # Reorder columns
        cols = ["Model", "MAE", "RMSE", "R²", "MAPE (%)", "CV Mean", "Best"]
        available_cols = [c for c in cols if c in df.columns]
        
        return df[available_cols].sort_values("RMSE").reset_index(drop=True)
    
    def save_model(
        self,
        filepath: str,
        model_name: Optional[str] = None
    ) -> str:
        """
        Save trained model to file.
        
        Args:
            filepath: Path to save model
            model_name: Specific model to save
            
        Returns:
            Path to saved model
        """
        model_name = model_name or self.best_model_name
        
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not found")
        
        # Create directory if needed
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model, scaler, and metadata
        model_data = {
            "model": self.trained_models[model_name],
            "scaler": self.scaler,
            "feature_names": self.feature_names,
            "model_name": model_name,
            "metrics": self.model_metrics.get(model_name),
            "saved_at": datetime.now().isoformat(),
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        return filepath
    
    def load_model(self, filepath: str) -> str:
        """
        Load trained model from file.
        
        Args:
            filepath: Path to model file
            
        Returns:
            Name of loaded model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        model_name = model_data["model_name"]
        self.trained_models[model_name] = model_data["model"]
        self.scaler = model_data["scaler"]
        self.feature_names = model_data["feature_names"]
        self.model_metrics[model_name] = model_data["metrics"]
        self.best_model_name = model_name
        self.is_trained = True
        
        return model_name


def create_simple_predictor(
    consumption_history: List[float],
    months: int = 3
) -> Dict:
    """
    Simple predictor using moving average for quick predictions.
    
    Args:
        consumption_history: List of historical consumption values
        months: Number of months for moving average
        
    Returns:
        Prediction details
    """
    if len(consumption_history) < months:
        months = len(consumption_history)
    
    recent = consumption_history[-months:]
    prediction = np.mean(recent)
    std = np.std(recent) if len(recent) > 1 else 0
    
    return {
        "prediction": round(prediction, 2),
        "method": f"{months}-month moving average",
        "confidence_interval": {
            "lower": round(prediction - std, 2),
            "upper": round(prediction + std, 2)
        }
    }
