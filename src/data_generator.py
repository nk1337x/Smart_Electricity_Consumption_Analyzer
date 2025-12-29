"""
Data Generator Module for Smart Electricity Consumption Analyzer
Generates synthetic household electricity consumption datasets with realistic patterns.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import os

from .config import (
    DEFAULT_APPLIANCES,
    SEASONAL_FACTORS,
    MONTH_SEASON_MAP,
    get_season,
    get_seasonal_factor,
)


class SyntheticDataGenerator:
    """
    Generates realistic synthetic electricity consumption data for households.
    Incorporates seasonal variations, usage patterns, and appliance characteristics.
    """
    
    def __init__(self, seed: int = 42):
        """Initialize generator with random seed for reproducibility."""
        self.seed = seed
        np.random.seed(seed)
        self.appliances = DEFAULT_APPLIANCES.copy()
        
    def _add_noise(self, value: float, noise_level: float = 0.15) -> float:
        """Add realistic random noise to consumption values."""
        noise = np.random.normal(0, noise_level * value)
        return max(0, value + noise)
    
    def _get_usage_variation(self, hour: int, category: str) -> float:
        """
        Get hourly usage variation factor based on typical household patterns.
        Returns a multiplier for usage probability.
        """
        # Define hourly patterns for different appliance categories
        patterns = {
            "cooling": {
                # Higher during afternoon and evening
                range(0, 6): 0.7, range(6, 10): 0.9, range(10, 14): 1.2,
                range(14, 18): 1.4, range(18, 22): 1.3, range(22, 24): 0.9
            },
            "lighting": {
                # Higher during evening hours
                range(0, 6): 0.3, range(6, 8): 0.8, range(8, 17): 0.4,
                range(17, 22): 1.5, range(22, 24): 0.6
            },
            "kitchen": {
                # Peaks during meal times
                range(0, 6): 0.2, range(6, 9): 1.4, range(9, 12): 0.5,
                range(12, 14): 1.3, range(14, 18): 0.4, range(18, 21): 1.5, range(21, 24): 0.3
            },
            "entertainment": {
                # Higher during evening and weekends
                range(0, 6): 0.2, range(6, 9): 0.6, range(9, 17): 0.5,
                range(17, 22): 1.4, range(22, 24): 0.8
            },
            "water_heating": {
                # Morning and evening peaks
                range(0, 5): 0.1, range(5, 8): 1.5, range(8, 17): 0.3,
                range(17, 20): 1.3, range(20, 24): 0.4
            },
        }
        
        category_pattern = patterns.get(category, {})
        for hour_range, factor in category_pattern.items():
            if hour in hour_range:
                return factor
        return 1.0
    
    def _get_weekday_factor(self, is_weekend: bool, category: str) -> float:
        """Get usage factor based on weekday vs weekend."""
        weekend_factors = {
            "entertainment": 1.4,
            "cooling": 1.2,
            "kitchen": 1.2,
            "lighting": 1.1,
            "laundry": 1.5,
            "computing": 1.3,
        }
        
        if is_weekend:
            return weekend_factors.get(category, 1.1)
        return 1.0
    
    def generate_monthly_data(
        self,
        appliances: List[Dict],
        num_months: int = 12,
        start_year: int = 2024,
        start_month: int = 1
    ) -> pd.DataFrame:
        """
        Generate monthly consumption data for given appliances.
        
        Args:
            appliances: List of appliance dictionaries with name, power_rating, usage_hours, quantity
            num_months: Number of months to generate data for
            start_year: Starting year
            start_month: Starting month (1-12)
            
        Returns:
            DataFrame with monthly consumption data
        """
        data = []
        
        for month_offset in range(num_months):
            # Calculate actual month and year
            total_months = start_month - 1 + month_offset
            year = start_year + total_months // 12
            month = (total_months % 12) + 1
            
            # Get days in month
            if month in [1, 3, 5, 7, 8, 10, 12]:
                days_in_month = 31
            elif month in [4, 6, 9, 11]:
                days_in_month = 30
            else:
                days_in_month = 29 if year % 4 == 0 else 28
            
            season = get_season(month)
            
            for appliance in appliances:
                name = appliance.get("name", "Unknown")
                power_rating = appliance.get("power_rating", 0)
                usage_hours = appliance.get("usage_hours", 0)
                quantity = appliance.get("quantity", 1)
                category = appliance.get("category", "general")
                
                # Get seasonal factor
                seasonal_factor = get_seasonal_factor(month, category)
                
                # Add variation
                adjusted_hours = usage_hours * seasonal_factor
                adjusted_hours = self._add_noise(adjusted_hours, 0.1)
                adjusted_hours = max(0, min(24, adjusted_hours))  # Clamp to valid range
                
                # Calculate consumption
                # kWh = (Power in Watts × Hours × Days) / 1000
                daily_consumption = (power_rating * adjusted_hours * quantity) / 1000
                monthly_consumption = daily_consumption * days_in_month
                monthly_consumption = self._add_noise(monthly_consumption, 0.08)
                
                data.append({
                    "year": year,
                    "month": month,
                    "month_name": datetime(year, month, 1).strftime("%B"),
                    "season": season,
                    "appliance_name": name,
                    "appliance_category": category,
                    "power_rating_watts": power_rating,
                    "quantity": quantity,
                    "avg_daily_usage_hours": round(adjusted_hours, 2),
                    "days_in_month": days_in_month,
                    "daily_consumption_kwh": round(daily_consumption, 4),
                    "monthly_consumption_kwh": round(monthly_consumption, 4),
                })
        
        return pd.DataFrame(data)
    
    def generate_daily_data(
        self,
        appliances: List[Dict],
        num_days: int = 30,
        start_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Generate daily consumption data with hourly resolution.
        
        Args:
            appliances: List of appliance dictionaries
            num_days: Number of days to generate
            start_date: Starting date (defaults to today)
            
        Returns:
            DataFrame with daily consumption data
        """
        if start_date is None:
            start_date = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        
        data = []
        
        for day_offset in range(num_days):
            current_date = start_date + timedelta(days=day_offset)
            is_weekend = current_date.weekday() >= 5
            month = current_date.month
            season = get_season(month)
            
            for appliance in appliances:
                name = appliance.get("name", "Unknown")
                power_rating = appliance.get("power_rating", 0)
                usage_hours = appliance.get("usage_hours", 0)
                quantity = appliance.get("quantity", 1)
                category = appliance.get("category", "general")
                
                # Apply factors
                seasonal_factor = get_seasonal_factor(month, category)
                weekday_factor = self._get_weekday_factor(is_weekend, category)
                
                # Adjust usage
                adjusted_hours = usage_hours * seasonal_factor * weekday_factor
                adjusted_hours = self._add_noise(adjusted_hours, 0.15)
                adjusted_hours = max(0, min(24, adjusted_hours))
                
                # Calculate daily consumption
                daily_consumption = (power_rating * adjusted_hours * quantity) / 1000
                daily_consumption = self._add_noise(daily_consumption, 0.1)
                
                data.append({
                    "date": current_date.strftime("%Y-%m-%d"),
                    "day_of_week": current_date.strftime("%A"),
                    "is_weekend": is_weekend,
                    "month": month,
                    "season": season,
                    "appliance_name": name,
                    "appliance_category": category,
                    "power_rating_watts": power_rating,
                    "quantity": quantity,
                    "usage_hours": round(adjusted_hours, 2),
                    "consumption_kwh": round(daily_consumption, 4),
                })
        
        return pd.DataFrame(data)
    
    def generate_historical_dataset(
        self,
        household_size: str = "medium",
        num_months: int = 24
    ) -> pd.DataFrame:
        """
        Generate a complete historical dataset for a typical household.
        
        Args:
            household_size: small, medium, or large household
            num_months: Number of months of historical data
            
        Returns:
            DataFrame with historical consumption data
        """
        # Define household configurations
        household_configs = {
            "small": {
                "appliances": [
                    {"name": "Ceiling Fan", "quantity": 2},
                    {"name": "LED Bulb (9W)", "quantity": 5},
                    {"name": "LED TV (32 inch)", "quantity": 1},
                    {"name": "Refrigerator (Single Door)", "quantity": 1},
                    {"name": "Mobile Charger", "quantity": 2},
                    {"name": "WiFi Router", "quantity": 1},
                ]
            },
            "medium": {
                "appliances": [
                    {"name": "Ceiling Fan", "quantity": 3},
                    {"name": "Air Conditioner (1 Ton)", "quantity": 1},
                    {"name": "LED Bulb (9W)", "quantity": 8},
                    {"name": "Tubelight (LED 20W)", "quantity": 3},
                    {"name": "LED TV (43 inch)", "quantity": 1},
                    {"name": "Refrigerator (Double Door)", "quantity": 1},
                    {"name": "Washing Machine (Semi-Auto)", "quantity": 1},
                    {"name": "Electric Geyser (15L)", "quantity": 1},
                    {"name": "Microwave Oven", "quantity": 1},
                    {"name": "Mixer Grinder", "quantity": 1},
                    {"name": "Electric Iron", "quantity": 1},
                    {"name": "Water Purifier (RO)", "quantity": 1},
                    {"name": "Laptop", "quantity": 1},
                    {"name": "WiFi Router", "quantity": 1},
                    {"name": "Mobile Charger", "quantity": 3},
                    {"name": "Set Top Box", "quantity": 1},
                ]
            },
            "large": {
                "appliances": [
                    {"name": "Ceiling Fan", "quantity": 5},
                    {"name": "Air Conditioner (1.5 Ton)", "quantity": 2},
                    {"name": "Air Conditioner (1 Ton)", "quantity": 1},
                    {"name": "LED Bulb (9W)", "quantity": 15},
                    {"name": "Tubelight (LED 20W)", "quantity": 6},
                    {"name": "LED TV (43 inch)", "quantity": 2},
                    {"name": "Refrigerator (Double Door)", "quantity": 1},
                    {"name": "Washing Machine (Fully-Auto)", "quantity": 1},
                    {"name": "Electric Geyser (25L)", "quantity": 2},
                    {"name": "Microwave Oven", "quantity": 1},
                    {"name": "Induction Cooktop", "quantity": 1},
                    {"name": "Mixer Grinder", "quantity": 1},
                    {"name": "Electric Iron", "quantity": 1},
                    {"name": "Water Purifier (RO)", "quantity": 1},
                    {"name": "Desktop Computer", "quantity": 1},
                    {"name": "Laptop", "quantity": 2},
                    {"name": "WiFi Router", "quantity": 1},
                    {"name": "Exhaust Fan", "quantity": 2},
                    {"name": "Vacuum Cleaner", "quantity": 1},
                    {"name": "Electric Kettle", "quantity": 1},
                    {"name": "Hair Dryer", "quantity": 1},
                    {"name": "Mobile Charger", "quantity": 5},
                    {"name": "Set Top Box", "quantity": 2},
                ]
            }
        }
        
        config = household_configs.get(household_size, household_configs["medium"])
        
        # Build appliance list with full details
        appliances = []
        for item in config["appliances"]:
            name = item["name"]
            if name in DEFAULT_APPLIANCES:
                appliance_info = DEFAULT_APPLIANCES[name].copy()
                appliances.append({
                    "name": name,
                    "power_rating": appliance_info["power_rating"],
                    "usage_hours": appliance_info["typical_usage_hours"],
                    "quantity": item["quantity"],
                    "category": appliance_info["category"],
                })
        
        # Generate data
        start_year = datetime.now().year - (num_months // 12) - 1
        start_month = (datetime.now().month - num_months % 12) % 12 + 1
        
        return self.generate_monthly_data(
            appliances=appliances,
            num_months=num_months,
            start_year=start_year,
            start_month=start_month
        )
    
    def save_dataset(self, df: pd.DataFrame, filename: str, data_dir: str = "data") -> str:
        """
        Save dataset to CSV file.
        
        Args:
            df: DataFrame to save
            filename: Name of the file (without extension)
            data_dir: Directory to save the file
            
        Returns:
            Full path to saved file
        """
        # Create directory if it doesn't exist
        os.makedirs(data_dir, exist_ok=True)
        
        # Add timestamp to filename for uniqueness
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        full_filename = f"{filename}_{timestamp}.csv"
        filepath = os.path.join(data_dir, full_filename)
        
        # Save to CSV
        df.to_csv(filepath, index=False)
        
        return filepath


def create_ml_dataset(monthly_data: pd.DataFrame) -> pd.DataFrame:
    """
    Transform monthly consumption data into ML-ready features.
    
    Args:
        monthly_data: DataFrame with monthly consumption data
        
    Returns:
        DataFrame with engineered features for ML models
    """
    # Aggregate by month
    monthly_agg = monthly_data.groupby(["year", "month"]).agg({
        "monthly_consumption_kwh": "sum",
        "season": "first",
        "month_name": "first",
        "days_in_month": "first"
    }).reset_index()
    
    # Sort by date
    monthly_agg = monthly_agg.sort_values(["year", "month"]).reset_index(drop=True)
    
    # Feature engineering
    ml_data = monthly_agg.copy()
    
    # Encode season
    season_map = {"winter": 0, "summer": 1, "monsoon": 2, "autumn": 3}
    ml_data["season_encoded"] = ml_data["season"].map(season_map)
    
    # Cyclical encoding for month
    ml_data["month_sin"] = np.sin(2 * np.pi * ml_data["month"] / 12)
    ml_data["month_cos"] = np.cos(2 * np.pi * ml_data["month"] / 12)
    
    # Lag features (previous months consumption)
    for lag in [1, 2, 3]:
        ml_data[f"consumption_lag_{lag}"] = ml_data["monthly_consumption_kwh"].shift(lag)
    
    # Rolling statistics
    ml_data["consumption_rolling_mean_3"] = ml_data["monthly_consumption_kwh"].rolling(3).mean()
    ml_data["consumption_rolling_std_3"] = ml_data["monthly_consumption_kwh"].rolling(3).std()
    
    # Year-over-year comparison (if enough data)
    ml_data["consumption_yoy"] = ml_data["monthly_consumption_kwh"].shift(12)
    
    # Is peak season (summer months)
    ml_data["is_peak_season"] = ml_data["month"].isin([4, 5, 6]).astype(int)
    
    # Quarter of year
    ml_data["quarter"] = (ml_data["month"] - 1) // 3 + 1
    
    # Drop rows with NaN values (from lag features)
    ml_data = ml_data.dropna(subset=[f"consumption_lag_{i}" for i in [1, 2, 3]])
    
    return ml_data


def get_appliance_level_features(monthly_data: pd.DataFrame) -> pd.DataFrame:
    """
    Create appliance-level features for detailed analysis.
    
    Args:
        monthly_data: DataFrame with monthly consumption data
        
    Returns:
        DataFrame with appliance-level features
    """
    # Calculate appliance statistics
    appliance_stats = monthly_data.groupby("appliance_name").agg({
        "monthly_consumption_kwh": ["mean", "std", "sum"],
        "power_rating_watts": "first",
        "appliance_category": "first",
        "quantity": "first"
    }).reset_index()
    
    # Flatten column names
    appliance_stats.columns = [
        "appliance_name", "avg_monthly_consumption", "consumption_std",
        "total_consumption", "power_rating", "category", "quantity"
    ]
    
    # Calculate percentage of total
    total_consumption = appliance_stats["total_consumption"].sum()
    appliance_stats["consumption_percentage"] = (
        appliance_stats["total_consumption"] / total_consumption * 100
    ).round(2)
    
    # Efficiency score (inverse of consumption per watt)
    appliance_stats["efficiency_score"] = (
        1 / (appliance_stats["avg_monthly_consumption"] / 
             (appliance_stats["power_rating"] * appliance_stats["quantity"] + 1))
    ).round(4)
    
    return appliance_stats.sort_values("consumption_percentage", ascending=False)
