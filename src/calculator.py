"""
Consumption Calculator Module for Smart Electricity Consumption Analyzer
Handles all electricity consumption and cost calculations.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

from .config import IndianTariffStructure, DEFAULT_APPLIANCES, APP_CONFIG


@dataclass
class Appliance:
    """Represents a household electrical appliance."""
    name: str
    power_rating: float  # in Watts
    usage_hours: float  # hours per day
    quantity: int = 1
    days_per_month: int = 30
    category: str = "general"
    
    def __post_init__(self):
        """Validate appliance parameters."""
        if self.power_rating < 0:
            raise ValueError("Power rating cannot be negative")
        if self.usage_hours < 0 or self.usage_hours > 24:
            raise ValueError("Usage hours must be between 0 and 24")
        if self.quantity < 1:
            raise ValueError("Quantity must be at least 1")
        if self.days_per_month < 1 or self.days_per_month > 31:
            raise ValueError("Days per month must be between 1 and 31")
    
    @property
    def daily_consumption_kwh(self) -> float:
        """Calculate daily electricity consumption in kWh."""
        # kWh = (Watts × Hours) / 1000
        return (self.power_rating * self.usage_hours * self.quantity) / 1000
    
    @property
    def monthly_consumption_kwh(self) -> float:
        """Calculate monthly electricity consumption in kWh."""
        return self.daily_consumption_kwh * self.days_per_month
    
    @property
    def yearly_consumption_kwh(self) -> float:
        """Calculate estimated yearly electricity consumption in kWh."""
        return self.daily_consumption_kwh * 365
    
    def to_dict(self) -> Dict:
        """Convert appliance to dictionary."""
        return {
            "name": self.name,
            "power_rating": self.power_rating,
            "usage_hours": self.usage_hours,
            "quantity": self.quantity,
            "days_per_month": self.days_per_month,
            "category": self.category,
            "daily_consumption_kwh": round(self.daily_consumption_kwh, 4),
            "monthly_consumption_kwh": round(self.monthly_consumption_kwh, 4),
        }


class ConsumptionCalculator:
    """
    Calculates electricity consumption and costs for household appliances.
    Supports Indian tariff slabs with detailed bill breakdown.
    """
    
    def __init__(self, state: str = "default"):
        """
        Initialize calculator with tariff structure.
        
        Args:
            state: Indian state for tariff calculation
        """
        self.tariff = IndianTariffStructure(state)
        self.appliances: List[Appliance] = []
        self.currency_symbol = APP_CONFIG["currency_symbol"]
        
    def add_appliance(self, appliance: Appliance) -> None:
        """Add an appliance to the calculation."""
        self.appliances.append(appliance)
        
    def remove_appliance(self, index: int) -> None:
        """Remove an appliance by index."""
        if 0 <= index < len(self.appliances):
            self.appliances.pop(index)
            
    def clear_appliances(self) -> None:
        """Remove all appliances."""
        self.appliances.clear()
        
    def set_appliances(self, appliances: List[Appliance]) -> None:
        """Set the list of appliances."""
        self.appliances = appliances.copy()
    
    @property
    def total_daily_consumption(self) -> float:
        """Calculate total daily consumption in kWh."""
        return sum(app.daily_consumption_kwh for app in self.appliances)
    
    @property
    def total_monthly_consumption(self) -> float:
        """Calculate total monthly consumption in kWh."""
        return sum(app.monthly_consumption_kwh for app in self.appliances)
    
    @property
    def total_yearly_consumption(self) -> float:
        """Calculate total yearly consumption in kWh."""
        return sum(app.yearly_consumption_kwh for app in self.appliances)
    
    def calculate_bill(self, connection_type: str = "single_phase") -> Dict:
        """
        Calculate detailed electricity bill.
        
        Args:
            connection_type: single_phase or three_phase
            
        Returns:
            Dictionary with detailed bill breakdown
        """
        return self.tariff.calculate_bill(
            self.total_monthly_consumption,
            connection_type
        )
    
    def get_consumption_summary(self) -> Dict:
        """Get comprehensive consumption summary."""
        bill = self.calculate_bill()
        
        return {
            "total_appliances": len(self.appliances),
            "total_power_rating": sum(
                app.power_rating * app.quantity for app in self.appliances
            ),
            "daily_consumption_kwh": round(self.total_daily_consumption, 2),
            "monthly_consumption_kwh": round(self.total_monthly_consumption, 2),
            "yearly_consumption_kwh": round(self.total_yearly_consumption, 2),
            "monthly_bill": bill,
            "yearly_bill_estimate": round(bill["total_bill"] * 12, 2),
            "average_cost_per_unit": bill["average_rate"],
            "currency": self.currency_symbol,
        }
    
    def get_appliance_breakdown(self) -> pd.DataFrame:
        """
        Get detailed breakdown of consumption by appliance.
        
        Returns:
            DataFrame with appliance-wise consumption details
        """
        if not self.appliances:
            return pd.DataFrame()
        
        data = []
        total_monthly = self.total_monthly_consumption
        
        for app in self.appliances:
            percentage = (app.monthly_consumption_kwh / total_monthly * 100) if total_monthly > 0 else 0
            
            # Calculate cost for this appliance based on proportion
            bill = self.calculate_bill()
            proportional_cost = (app.monthly_consumption_kwh / total_monthly * bill["total_bill"]) if total_monthly > 0 else 0
            
            data.append({
                "Appliance": app.name,
                "Quantity": app.quantity,
                "Power (W)": app.power_rating,
                "Hours/Day": app.usage_hours,
                "Days/Month": app.days_per_month,
                "Daily (kWh)": round(app.daily_consumption_kwh, 3),
                "Monthly (kWh)": round(app.monthly_consumption_kwh, 2),
                "Contribution (%)": round(percentage, 1),
                f"Est. Cost ({self.currency_symbol})": round(proportional_cost, 2),
                "Category": app.category,
            })
        
        df = pd.DataFrame(data)
        return df.sort_values("Monthly (kWh)", ascending=False).reset_index(drop=True)
    
    def get_category_breakdown(self) -> pd.DataFrame:
        """
        Get consumption breakdown by appliance category.
        
        Returns:
            DataFrame with category-wise consumption
        """
        if not self.appliances:
            return pd.DataFrame()
        
        category_data = {}
        for app in self.appliances:
            cat = app.category
            if cat not in category_data:
                category_data[cat] = {
                    "monthly_kwh": 0,
                    "count": 0,
                    "total_power": 0
                }
            category_data[cat]["monthly_kwh"] += app.monthly_consumption_kwh
            category_data[cat]["count"] += app.quantity
            category_data[cat]["total_power"] += app.power_rating * app.quantity
        
        total_monthly = self.total_monthly_consumption
        bill = self.calculate_bill()
        
        data = []
        for cat, stats in category_data.items():
            percentage = (stats["monthly_kwh"] / total_monthly * 100) if total_monthly > 0 else 0
            proportional_cost = (stats["monthly_kwh"] / total_monthly * bill["total_bill"]) if total_monthly > 0 else 0
            
            data.append({
                "Category": cat.replace("_", " ").title(),
                "Appliance Count": stats["count"],
                "Total Power (W)": stats["total_power"],
                "Monthly (kWh)": round(stats["monthly_kwh"], 2),
                "Contribution (%)": round(percentage, 1),
                f"Est. Cost ({self.currency_symbol})": round(proportional_cost, 2),
            })
        
        df = pd.DataFrame(data)
        return df.sort_values("Monthly (kWh)", ascending=False).reset_index(drop=True)
    
    def calculate_savings_potential(
        self,
        appliance_name: str,
        hours_reduction: float = 1.0
    ) -> Dict:
        """
        Calculate potential savings from reducing appliance usage.
        
        Args:
            appliance_name: Name of the appliance
            hours_reduction: Hours to reduce per day
            
        Returns:
            Dictionary with savings details
        """
        matching_appliances = [
            app for app in self.appliances
            if app.name.lower() == appliance_name.lower()
        ]
        
        if not matching_appliances:
            return {"error": f"Appliance '{appliance_name}' not found"}
        
        app = matching_appliances[0]
        
        # Calculate current consumption
        current_daily = app.daily_consumption_kwh
        current_monthly = app.monthly_consumption_kwh
        
        # Calculate reduced consumption
        new_hours = max(0, app.usage_hours - hours_reduction)
        reduced_daily = (app.power_rating * new_hours * app.quantity) / 1000
        reduced_monthly = reduced_daily * app.days_per_month
        
        # Calculate savings
        kwh_saved = current_monthly - reduced_monthly
        
        # Get cost savings (using average rate)
        bill = self.calculate_bill()
        avg_rate = bill["average_rate"]
        monthly_savings = kwh_saved * avg_rate
        yearly_savings = monthly_savings * 12
        
        return {
            "appliance": app.name,
            "current_hours": app.usage_hours,
            "reduced_hours": new_hours,
            "hours_reduction": hours_reduction,
            "current_monthly_kwh": round(current_monthly, 2),
            "reduced_monthly_kwh": round(reduced_monthly, 2),
            "kwh_saved_monthly": round(kwh_saved, 2),
            "kwh_saved_yearly": round(kwh_saved * 12, 2),
            "monthly_savings": round(monthly_savings, 2),
            "yearly_savings": round(yearly_savings, 2),
            "currency": self.currency_symbol,
        }
    
    def compare_tariff_states(self) -> pd.DataFrame:
        """
        Compare electricity costs across different Indian states.
        
        Returns:
            DataFrame with state-wise bill comparison
        """
        from .config import AVAILABLE_STATES
        
        total_units = self.total_monthly_consumption
        comparison_data = []
        
        for state in AVAILABLE_STATES:
            tariff = IndianTariffStructure(state)
            bill = tariff.calculate_bill(total_units)
            
            comparison_data.append({
                "State": state.replace("_", " ").title(),
                "Total Units": total_units,
                "Energy Charges": bill["energy_charges"],
                "Fixed Charges": bill["fixed_charge"],
                "Other Charges": bill["fuel_adjustment"] + bill["meter_rent"] + bill["connection_charge"],
                "Total Bill": bill["total_bill"],
                "Avg Rate/Unit": bill["average_rate"],
            })
        
        df = pd.DataFrame(comparison_data)
        return df.sort_values("Total Bill").reset_index(drop=True)


def create_appliance_from_dict(data: Dict) -> Appliance:
    """
    Create an Appliance object from a dictionary.
    
    Args:
        data: Dictionary with appliance details
        
    Returns:
        Appliance object
    """
    return Appliance(
        name=data.get("name", "Unknown"),
        power_rating=data.get("power_rating", 0),
        usage_hours=data.get("usage_hours", 0),
        quantity=data.get("quantity", 1),
        days_per_month=data.get("days_per_month", 30),
        category=data.get("category", "general"),
    )


def quick_calculate(
    power_watts: float,
    hours_per_day: float,
    days: int = 30,
    rate_per_unit: float = 6.0
) -> Dict:
    """
    Quick calculation for single appliance consumption.
    
    Args:
        power_watts: Power rating in watts
        hours_per_day: Daily usage hours
        days: Number of days
        rate_per_unit: Electricity rate per kWh
        
    Returns:
        Dictionary with consumption and cost details
    """
    daily_kwh = (power_watts * hours_per_day) / 1000
    total_kwh = daily_kwh * days
    total_cost = total_kwh * rate_per_unit
    
    return {
        "power_watts": power_watts,
        "hours_per_day": hours_per_day,
        "days": days,
        "daily_consumption_kwh": round(daily_kwh, 4),
        "total_consumption_kwh": round(total_kwh, 2),
        "rate_per_unit": rate_per_unit,
        "total_cost": round(total_cost, 2),
    }
