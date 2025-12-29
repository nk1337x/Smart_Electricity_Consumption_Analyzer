"""
Smart Insights Engine for Smart Electricity Consumption Analyzer
Generates intelligent, actionable insights from consumption data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

from .config import (
    DEFAULT_APPLIANCES,
    ENERGY_SAVING_TIPS,
    get_season,
    APP_CONFIG,
    IndianTariffStructure
)


class InsightPriority(Enum):
    """Priority levels for insights."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class InsightCategory(Enum):
    """Categories of insights."""
    CONSUMPTION = "consumption"
    COST = "cost"
    EFFICIENCY = "efficiency"
    TREND = "trend"
    PREDICTION = "prediction"
    RECOMMENDATION = "recommendation"


@dataclass
class Insight:
    """Represents a single insight with metadata."""
    message: str
    category: InsightCategory
    priority: InsightPriority
    icon: str = "💡"
    details: Optional[str] = None
    action: Optional[str] = None
    savings_potential: Optional[float] = None
    
    def to_dict(self) -> Dict:
        """Convert insight to dictionary."""
        return {
            "message": self.message,
            "category": self.category.value,
            "priority": self.priority.value,
            "icon": self.icon,
            "details": self.details,
            "action": self.action,
            "savings_potential": self.savings_potential
        }


class SmartInsightsEngine:
    """
    Generates intelligent insights from electricity consumption data.
    Provides actionable recommendations for energy savings.
    """
    
    def __init__(self, currency_symbol: str = "₹"):
        """Initialize the insights engine."""
        self.currency = currency_symbol
        self.insights: List[Insight] = []
        
    def clear_insights(self) -> None:
        """Clear all generated insights."""
        self.insights.clear()
        
    def _add_insight(self, insight: Insight) -> None:
        """Add an insight to the list."""
        self.insights.append(insight)
        
    def analyze_consumption_patterns(
        self,
        appliance_df: pd.DataFrame,
        total_monthly_kwh: float
    ) -> List[Insight]:
        """
        Analyze consumption patterns and generate insights.
        
        Args:
            appliance_df: DataFrame with appliance consumption data
            total_monthly_kwh: Total monthly consumption in kWh
            
        Returns:
            List of insights
        """
        insights = []
        
        if appliance_df.empty:
            return insights
        
        # Find highest consuming appliance
        if "Monthly (kWh)" in appliance_df.columns:
            top_appliance = appliance_df.nlargest(1, "Monthly (kWh)").iloc[0]
            top_name = top_appliance.get("Appliance", "Unknown")
            top_consumption = top_appliance.get("Monthly (kWh)", 0)
            top_percentage = top_appliance.get("Contribution (%)", 0)
            
            if top_percentage > 30:
                insights.append(Insight(
                    message=f"🔴 {top_name} is consuming {top_percentage:.1f}% of your total electricity!",
                    category=InsightCategory.CONSUMPTION,
                    priority=InsightPriority.HIGH,
                    icon="⚠️",
                    details=f"Monthly consumption: {top_consumption:.2f} kWh",
                    action=f"Consider optimizing {top_name} usage to reduce electricity bills."
                ))
            elif top_percentage > 20:
                insights.append(Insight(
                    message=f"📊 {top_name} is your highest electricity consumer at {top_percentage:.1f}%",
                    category=InsightCategory.CONSUMPTION,
                    priority=InsightPriority.MEDIUM,
                    icon="📊",
                    details=f"Monthly consumption: {top_consumption:.2f} kWh"
                ))
        
        # Check for high-power appliances with long usage
        if "Power (W)" in appliance_df.columns and "Hours/Day" in appliance_df.columns:
            high_usage = appliance_df[
                (appliance_df["Power (W)"] > 1000) & (appliance_df["Hours/Day"] > 4)
            ]
            
            for _, row in high_usage.iterrows():
                name = row.get("Appliance", "Unknown")
                power = row.get("Power (W)", 0)
                hours = row.get("Hours/Day", 0)
                
                insights.append(Insight(
                    message=f"⏰ {name} ({power}W) runs for {hours} hours daily",
                    category=InsightCategory.EFFICIENCY,
                    priority=InsightPriority.MEDIUM,
                    icon="⏰",
                    details="High-power appliances with extended usage significantly impact bills.",
                    action=f"Try reducing {name} usage by 1-2 hours daily for savings."
                ))
        
        # Total consumption assessment
        if total_monthly_kwh > 500:
            insights.append(Insight(
                message=f"📈 High monthly consumption: {total_monthly_kwh:.0f} kWh",
                category=InsightCategory.CONSUMPTION,
                priority=InsightPriority.HIGH,
                icon="📈",
                details="Your consumption is in the higher tariff slabs.",
                action="Focus on reducing usage of major appliances to lower your bill."
            ))
        elif total_monthly_kwh > 300:
            insights.append(Insight(
                message=f"📊 Moderate consumption: {total_monthly_kwh:.0f} kWh",
                category=InsightCategory.CONSUMPTION,
                priority=InsightPriority.MEDIUM,
                icon="📊",
                details="Your consumption is in the mid-range tariff slabs."
            ))
        elif total_monthly_kwh < 100:
            insights.append(Insight(
                message=f"✅ Low consumption: {total_monthly_kwh:.0f} kWh - Great job!",
                category=InsightCategory.CONSUMPTION,
                priority=InsightPriority.LOW,
                icon="✅",
                details="You're consuming electricity efficiently!"
            ))
        
        return insights
    
    def analyze_category_consumption(
        self,
        category_df: pd.DataFrame
    ) -> List[Insight]:
        """
        Analyze consumption by category and generate insights.
        
        Args:
            category_df: DataFrame with category-wise consumption
            
        Returns:
            List of insights
        """
        insights = []
        
        if category_df.empty:
            return insights
        
        # Find dominant category
        if "Monthly (kWh)" in category_df.columns:
            top_category = category_df.nlargest(1, "Monthly (kWh)").iloc[0]
            cat_name = top_category.get("Category", "Unknown")
            cat_consumption = top_category.get("Monthly (kWh)", 0)
            cat_percentage = top_category.get("Contribution (%)", 0)
            
            if cat_percentage > 40:
                tips = ENERGY_SAVING_TIPS.get(cat_name.lower().replace(" ", "_"), [])
                tip = tips[0] if tips else "Consider optimizing usage."
                
                insights.append(Insight(
                    message=f"🏠 {cat_name} appliances consume {cat_percentage:.1f}% of total electricity",
                    category=InsightCategory.CONSUMPTION,
                    priority=InsightPriority.HIGH,
                    icon="🏠",
                    details=f"Monthly: {cat_consumption:.2f} kWh",
                    action=tip
                ))
        
        # Check for cooling dominance (common in Indian households)
        cooling_row = category_df[category_df["Category"].str.lower() == "cooling"]
        if not cooling_row.empty:
            cooling_pct = cooling_row.iloc[0].get("Contribution (%)", 0)
            if cooling_pct > 35:
                insights.append(Insight(
                    message=f"❄️ Cooling appliances account for {cooling_pct:.1f}% of consumption",
                    category=InsightCategory.EFFICIENCY,
                    priority=InsightPriority.HIGH,
                    icon="❄️",
                    details="AC and coolers are major electricity consumers.",
                    action="Set AC to 24-26°C and use fans to circulate cool air."
                ))
        
        return insights
    
    def generate_savings_recommendations(
        self,
        appliance_df: pd.DataFrame,
        avg_rate: float
    ) -> List[Insight]:
        """
        Generate specific savings recommendations with monetary values.
        
        Args:
            appliance_df: DataFrame with appliance data
            avg_rate: Average electricity rate per unit
            
        Returns:
            List of recommendation insights
        """
        insights = []
        
        if appliance_df.empty:
            return insights
        
        # Focus on top consumers
        top_consumers = appliance_df.nlargest(3, "Monthly (kWh)")
        
        for _, row in top_consumers.iterrows():
            name = row.get("Appliance", "Unknown")
            power = row.get("Power (W)", 0)
            hours = row.get("Hours/Day", 0)
            days = row.get("Days/Month", 30)
            
            # Calculate savings for 1 hour reduction
            if hours > 1:
                kwh_saved = (power * 1 * days) / 1000  # 1 hour reduction
                monthly_savings = kwh_saved * avg_rate
                yearly_savings = monthly_savings * 12
                
                if monthly_savings > 50:
                    insights.append(Insight(
                        message=f"💡 Reduce {name} by 1 hour/day → Save {self.currency}{monthly_savings:.0f}/month",
                        category=InsightCategory.RECOMMENDATION,
                        priority=InsightPriority.HIGH,
                        icon="💡",
                        details=f"Annual savings: {self.currency}{yearly_savings:.0f}",
                        action=f"Reducing usage from {hours}h to {hours-1}h daily",
                        savings_potential=yearly_savings
                    ))
                elif monthly_savings > 20:
                    insights.append(Insight(
                        message=f"💰 Small change, big impact: Reduce {name} usage by 1 hour",
                        category=InsightCategory.RECOMMENDATION,
                        priority=InsightPriority.MEDIUM,
                        icon="💰",
                        details=f"Potential savings: {self.currency}{monthly_savings:.0f}/month ({self.currency}{yearly_savings:.0f}/year)",
                        savings_potential=yearly_savings
                    ))
        
        # AC-specific recommendations
        ac_rows = appliance_df[appliance_df["Appliance"].str.contains("AC|Air Conditioner", case=False, na=False)]
        if not ac_rows.empty:
            ac_row = ac_rows.iloc[0]
            ac_hours = ac_row.get("Hours/Day", 0)
            
            if ac_hours > 6:
                # Calculate savings for temperature optimization
                ac_power = ac_row.get("Power (W)", 1500)
                # Raising temp by 1°C saves ~6% energy
                savings_pct = 0.06
                monthly_kwh = ac_row.get("Monthly (kWh)", 0)
                potential_savings = monthly_kwh * savings_pct * avg_rate
                
                insights.append(Insight(
                    message=f"🌡️ Set AC to 24°C instead of lower temperatures",
                    category=InsightCategory.RECOMMENDATION,
                    priority=InsightPriority.HIGH,
                    icon="🌡️",
                    details=f"Each 1°C increase saves ~6% energy ({self.currency}{potential_savings:.0f}/month)",
                    action="24-26°C is optimal for comfort and efficiency."
                ))
        
        return insights
    
    def analyze_trends(
        self,
        monthly_data: pd.DataFrame
    ) -> List[Insight]:
        """
        Analyze consumption trends over time.
        
        Args:
            monthly_data: DataFrame with monthly consumption history
            
        Returns:
            List of trend insights
        """
        insights = []
        
        if monthly_data.empty or len(monthly_data) < 3:
            return insights
        
        # Get consumption values
        if "monthly_consumption_kwh" in monthly_data.columns:
            consumption = monthly_data["monthly_consumption_kwh"].values
        else:
            return insights
        
        # Calculate trend
        if len(consumption) >= 3:
            recent_3 = consumption[-3:].mean()
            previous_3 = consumption[-6:-3].mean() if len(consumption) >= 6 else consumption[:-3].mean()
            
            if previous_3 > 0:
                change_pct = ((recent_3 - previous_3) / previous_3) * 100
                
                if change_pct > 15:
                    insights.append(Insight(
                        message=f"📈 Consumption increased by {change_pct:.1f}% in recent months",
                        category=InsightCategory.TREND,
                        priority=InsightPriority.HIGH,
                        icon="📈",
                        details="Your electricity usage is trending upward.",
                        action="Review recent changes in appliance usage patterns."
                    ))
                elif change_pct < -15:
                    insights.append(Insight(
                        message=f"📉 Great! Consumption decreased by {abs(change_pct):.1f}% recently",
                        category=InsightCategory.TREND,
                        priority=InsightPriority.LOW,
                        icon="📉",
                        details="Your energy-saving efforts are paying off!"
                    ))
        
        # Seasonal comparison
        if "season" in monthly_data.columns:
            seasonal_avg = monthly_data.groupby("season")["monthly_consumption_kwh"].mean()
            
            if "summer" in seasonal_avg.index and "winter" in seasonal_avg.index:
                summer_avg = seasonal_avg["summer"]
                winter_avg = seasonal_avg["winter"]
                
                if summer_avg > winter_avg * 1.5:
                    insights.append(Insight(
                        message=f"☀️ Summer consumption is {((summer_avg/winter_avg)-1)*100:.0f}% higher than winter",
                        category=InsightCategory.TREND,
                        priority=InsightPriority.MEDIUM,
                        icon="☀️",
                        details=f"Summer avg: {summer_avg:.0f} kWh, Winter avg: {winter_avg:.0f} kWh",
                        action="Focus on AC efficiency during summer months."
                    ))
        
        return insights
    
    def analyze_bill(
        self,
        bill_data: Dict
    ) -> List[Insight]:
        """
        Analyze electricity bill breakdown.
        
        Args:
            bill_data: Dictionary with bill details
            
        Returns:
            List of bill-related insights
        """
        insights = []
        
        if not bill_data:
            return insights
        
        total_bill = bill_data.get("total_bill", 0)
        energy_charges = bill_data.get("energy_charges", 0)
        fixed_charges = bill_data.get("fixed_charge", 0)
        avg_rate = bill_data.get("average_rate", 0)
        total_units = bill_data.get("total_units", 0)
        
        # Bill range assessment
        if total_bill > 5000:
            insights.append(Insight(
                message=f"💸 High monthly bill: {self.currency}{total_bill:.0f}",
                category=InsightCategory.COST,
                priority=InsightPriority.HIGH,
                icon="💸",
                details=f"Energy charges: {self.currency}{energy_charges:.0f} | Fixed charges: {self.currency}{fixed_charges:.0f}",
                action="Consider reducing high-consumption appliance usage."
            ))
        elif total_bill > 2000:
            insights.append(Insight(
                message=f"💰 Moderate bill: {self.currency}{total_bill:.0f}",
                category=InsightCategory.COST,
                priority=InsightPriority.MEDIUM,
                icon="💰",
                details=f"Average rate: {self.currency}{avg_rate:.2f}/unit"
            ))
        
        # Tariff slab insight
        slab_breakdown = bill_data.get("slab_breakdown", [])
        if slab_breakdown:
            highest_slab = max(slab_breakdown, key=lambda x: x.get("rate", 0))
            highest_rate = highest_slab.get("rate", 0)
            units_in_highest = highest_slab.get("units", 0)
            
            if units_in_highest > 50 and highest_rate > 7:
                insights.append(Insight(
                    message=f"📊 {units_in_highest:.0f} units are charged at {self.currency}{highest_rate}/unit (highest slab)",
                    category=InsightCategory.COST,
                    priority=InsightPriority.MEDIUM,
                    icon="📊",
                    details="Higher consumption means higher per-unit rates.",
                    action=f"Reducing consumption below {total_units - units_in_highest:.0f} units saves at the highest rate."
                ))
        
        return insights
    
    def get_energy_saving_tips(
        self,
        category: Optional[str] = None,
        num_tips: int = 3
    ) -> List[str]:
        """
        Get energy saving tips for a category or general tips.
        
        Args:
            category: Specific category for tips
            num_tips: Number of tips to return
            
        Returns:
            List of tip strings
        """
        if category:
            cat_key = category.lower().replace(" ", "_")
            tips = ENERGY_SAVING_TIPS.get(cat_key, ENERGY_SAVING_TIPS["general"])
        else:
            tips = ENERGY_SAVING_TIPS["general"]
        
        return tips[:num_tips]
    
    def generate_all_insights(
        self,
        appliance_df: pd.DataFrame,
        category_df: pd.DataFrame,
        bill_data: Dict,
        monthly_data: Optional[pd.DataFrame] = None,
        total_monthly_kwh: float = 0
    ) -> List[Insight]:
        """
        Generate comprehensive insights from all available data.
        
        Args:
            appliance_df: Appliance consumption DataFrame
            category_df: Category consumption DataFrame
            bill_data: Bill details dictionary
            monthly_data: Historical monthly data (optional)
            total_monthly_kwh: Total monthly consumption
            
        Returns:
            List of all insights, sorted by priority
        """
        self.clear_insights()
        all_insights = []
        
        # Consumption patterns
        all_insights.extend(
            self.analyze_consumption_patterns(appliance_df, total_monthly_kwh)
        )
        
        # Category analysis
        all_insights.extend(
            self.analyze_category_consumption(category_df)
        )
        
        # Bill analysis
        all_insights.extend(
            self.analyze_bill(bill_data)
        )
        
        # Savings recommendations
        avg_rate = bill_data.get("average_rate", 6.0)
        all_insights.extend(
            self.generate_savings_recommendations(appliance_df, avg_rate)
        )
        
        # Trend analysis
        if monthly_data is not None and not monthly_data.empty:
            all_insights.extend(
                self.analyze_trends(monthly_data)
            )
        
        # Sort by priority (HIGH first, then MEDIUM, then LOW)
        priority_order = {
            InsightPriority.HIGH: 0,
            InsightPriority.MEDIUM: 1,
            InsightPriority.LOW: 2
        }
        
        all_insights.sort(key=lambda x: priority_order.get(x.priority, 3))
        
        self.insights = all_insights
        return all_insights
    
    def get_insights_summary(self) -> Dict:
        """
        Get summary of generated insights.
        
        Returns:
            Dictionary with insight counts by priority and category
        """
        summary = {
            "total": len(self.insights),
            "by_priority": {},
            "by_category": {},
            "total_savings_potential": 0
        }
        
        for insight in self.insights:
            # Count by priority
            priority = insight.priority.value
            summary["by_priority"][priority] = summary["by_priority"].get(priority, 0) + 1
            
            # Count by category
            category = insight.category.value
            summary["by_category"][category] = summary["by_category"].get(category, 0) + 1
            
            # Sum savings potential
            if insight.savings_potential:
                summary["total_savings_potential"] += insight.savings_potential
        
        return summary
    
    def format_insights_for_display(
        self,
        insights: Optional[List[Insight]] = None,
        max_insights: int = 10
    ) -> List[Dict]:
        """
        Format insights for UI display.
        
        Args:
            insights: List of insights (uses stored if None)
            max_insights: Maximum number of insights to return
            
        Returns:
            List of formatted insight dictionaries
        """
        if insights is None:
            insights = self.insights
        
        formatted = []
        for insight in insights[:max_insights]:
            formatted.append({
                "icon": insight.icon,
                "message": insight.message,
                "details": insight.details,
                "action": insight.action,
                "priority": insight.priority.value,
                "category": insight.category.value,
                "savings": f"{self.currency}{insight.savings_potential:.0f}/year" if insight.savings_potential else None
            })
        
        return formatted


def get_quick_insight(
    appliance_name: str,
    power_watts: float,
    hours_per_day: float,
    rate_per_unit: float = 6.0
) -> str:
    """
    Generate a quick insight for a single appliance.
    
    Args:
        appliance_name: Name of the appliance
        power_watts: Power rating in watts
        hours_per_day: Daily usage hours
        rate_per_unit: Electricity rate per unit
        
    Returns:
        Insight string
    """
    daily_kwh = (power_watts * hours_per_day) / 1000
    monthly_kwh = daily_kwh * 30
    monthly_cost = monthly_kwh * rate_per_unit
    
    if monthly_cost > 500:
        return f"⚠️ {appliance_name} costs approximately ₹{monthly_cost:.0f}/month - a significant portion of your bill!"
    elif monthly_cost > 200:
        return f"💡 {appliance_name} consumes {monthly_kwh:.1f} kWh/month (₹{monthly_cost:.0f})"
    else:
        return f"✅ {appliance_name} has moderate consumption: {monthly_kwh:.1f} kWh/month"
