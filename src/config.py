"""
Configuration Module for Smart Electricity Consumption Analyzer
Contains all configuration settings, tariff slabs, and default appliance data.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class TariffSlab:
    """Represents an electricity tariff slab with consumption range and rate."""
    min_units: float
    max_units: float
    rate_per_unit: float
    fixed_charge: float = 0.0
    
    def applies_to(self, units: float) -> bool:
        """Check if this slab applies to given consumption."""
        return self.min_units <= units < self.max_units
    
    def calculate_cost(self, units_in_slab: float) -> float:
        """Calculate cost for units consumed in this slab."""
        return units_in_slab * self.rate_per_unit


class IndianTariffStructure:
    """
    Indian Electricity Tariff Structure (Domestic Category)
    Based on typical Indian state electricity board pricing.
    Implements progressive/telescopic tariff system.
    """
    
    def __init__(self, state: str = "default"):
        self.state = state
        self.slabs = self._get_tariff_slabs(state)
        self.fixed_charges = self._get_fixed_charges(state)
        self.fuel_adjustment_charge = 0.10  # ₹ per unit
        self.electricity_duty = 0.05  # 5% of total bill
        
    def _get_tariff_slabs(self, state: str) -> List[TariffSlab]:
        """
        Get tariff slabs based on state.
        Default uses average Indian domestic tariff structure.
        """
        tariff_structures = {
            "default": [
                TariffSlab(0, 50, 2.90, fixed_charge=25),
                TariffSlab(50, 100, 3.70, fixed_charge=35),
                TariffSlab(100, 200, 5.00, fixed_charge=50),
                TariffSlab(200, 300, 6.50, fixed_charge=70),
                TariffSlab(300, 400, 7.20, fixed_charge=90),
                TariffSlab(400, 500, 7.80, fixed_charge=110),
                TariffSlab(500, float('inf'), 8.50, fixed_charge=130),
            ],
            "maharashtra": [
                TariffSlab(0, 100, 3.24, fixed_charge=30),
                TariffSlab(100, 300, 5.84, fixed_charge=60),
                TariffSlab(300, 500, 8.63, fixed_charge=90),
                TariffSlab(500, float('inf'), 10.09, fixed_charge=120),
            ],
            "delhi": [
                TariffSlab(0, 200, 3.00, fixed_charge=20),
                TariffSlab(200, 400, 4.50, fixed_charge=40),
                TariffSlab(400, 800, 6.50, fixed_charge=70),
                TariffSlab(800, 1200, 7.50, fixed_charge=100),
                TariffSlab(1200, float('inf'), 8.00, fixed_charge=125),
            ],
            "karnataka": [
                TariffSlab(0, 50, 3.75, fixed_charge=25),
                TariffSlab(50, 100, 4.70, fixed_charge=35),
                TariffSlab(100, 200, 5.95, fixed_charge=55),
                TariffSlab(200, 500, 7.30, fixed_charge=80),
                TariffSlab(500, float('inf'), 8.20, fixed_charge=110),
            ],
            "tamil_nadu": [
                TariffSlab(0, 100, 0.00, fixed_charge=0),  # Free up to 100 units
                TariffSlab(100, 200, 2.50, fixed_charge=30),
                TariffSlab(200, 500, 4.60, fixed_charge=50),
                TariffSlab(500, float('inf'), 6.60, fixed_charge=80),
            ],
        }
        return tariff_structures.get(state.lower(), tariff_structures["default"])
    
    def _get_fixed_charges(self, state: str) -> Dict[str, float]:
        """Get fixed monthly charges based on connection type."""
        return {
            "single_phase": 35.0,
            "three_phase": 75.0,
            "meter_rent": 15.0,
        }
    
    def calculate_bill(self, total_units: float, connection_type: str = "single_phase") -> Dict:
        """
        Calculate detailed electricity bill using telescopic tariff system.
        
        Args:
            total_units: Total units (kWh) consumed
            connection_type: single_phase or three_phase
            
        Returns:
            Dictionary with detailed bill breakdown
        """
        energy_charges = 0.0
        fixed_charge = 0.0
        slab_breakdown = []
        remaining_units = total_units
        
        for slab in self.slabs:
            if remaining_units <= 0:
                break
                
            # Calculate units in current slab
            slab_range = slab.max_units - slab.min_units
            units_in_slab = min(remaining_units, slab_range)
            
            if units_in_slab > 0:
                slab_cost = slab.calculate_cost(units_in_slab)
                energy_charges += slab_cost
                fixed_charge = slab.fixed_charge  # Use highest applicable fixed charge
                
                slab_breakdown.append({
                    "slab": f"{slab.min_units}-{slab.max_units if slab.max_units != float('inf') else '∞'} units",
                    "units": round(units_in_slab, 2),
                    "rate": slab.rate_per_unit,
                    "cost": round(slab_cost, 2)
                })
                
            remaining_units -= units_in_slab
        
        # Additional charges
        fuel_adjustment = total_units * self.fuel_adjustment_charge
        meter_rent = self.fixed_charges["meter_rent"]
        connection_charge = self.fixed_charges[connection_type]
        
        subtotal = energy_charges + fixed_charge + fuel_adjustment + meter_rent + connection_charge
        electricity_duty = subtotal * self.electricity_duty
        
        total_bill = subtotal + electricity_duty
        
        return {
            "total_units": round(total_units, 2),
            "energy_charges": round(energy_charges, 2),
            "fixed_charge": round(fixed_charge, 2),
            "fuel_adjustment": round(fuel_adjustment, 2),
            "meter_rent": round(meter_rent, 2),
            "connection_charge": round(connection_charge, 2),
            "subtotal": round(subtotal, 2),
            "electricity_duty": round(electricity_duty, 2),
            "total_bill": round(total_bill, 2),
            "average_rate": round(total_bill / total_units, 2) if total_units > 0 else 0,
            "slab_breakdown": slab_breakdown
        }


# Default Appliance Database with typical specifications
DEFAULT_APPLIANCES = {
    "Ceiling Fan": {
        "power_rating": 75,
        "typical_usage_hours": 10,
        "category": "cooling",
        "star_rating": 3,
        "description": "Standard ceiling fan"
    },
    "Air Conditioner (1.5 Ton)": {
        "power_rating": 1500,
        "typical_usage_hours": 8,
        "category": "cooling",
        "star_rating": 3,
        "description": "1.5 Ton split AC"
    },
    "Air Conditioner (1 Ton)": {
        "power_rating": 1000,
        "typical_usage_hours": 8,
        "category": "cooling",
        "star_rating": 3,
        "description": "1 Ton split AC"
    },
    "Refrigerator (Single Door)": {
        "power_rating": 150,
        "typical_usage_hours": 24,
        "category": "kitchen",
        "star_rating": 3,
        "description": "190L single door refrigerator"
    },
    "Refrigerator (Double Door)": {
        "power_rating": 250,
        "typical_usage_hours": 24,
        "category": "kitchen",
        "star_rating": 3,
        "description": "350L double door refrigerator"
    },
    "LED TV (32 inch)": {
        "power_rating": 50,
        "typical_usage_hours": 5,
        "category": "entertainment",
        "star_rating": None,
        "description": "32 inch LED television"
    },
    "LED TV (43 inch)": {
        "power_rating": 80,
        "typical_usage_hours": 5,
        "category": "entertainment",
        "star_rating": None,
        "description": "43 inch LED television"
    },
    "LED Bulb (9W)": {
        "power_rating": 9,
        "typical_usage_hours": 6,
        "category": "lighting",
        "star_rating": None,
        "description": "9W LED bulb"
    },
    "Tubelight (LED 20W)": {
        "power_rating": 20,
        "typical_usage_hours": 6,
        "category": "lighting",
        "star_rating": None,
        "description": "20W LED tubelight"
    },
    "Washing Machine (Semi-Auto)": {
        "power_rating": 400,
        "typical_usage_hours": 1,
        "category": "laundry",
        "star_rating": None,
        "description": "7kg semi-automatic washing machine"
    },
    "Washing Machine (Fully-Auto)": {
        "power_rating": 500,
        "typical_usage_hours": 1,
        "category": "laundry",
        "star_rating": 3,
        "description": "7kg fully-automatic washing machine"
    },
    "Microwave Oven": {
        "power_rating": 1200,
        "typical_usage_hours": 0.5,
        "category": "kitchen",
        "star_rating": None,
        "description": "Standard microwave oven"
    },
    "Electric Geyser (15L)": {
        "power_rating": 2000,
        "typical_usage_hours": 0.5,
        "category": "water_heating",
        "star_rating": 3,
        "description": "15L storage water heater"
    },
    "Electric Geyser (25L)": {
        "power_rating": 2500,
        "typical_usage_hours": 0.5,
        "category": "water_heating",
        "star_rating": 3,
        "description": "25L storage water heater"
    },
    "Instant Water Heater": {
        "power_rating": 3000,
        "typical_usage_hours": 0.25,
        "category": "water_heating",
        "star_rating": None,
        "description": "Instant/tankless water heater"
    },
    "Electric Iron": {
        "power_rating": 1000,
        "typical_usage_hours": 0.5,
        "category": "laundry",
        "star_rating": None,
        "description": "Standard electric iron"
    },
    "Water Purifier (RO)": {
        "power_rating": 60,
        "typical_usage_hours": 4,
        "category": "kitchen",
        "star_rating": None,
        "description": "RO water purifier with UV"
    },
    "Mixer Grinder": {
        "power_rating": 750,
        "typical_usage_hours": 0.25,
        "category": "kitchen",
        "star_rating": None,
        "description": "750W mixer grinder"
    },
    "Room Heater": {
        "power_rating": 2000,
        "typical_usage_hours": 3,
        "category": "heating",
        "star_rating": None,
        "description": "Oil-filled room heater"
    },
    "Desktop Computer": {
        "power_rating": 200,
        "typical_usage_hours": 6,
        "category": "computing",
        "star_rating": None,
        "description": "Desktop PC with monitor"
    },
    "Laptop": {
        "power_rating": 65,
        "typical_usage_hours": 6,
        "category": "computing",
        "star_rating": None,
        "description": "Standard laptop charger"
    },
    "WiFi Router": {
        "power_rating": 12,
        "typical_usage_hours": 24,
        "category": "computing",
        "star_rating": None,
        "description": "Wireless router"
    },
    "Exhaust Fan": {
        "power_rating": 40,
        "typical_usage_hours": 2,
        "category": "ventilation",
        "star_rating": None,
        "description": "Kitchen/bathroom exhaust fan"
    },
    "Air Cooler": {
        "power_rating": 200,
        "typical_usage_hours": 8,
        "category": "cooling",
        "star_rating": None,
        "description": "Desert/room air cooler"
    },
    "Vacuum Cleaner": {
        "power_rating": 1400,
        "typical_usage_hours": 0.25,
        "category": "cleaning",
        "star_rating": None,
        "description": "Standard vacuum cleaner"
    },
    "Induction Cooktop": {
        "power_rating": 1800,
        "typical_usage_hours": 1,
        "category": "kitchen",
        "star_rating": None,
        "description": "Single burner induction"
    },
    "Electric Kettle": {
        "power_rating": 1500,
        "typical_usage_hours": 0.25,
        "category": "kitchen",
        "star_rating": None,
        "description": "1.5L electric kettle"
    },
    "Hair Dryer": {
        "power_rating": 1200,
        "typical_usage_hours": 0.15,
        "category": "personal",
        "star_rating": None,
        "description": "Standard hair dryer"
    },
    "Set Top Box": {
        "power_rating": 25,
        "typical_usage_hours": 8,
        "category": "entertainment",
        "star_rating": None,
        "description": "DTH/Cable set top box"
    },
    "Mobile Charger": {
        "power_rating": 20,
        "typical_usage_hours": 3,
        "category": "personal",
        "star_rating": None,
        "description": "Smartphone charger"
    },
}


# Energy Efficiency Tips Database
ENERGY_SAVING_TIPS = {
    "cooling": [
        "Set AC temperature to 24-26°C for optimal efficiency and comfort.",
        "Clean AC filters every 2-3 weeks to maintain efficiency.",
        "Use ceiling fans with AC to circulate cool air and raise thermostat setting.",
        "Keep doors and windows closed when AC is running.",
        "Consider upgrading to 5-star rated AC for 20-30% energy savings.",
        "Use timer function to turn off AC after room cools down.",
    ],
    "lighting": [
        "Replace incandescent bulbs with LED bulbs (saves up to 80% energy).",
        "Use natural daylight whenever possible.",
        "Install motion sensors in low-usage areas.",
        "Turn off lights when leaving a room.",
        "Use task lighting instead of overhead lights when possible.",
    ],
    "kitchen": [
        "Use pressure cooker to reduce cooking time by 70%.",
        "Match pot size to burner size for efficient heating.",
        "Keep refrigerator coils clean and ensure proper door seal.",
        "Set refrigerator temperature to 3-4°C and freezer to -18°C.",
        "Defrost food naturally instead of using microwave.",
        "Run dishwasher only with full loads.",
    ],
    "laundry": [
        "Wash clothes with cold water when possible.",
        "Run washing machine only with full loads.",
        "Clean dryer lint filter after each use.",
        "Air-dry clothes when weather permits.",
        "Use high-spin speed to reduce drying time.",
    ],
    "water_heating": [
        "Set geyser thermostat to 55-60°C.",
        "Use timer to heat water only when needed.",
        "Insulate hot water pipes to reduce heat loss.",
        "Consider solar water heater for long-term savings.",
        "Take shorter showers to reduce hot water usage.",
    ],
    "general": [
        "Unplug devices when not in use to avoid standby power consumption.",
        "Use power strips with switches for easy shut-off.",
        "Schedule high-power activities during off-peak hours.",
        "Invest in BEE 5-star rated appliances.",
        "Get regular energy audits for your home.",
        "Consider installing solar panels for long-term savings.",
    ],
}


# Seasonal adjustment factors for consumption patterns
SEASONAL_FACTORS = {
    "summer": {
        "cooling": 1.5,
        "heating": 0.1,
        "lighting": 0.9,
        "water_heating": 0.7,
        "default": 1.0
    },
    "monsoon": {
        "cooling": 1.1,
        "heating": 0.2,
        "lighting": 1.2,
        "water_heating": 0.8,
        "default": 1.0
    },
    "winter": {
        "cooling": 0.3,
        "heating": 1.5,
        "lighting": 1.1,
        "water_heating": 1.4,
        "default": 1.0
    },
    "autumn": {
        "cooling": 0.7,
        "heating": 0.5,
        "lighting": 1.0,
        "water_heating": 1.0,
        "default": 1.0
    },
}


# Month to season mapping for India
MONTH_SEASON_MAP = {
    1: "winter", 2: "winter", 3: "summer",
    4: "summer", 5: "summer", 6: "monsoon",
    7: "monsoon", 8: "monsoon", 9: "monsoon",
    10: "autumn", 11: "autumn", 12: "winter"
}


def get_season(month: int) -> str:
    """Get season name for a given month (1-12)."""
    return MONTH_SEASON_MAP.get(month, "summer")


def get_seasonal_factor(month: int, category: str) -> float:
    """Get seasonal adjustment factor for appliance category."""
    season = get_season(month)
    factors = SEASONAL_FACTORS.get(season, SEASONAL_FACTORS["summer"])
    return factors.get(category, factors.get("default", 1.0))


# Available Indian states for tariff selection
AVAILABLE_STATES = ["default", "maharashtra", "delhi", "karnataka", "tamil_nadu"]

# App configuration
APP_CONFIG = {
    "title": "⚡ Smart Electricity Consumption Analyzer",
    "icon": "⚡",
    "layout": "wide",
    "theme": {
        "primary_color": "#1E88E5",
        "secondary_color": "#43A047",
        "warning_color": "#FFA726",
        "danger_color": "#EF5350",
        "background_color": "#FAFAFA",
    },
    "default_days_per_month": 30,
    "currency_symbol": "₹",
}
