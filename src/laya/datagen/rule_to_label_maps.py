"""Mappings from alarm rules to ground-truth labels for synthetic data."""

from __future__ import annotations

ALARM_RULES: list[dict] = [
    # Existing rules from alarm_rules.json
    {"rule_id": "RULE_CH_FLOW_LOW", "equipment_class": "chiller", "description": "Condenser water flow below threshold", "sensor": "Condenser Water Flow", "threshold_direction": "below"},
    {"rule_id": "RULE_CH_EFF_DROP", "equipment_class": "chiller", "description": "Chiller efficiency degraded", "sensor": "Efficiency", "threshold_direction": "above"},
    {"rule_id": "RULE_CH_APPROACH_HIGH", "equipment_class": "chiller", "description": "Condenser approach temperature high", "sensor": "Condenser Water Temperature", "threshold_direction": "above"},
    {"rule_id": "RULE_CH_TEMP_HIGH", "equipment_class": "chiller", "description": "Supply temperature above setpoint", "sensor": "Supply Temperature", "threshold_direction": "above"},
    {"rule_id": "RULE_PUMP_VIB_HIGH", "equipment_class": "pump", "description": "Vibration exceeds threshold", "sensor": "Vibration", "threshold_direction": "above"},
    {"rule_id": "RULE_PUMP_PRESS_LOW", "equipment_class": "pump", "description": "Discharge pressure below minimum", "sensor": "Discharge Pressure", "threshold_direction": "below"},
    {"rule_id": "RULE_PUMP_FLOW_LOW", "equipment_class": "pump", "description": "Flow rate below threshold", "sensor": "Flow Rate", "threshold_direction": "below"},
    {"rule_id": "RULE_PUMP_CURR_HIGH", "equipment_class": "pump", "description": "Motor current exceeds rated value", "sensor": "Motor Current", "threshold_direction": "above"},
    # New rules for motors
    {"rule_id": "RULE_MTR_TEMP_HIGH", "equipment_class": "motor", "description": "Winding temperature exceeds limit", "sensor": "Winding Temperature", "threshold_direction": "above"},
    {"rule_id": "RULE_MTR_VIB_HIGH", "equipment_class": "motor", "description": "Motor vibration exceeds threshold", "sensor": "Vibration", "threshold_direction": "above"},
    {"rule_id": "RULE_MTR_CURR_IMBAL", "equipment_class": "motor", "description": "Phase current imbalance detected", "sensor": "Current", "threshold_direction": "above"},
    {"rule_id": "RULE_MTR_SPEED_LOW", "equipment_class": "motor", "description": "Speed below rated RPM", "sensor": "Speed", "threshold_direction": "below"},
    # Compressor rules
    {"rule_id": "RULE_CMP_PRESS_HIGH", "equipment_class": "compressor", "description": "Discharge pressure above limit", "sensor": "Discharge Pressure", "threshold_direction": "above"},
    {"rule_id": "RULE_CMP_OIL_LOW", "equipment_class": "compressor", "description": "Oil pressure below minimum", "sensor": "Oil Pressure", "threshold_direction": "below"},
    {"rule_id": "RULE_CMP_TEMP_HIGH", "equipment_class": "compressor", "description": "Discharge temperature high", "sensor": "Discharge Temperature", "threshold_direction": "above"},
    {"rule_id": "RULE_CMP_VIB_HIGH", "equipment_class": "compressor", "description": "Compressor vibration high", "sensor": "Vibration", "threshold_direction": "above"},
    # Hydraulic pump rules
    {"rule_id": "RULE_HYD_PRESS_LOW", "equipment_class": "hydraulic_pump", "description": "System pressure below minimum", "sensor": "System Pressure", "threshold_direction": "below"},
    {"rule_id": "RULE_HYD_FLOW_LOW", "equipment_class": "hydraulic_pump", "description": "Flow rate below threshold", "sensor": "Flow Rate", "threshold_direction": "below"},
    {"rule_id": "RULE_HYD_TEMP_HIGH", "equipment_class": "hydraulic_pump", "description": "Oil temperature exceeds limit", "sensor": "Oil Temperature", "threshold_direction": "above"},
    {"rule_id": "RULE_HYD_FILT_HIGH", "equipment_class": "hydraulic_pump", "description": "Filter pressure drop high", "sensor": "Filter Pressure Drop", "threshold_direction": "above"},
]

# rule_id → weighted failure modes (weights must sum to 1.0)
RULE_TO_FAILURE_MODES: dict[str, list[tuple[str, float]]] = {
    "RULE_CH_FLOW_LOW": [("condenser water-side fouling", 0.55), ("tube scaling", 0.25), ("low refrigerant charge", 0.20)],
    "RULE_CH_EFF_DROP": [("condenser water-side fouling", 0.40), ("low refrigerant charge", 0.30), ("oil contamination", 0.30)],
    "RULE_CH_APPROACH_HIGH": [("condenser water-side fouling", 0.50), ("tube scaling", 0.35), ("refrigerant leak", 0.15)],
    "RULE_CH_TEMP_HIGH": [("low refrigerant charge", 0.40), ("compressor motor failure", 0.35), ("refrigerant leak", 0.25)],
    "RULE_PUMP_VIB_HIGH": [("bearing failure", 0.40), ("impeller wear", 0.30), ("shaft misalignment", 0.30)],
    "RULE_PUMP_PRESS_LOW": [("impeller wear", 0.45), ("cavitation", 0.35), ("seal leakage", 0.20)],
    "RULE_PUMP_FLOW_LOW": [("impeller wear", 0.40), ("cavitation", 0.30), ("seal leakage", 0.30)],
    "RULE_PUMP_CURR_HIGH": [("bearing failure", 0.40), ("impeller wear", 0.35), ("shaft misalignment", 0.25)],
    "RULE_MTR_TEMP_HIGH": [("winding insulation breakdown", 0.50), ("overheating", 0.35), ("bearing wear", 0.15)],
    "RULE_MTR_VIB_HIGH": [("bearing wear", 0.45), ("rotor bar crack", 0.30), ("shaft misalignment", 0.25)],
    "RULE_MTR_CURR_IMBAL": [("winding insulation breakdown", 0.45), ("rotor bar crack", 0.40), ("bearing wear", 0.15)],
    "RULE_MTR_SPEED_LOW": [("bearing wear", 0.35), ("winding insulation breakdown", 0.35), ("overheating", 0.30)],
    "RULE_CMP_PRESS_HIGH": [("valve plate failure", 0.45), ("intercooler fouling", 0.35), ("piston ring wear", 0.20)],
    "RULE_CMP_OIL_LOW": [("oil separator failure", 0.50), ("bearing failure", 0.30), ("piston ring wear", 0.20)],
    "RULE_CMP_TEMP_HIGH": [("intercooler fouling", 0.40), ("valve plate failure", 0.35), ("piston ring wear", 0.25)],
    "RULE_CMP_VIB_HIGH": [("bearing failure", 0.45), ("piston ring wear", 0.30), ("valve plate failure", 0.25)],
    "RULE_HYD_PRESS_LOW": [("internal leakage", 0.45), ("seal degradation", 0.30), ("relief valve failure", 0.25)],
    "RULE_HYD_FLOW_LOW": [("internal leakage", 0.40), ("contamination", 0.35), ("cavitation", 0.25)],
    "RULE_HYD_TEMP_HIGH": [("contamination", 0.40), ("internal leakage", 0.30), ("relief valve failure", 0.30)],
    "RULE_HYD_FILT_HIGH": [("contamination", 0.60), ("seal degradation", 0.25), ("internal leakage", 0.15)],
}

# rule_id → weighted failure codes
RULE_TO_FAILURE_CODES: dict[str, list[tuple[str, float]]] = {
    "RULE_CH_FLOW_LOW": [("FC004", 0.50), ("FC003", 0.30), ("FC007", 0.20)],
    "RULE_CH_EFF_DROP": [("FC007", 0.40), ("FC003", 0.35), ("FC009", 0.25)],
    "RULE_CH_APPROACH_HIGH": [("FC006", 0.45), ("FC003", 0.35), ("FC007", 0.20)],
    "RULE_CH_TEMP_HIGH": [("FC006", 0.50), ("FC004", 0.30), ("FC003", 0.20)],
    "RULE_PUMP_VIB_HIGH": [("FC005", 0.55), ("FC002", 0.25), ("FC008", 0.20)],
    "RULE_PUMP_PRESS_LOW": [("FC003", 0.40), ("FC004", 0.35), ("FC002", 0.25)],
    "RULE_PUMP_FLOW_LOW": [("FC003", 0.45), ("FC004", 0.30), ("FC002", 0.25)],
    "RULE_PUMP_CURR_HIGH": [("FC002", 0.40), ("FC005", 0.35), ("FC006", 0.25)],
    "RULE_MTR_TEMP_HIGH": [("FC006", 0.55), ("FC002", 0.25), ("FC010", 0.20)],
    "RULE_MTR_VIB_HIGH": [("FC005", 0.50), ("FC002", 0.30), ("FC008", 0.20)],
    "RULE_MTR_CURR_IMBAL": [("FC002", 0.50), ("FC010", 0.30), ("FC006", 0.20)],
    "RULE_MTR_SPEED_LOW": [("FC002", 0.40), ("FC001", 0.35), ("FC006", 0.25)],
    "RULE_CMP_PRESS_HIGH": [("FC003", 0.40), ("FC007", 0.35), ("FC006", 0.25)],
    "RULE_CMP_OIL_LOW": [("FC004", 0.45), ("FC002", 0.30), ("FC003", 0.25)],
    "RULE_CMP_TEMP_HIGH": [("FC006", 0.50), ("FC007", 0.30), ("FC003", 0.20)],
    "RULE_CMP_VIB_HIGH": [("FC005", 0.45), ("FC002", 0.35), ("FC008", 0.20)],
    "RULE_HYD_PRESS_LOW": [("FC004", 0.45), ("FC003", 0.30), ("FC002", 0.25)],
    "RULE_HYD_FLOW_LOW": [("FC003", 0.40), ("FC004", 0.35), ("FC002", 0.25)],
    "RULE_HYD_TEMP_HIGH": [("FC006", 0.45), ("FC003", 0.30), ("FC009", 0.25)],
    "RULE_HYD_FILT_HIGH": [("FC009", 0.50), ("FC003", 0.30), ("FC007", 0.20)],
}

# base urgency contribution from severity level
SEVERITY_TO_BASE_URGENCY: dict[int, float] = {
    1: 1.0,
    2: 1.8,
    3: 2.8,
    4: 3.8,
    5: 4.5,
}


def get_rules_for_class(equipment_class: str) -> list[dict]:
    return [r for r in ALARM_RULES if r["equipment_class"] == equipment_class]
