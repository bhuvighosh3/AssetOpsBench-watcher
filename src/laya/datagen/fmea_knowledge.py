"""Equipment class → failure modes mapping for synthetic data generation."""

from __future__ import annotations

FAILURE_MODES: dict[str, list[str]] = {
    "pump": [
        "seal leakage",
        "impeller wear",
        "bearing failure",
        "cavitation",
        "shaft misalignment",
    ],
    "chiller": [
        "condenser water-side fouling",
        "refrigerant leak",
        "compressor motor failure",
        "low refrigerant charge",
        "tube scaling",
        "oil contamination",
    ],
    "motor": [
        "winding insulation breakdown",
        "bearing wear",
        "rotor bar crack",
        "overheating",
        "shaft misalignment",
    ],
    "compressor": [
        "valve plate failure",
        "piston ring wear",
        "oil separator failure",
        "intercooler fouling",
        "bearing failure",
    ],
    "hydraulic_pump": [
        "internal leakage",
        "contamination",
        "cavitation",
        "seal degradation",
        "relief valve failure",
    ],
}

EQUIPMENT_CLASSES = list(FAILURE_MODES.keys())

SENSOR_TEMPLATES: dict[str, list[dict[str, str | float | float]]] = {
    "pump": [
        {"name": "Discharge Pressure", "unit": "psi", "nominal": 85.0, "std": 10.0},
        {"name": "Suction Pressure", "unit": "psi", "nominal": 25.0, "std": 5.0},
        {"name": "Vibration", "unit": "mm/s", "nominal": 2.5, "std": 1.5},
        {"name": "Flow Rate", "unit": "GPM", "nominal": 120.0, "std": 20.0},
        {"name": "Motor Current", "unit": "A", "nominal": 35.0, "std": 5.0},
        {"name": "Bearing Temperature", "unit": "F", "nominal": 160.0, "std": 15.0},
    ],
    "chiller": [
        {"name": "Condenser Water Flow", "unit": "GPM", "nominal": 55.0, "std": 8.0},
        {"name": "Supply Temperature", "unit": "F", "nominal": 44.0, "std": 3.0},
        {"name": "Condenser Water Temperature", "unit": "F", "nominal": 85.0, "std": 5.0},
        {"name": "Evaporator Pressure", "unit": "psi", "nominal": 45.0, "std": 5.0},
        {"name": "Compressor Current", "unit": "A", "nominal": 280.0, "std": 30.0},
        {"name": "Efficiency", "unit": "kW/ton", "nominal": 0.65, "std": 0.1},
    ],
    "motor": [
        {"name": "Winding Temperature", "unit": "F", "nominal": 180.0, "std": 20.0},
        {"name": "Vibration", "unit": "mm/s", "nominal": 1.8, "std": 1.0},
        {"name": "Current", "unit": "A", "nominal": 50.0, "std": 8.0},
        {"name": "Speed", "unit": "RPM", "nominal": 1780.0, "std": 20.0},
        {"name": "Bearing Temperature", "unit": "F", "nominal": 155.0, "std": 12.0},
    ],
    "compressor": [
        {"name": "Discharge Pressure", "unit": "psi", "nominal": 200.0, "std": 25.0},
        {"name": "Suction Pressure", "unit": "psi", "nominal": 30.0, "std": 5.0},
        {"name": "Oil Pressure", "unit": "psi", "nominal": 60.0, "std": 8.0},
        {"name": "Discharge Temperature", "unit": "F", "nominal": 250.0, "std": 30.0},
        {"name": "Vibration", "unit": "mm/s", "nominal": 3.0, "std": 1.5},
    ],
    "hydraulic_pump": [
        {"name": "System Pressure", "unit": "bar", "nominal": 250.0, "std": 30.0},
        {"name": "Flow Rate", "unit": "L/min", "nominal": 60.0, "std": 10.0},
        {"name": "Oil Temperature", "unit": "C", "nominal": 50.0, "std": 8.0},
        {"name": "Vibration", "unit": "mm/s", "nominal": 2.0, "std": 1.2},
        {"name": "Filter Pressure Drop", "unit": "bar", "nominal": 0.5, "std": 0.3},
    ],
}


def get_failure_modes(equipment_class: str) -> list[str]:
    return FAILURE_MODES.get(equipment_class, FAILURE_MODES["pump"])


def get_sensor_templates(equipment_class: str) -> list[dict]:
    return SENSOR_TEMPLATES.get(equipment_class, SENSOR_TEMPLATES["pump"])
