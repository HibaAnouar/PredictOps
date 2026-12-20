"""Engineered features computed from a single row (so they cannot leak information)."""

import numpy as np

ENGINEERED_FEATURES = ["temperature_difference", "rotational_power", "strain_proxy"]


def add_engineered_features(X):
    """Return a copy of X with three physics-inspired columns added."""
    X = X.copy()
    # How much hotter the process is than the air [K]: small means poor heat evacuation.
    X["temperature_difference"] = X["process_temperature"] - X["air_temperature"]
    # Mechanical power [W] = torque [Nm] x angular speed [rad/s]; 1 rpm = 2*pi/60 rad/s.
    X["rotational_power"] = X["torque"] * X["rotational_speed"] * 2 * np.pi / 60
    # High torque on a worn tool [Nm x min].
    X["strain_proxy"] = X["torque"] * X["tool_wear"]
    return X
