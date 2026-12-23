import numpy as np

from src.thermodynamics import (
    calculate_pressure,
    calculate_temperature,
    calculate_total_energy,
)


def test_temperature():
    velocities = np.array([[1.0, 0.0], [0.0, 2.0]])
    masses = np.array([1.0, 2.0])

    assert calculate_temperature(velocities, masses) == 2.25


def test_total_energy():
    velocities = np.array([[1.0, 0.0], [0.0, 2.0]])
    masses = np.array([1.0, 2.0])

    assert calculate_total_energy(velocities, masses, 3.0) == 7.5


def test_pressure():
    positions = np.array([[1.0, 1.0]])
    velocities = np.array([[1.0, 0.0]])
    masses = np.array([1.0])
    forces = np.array([[1.0, 2.0]])

    pressure = calculate_pressure(
        positions,
        velocities,
        masses,
        box_size=2.0,
        forces=forces,
    )

    assert pressure == 0.875
