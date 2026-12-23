import numpy as np


def calculate_kinetic_energy(velocities, masses):
    """Calculate kinetic energy for a system of particles."""
    velocities = np.asarray(velocities, dtype=float)
    masses = np.asarray(masses, dtype=float)

    assert velocities.shape[0] == masses.shape[0]
    assert velocities.shape[1] == 2
    assert masses.shape == (velocities.shape[0],)

    return 0.5 * np.sum(masses[:, np.newaxis] * velocities**2)


def calculate_temperature(velocities, masses, k_b=1.0):
    """Calculate temperature in two dimensions using k_B = 1 by default."""
    velocities = np.asarray(velocities, dtype=float)
    masses = np.asarray(masses, dtype=float)

    n_particles = velocities.shape[0]
    degrees_of_freedom = 2 * n_particles
    kinetic_energy = calculate_kinetic_energy(velocities, masses)

    return 2.0 * kinetic_energy / (degrees_of_freedom * k_b)


def calculate_total_energy(velocities, masses, potential_energy):
    """Calculate total energy as kinetic plus potential energy."""
    kinetic_energy = calculate_kinetic_energy(velocities, masses)
    return kinetic_energy + potential_energy


def calculate_pressure(
    positions,
    velocities,
    masses,
    box_size,
    forces=None,
    k_b=1.0,
):
    """Calculate two-dimensional pressure using the virial theorem."""
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    masses = np.asarray(masses, dtype=float)

    assert positions.shape == velocities.shape
    assert positions.shape[1] == 2
    assert masses.shape == (positions.shape[0],)

    if forces is None:
        from src.forces import compute_forces

        forces, _ = compute_forces(positions, box_size=box_size)

    forces = np.asarray(forces, dtype=float)
    assert forces.shape == positions.shape

    virial = np.sum(positions * forces)
    temperature = calculate_temperature(velocities, masses, k_b=k_b)
    area = box_size**2

    return (positions.shape[0] * k_b * temperature + virial) / area
