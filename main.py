import numpy as np
import os
from src.particles import initialize_particles
from src.forces import compute_forces
from src.integrator import velocity_verlet
from src.thermodynamics import (
    calculate_pressure,
    calculate_temperature,
    calculate_total_energy,
)
from src.visualization import save_for_ovito

def main():
    print("Запуск моделирования...")
    
    # 1. Создаем систему (16 частиц)
    n_particles = 16
    positions, velocities, masses = initialize_particles(n=n_particles)
    
    # Параметры из задания
    dt = 0.001
    steps = 5000
    
    times = []
    energies = []
    temperatures = []
    pressures = []
    trajectories = [] 
    
    print(f"Начинаем расчет {steps} шагов...")
    
    for step in range(steps):
        # 2. Шаг интегратора
        positions, velocities = velocity_verlet(positions, velocities, masses, dt, compute_forces)
        
        # Считаем энергию
        forces, potential_energy = compute_forces(positions)
        total_energy = calculate_total_energy(
            velocities, masses, potential_energy
        )
        temperature = calculate_temperature(velocities, masses)
        pressure = calculate_pressure(
            positions,
            velocities,
            masses,
            box_size=5.0,
            forces=forces,
        )
        
        times.append(step * dt)
        energies.append(total_energy)
        temperatures.append(temperature)
        pressures.append(pressure)
        
        # Сохраняем координаты (можно каждый шаг или каждый 10-й)
        if step % 10 == 0:
            trajectories.append(positions.copy())
        
    print("Моделирование завершено!")
    print(f"Полная энергия в начале: {energies[0]:.4f}")
    print(f"Полная энергия в конце:  {energies[-1]:.4f}")
    print(f"Температура в конце:      {temperatures[-1]:.4f}")
    print(f"Давление в конце:         {pressures[-1]:.4f}")
    
    # 3. Сохранение для OVITO
    # Создаем папку results, если ее нет
    if not os.path.exists("results"):
        os.makedirs("results")
        
    trajectories = np.array(trajectories)
    save_for_ovito("results/trajectory.xyz", trajectories)

if __name__ == "__main__":
    main()