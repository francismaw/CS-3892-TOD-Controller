from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

# Predictive braking, asymmetric gains, gradual damping
DESIGN = {
    "Original TOD": (0, 0, 0),
    "A": (1, 0, 0),
    "B": (0, 1, 0),
    "C": (0, 0, 1),
    "D": (1, 1, 0),
    "E": (1, 0, 1),
    "F": (0, 1, 1),
    "Improved TOD": (1, 1, 1),
}
BRAKE, ACCEL = 0.6, 0.4
DT, STEPS, WARMUP = 0.1, 36000, 1500


@njit
def command(v, gap, relative, predictive, asymmetric, gradual):
    low, high = 3 * v + 5, 6 * v + 5
    predicted = gap + (2 * min(relative, 0.0) if predictive else 0.0)
    brake = min(predicted - low, 0.0)
    accel = max(gap - high, 0.0)
    deviation = max(-brake, accel)
    if deviation == 0:
        return 0.0
    weight = min(1.0, deviation / 3.0) if gradual else 1.0
    kb, ka = (BRAKE, ACCEL) if asymmetric else (0.5, 0.5)
    correction = kb * brake if brake < 0 else ka * accel
    return min(1.5, max(-3.0, correction + 0.3 * relative * weight))


@njit
def _idm_acceleration(vel, gap, relative_vel, v0, T, s0, a, b, delta):
    closing_term = -vel * relative_vel / (2 * np.sqrt(a * b))

    desired_gap = s0 + np.maximum(0.0, vel * T + closing_term)

    return a * (1 - (vel / v0) ** delta - (desired_gap / np.maximum(gap, 1e-3)) ** 2)


L = np.array(
    [
        [-7.73452, 0.22946, -0.00561, 9.77e-5],
        [0.02799, 0.0068, -0.00077221, 0.00000838],
        [-0.0002228, -0.00004402, 7.90e-7, 8.17e-7],
        [1.09e-6, 4.80e-8, 3.27e-8, -7.79e-9],
    ]
)
M = np.array(
    [
        [-7.73452, -0.01799, -0.00427, 0.00018829],
        [0.02804, 0.00772, 0.00083744, -0.00003387],
        [-0.00021988, -0.00005219, -7.44e-6, 2.77e-7],
        [1.08e-6, 2.47e-7, 4.87e-8, 3.79e-10],
    ]
)


@njit
def fuel_rate(speed, acceleration, positive=L, negative=M):
    """VT-Micro L/s for one vehicle given m/s and applied m/s²."""
    v, a = speed * 3.6, acceleration * 3.6
    c = positive if a >= 0 else negative
    log_rate = 0.0
    for i in range(3, -1, -1):
        row = ((c[i, 3] * a + c[i, 2]) * a + c[i, 1]) * a + c[i, 0]
        log_rate = log_rate * v + row
    return np.exp(log_rate)


assert np.isclose(fuel_rate(2.0, 2.0), 0.002338176, rtol=0.001)
for a, matrix in [(-1.0, M), (0.0, L), (1.0, L)]:
    expected = np.polynomial.polynomial.polyval2d(36.0, a * 3.6, matrix)
    assert np.isclose(fuel_rate(10.0, a), np.exp(expected))


@njit(nogil=True)
def measure(x, velocity, controlled, flags):
    n = len(x)
    next_v = np.empty(n)
    distance = fuel = 0.0
    for step in range(STEPS):
        speed_sum = rate_sum = 0.0
        for i in range(n):
            j = (i + 1) % n
            gap = x[j] - x[i] + (2000.0 if j == 0 else 0.0) - 5.0
            v = velocity[i]
            relative = velocity[j] - v
            if controlled[i]:
                a = command(v, gap, relative, *flags)
            else:
                a = _idm_acceleration(
                    v, gap, relative, 120 / 3.6, 1.6, 2.0, 0.73, 1.67, 4.0
                )
            if gap + DT * relative <= 0:
                return np.nan, np.nan
            if not np.isfinite(a):
                raise ValueError("Collision or invalid acceleration")
            next_v[i] = max(0.0, v + a * DT)
            if step >= WARMUP:
                rate_sum += fuel_rate(v, (next_v[i] - v) / DT, L, M)
                speed_sum += v
        fuel += DT * rate_sum
        distance += DT * speed_sum
        for i in range(n):
            x[i] += velocity[i] * DT
        velocity, next_v = next_v, velocity
    return fuel, distance


def run(pair):
    density, seed = pair
    n = 2 * density
    vel_seed, placement_seed = np.random.SeedSequence(seed).spawn(2)
    x = np.arange(n, dtype=float) * 2000 / n
    v = np.maximum(0.0, np.random.default_rng(vel_seed).normal(0.0, 0.1, n))
    mask = np.zeros(n, dtype=bool)
    mask[np.random.default_rng(placement_seed).permutation(n)[: n // 4]] = True
    hours = (STEPS - WARMUP) * DT / 3600
    rows = []
    for name, flags in DESIGN.items():
        fuel, meters = measure(x.copy(), v.copy(), mask, flags)
        status = "collision" if np.isnan(meters) else "ok"
        rows.append(
            dict(
                status=status,
                density=density,
                seed=seed,
                experiment=name,
                predictive=flags[0],
                asymmetric=flags[1],
                gradual=flags[2],
                fuel_l=fuel,
                fleet_km=meters / 1000,
                l_per_100km=100000 * fuel / meters if meters else np.nan,
                lph_per_car=fuel / (n * hours),
                flow=density * meters / (1000 * n * hours),
            )
        )
    return rows


if __name__ == "__main__":
    pairs = [(d, s) for d in range(10, 141, 10) for s in range(10)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        data = pd.DataFrame(row for group in pool.map(run, pairs) for row in group)
    data.to_csv(Path(__file__).with_name("runs.csv"), index=False)
    print(data[data.density == 40].groupby("experiment").mean(numeric_only=True))
