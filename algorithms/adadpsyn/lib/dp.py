from __future__ import annotations
import math, random

def gaussian_noise(rng, sigma):
    # Box-Muller
    u1=max(rng.random(),1e-12); u2=rng.random()
    return sigma*math.sqrt(-2*math.log(u1))*math.cos(2*math.pi*u2)

def noisy_mean(values, rng, sigma):
    if not values: return 0.0
    return sum(values)/len(values) + gaussian_noise(rng, sigma)

def iterative_radius(center, points, target_frac=0.8, steps=3):
    # points: list of floats (1d stand-in for embeddings/logits)
    if not points: return 1.0, []
    R=max(abs(p-center) for p in points) or 1.0
    kept=points
    for _ in range(steps):
        kept=[p for p in points if abs(p-center)<=R]
        if len(kept)/len(points) >= target_frac:
            R*=0.85
        else:
            R*=1.1
            break
    return R, kept
