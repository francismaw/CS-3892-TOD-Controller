# CS-3892 TOD Controller
 
Simulation of Team Owen Dong (TOD) car-following controller mixed into human-driven (IDM) traffic on a single-lane ring road, plus an improved version of the controller and an ablation study of the improvements. Fuel use is estimated with the VT-Micro model.
Created for Vanderbilt CS 3892 - Projects In Autonomous Vehicles and Traffic 
Instructed by Dr. Dan Work and Dr. Jonathan Sprinkle.
 
## Contents
 
| Path | What it is |
| --- | --- |
| `UpdatedLargeScale.ipynb` | Main notebook: controller and IDM definitions, ring-road simulation, sweeps over traffic density and TOD penetration rate, plots |
| `Ablation/simulate.py` | Runs the 2×2×2 ablation (predictive braking, asymmetric gains, gradual damping) across densities 10–140 veh/km, 10 seeds each, and writes `runs.csv` |
| `Ablation/analyze.py` | Reads `runs.csv`, computes paired differences and 95% confidence intervals, and writes `intervals.csv`, `paired.csv`, and figures `fuel_40` and `density` (PDF and PNG) |
| `comparisons.pdf`, `D.pdf` | Saved result figures |
 
## Controller
 
The original TOD controller keeps the gap to the car ahead inside a band of `τv + g_min` to `2τv + g_min`, and corrects only when the gap leaves that band. The improved version adds:
 
- **Predictive braking**: uses the predicted gap when closing on the car ahead
- **Asymmetric gains**: brakes harder than it accelerates
- **Gradual damping**: phases in the relative-speed term instead of switching it on abruptly
 
Acceleration is clipped to −3.0 to 1.5 m/s².
 
## Requirements
 
Python 3 with `numpy`, `pandas`, `scipy`, `matplotlib`, and `numba`. The notebook falls back to plain Python if `numba` is missing, but it will be slow.
 
```bash
pip install numpy pandas scipy matplotlib numba
```
 
## Usage
 
Run the notebook top to bottom for the main experiments. For the ablation:
 
```bash
python Ablation/simulate.py   # writes Ablation/runs.csv
python Ablation/analyze.py    # writes intervals, paired differences, and figures
```
