# Adaptive Cruise Control using Fuzzy Logic + PID with TTC-based Adaptive Mode

## Description
This project simulates an Adaptive Cruise Control (ACC) system. It demonstrates:
- **Fuzzy vs PID control:** Comparing the performance of a Fuzzy Logic Controller against a traditional Proportional-Integral-Derivative (PID) Controller in maintaining safe distances and smooth acceleration.
- **TTC-based prediction:** Using Time-To-Collision calculations to proactively predict sudden changes and adjust the vehicle's speed and following distance.
- **Adaptive driving modes:** Dynamically switching driving behaviors (Safe, Normal, Aggressive) based on real-time traffic conditions and TTC.

## Setup Instructions

### Clone Repository
```bash
git clone <repo_url>
cd <repo_name>
```

### Create Virtual Environment (recommended)
```bash
python -m venv venv
```

#### Activate:
**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

## Run Commands

### Basic Run:
```bash
python main.py --compare --scenario sudden_braking
```

### Adaptive Mode:
```bash
python main.py --compare --scenario sudden_braking --adaptive
```

### Stop-and-Go:
```bash
python main.py --compare --scenario stop_and_go --adaptive
```

## Output
- Distance plots showing tracking performance.
- Controller comparison graphs capturing speed and acceleration profiles.
- Console logs showing TTC values and mode switching events.
