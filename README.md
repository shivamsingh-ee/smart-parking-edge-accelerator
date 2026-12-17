![Results](results-graph.png)
# Smart Parking Edge Accelerator

**Shivam Singh** - Digital IC Design Engineer, MS EE Arizona State University (2024)

Event-driven smart parking: vacant slot shown and reserved immediately.
Prediction only when the lot is full or for future booking.

![Diagram](diagram-v2.png)

## Features
- Vacant slot detection and instant reservation
- Sensor fusion: magnetometer wake-up, gated second sensor
- On-chip edge decision, low energy per event
- Sparse GCN availability prediction for full lot
- Vehicle class: vacant / car / EV / bike / false trigger

## Results (simulation study)
- Gated fusion accuracy: 93.1%
- Second sensor on: 30.9% of events
- GCN free-slot MAE: 0.91 / 1.32 / 1.91 at +15 / +30 / +60 min
- Energy: 5.36 J/day event-driven vs 8.77 J/day polling

Simulation only: synthetic traces, assumed parameters, no field data.

## Files
- `run_simulation.py` - main simulation
- `fusion_classifier.py` - sensor fusion
- `gcn_model.py` - availability prediction
- `energy_model.py` - energy model
- `diagram.png` - system diagram

## Run
```bash
pip install numpy pandas matplotlib
python3 run_simulation.py
```
