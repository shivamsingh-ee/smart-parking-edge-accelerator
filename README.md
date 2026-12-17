# Smart Parking Edge Accelerator - Shivam Singh

Event-driven smart parking: vacant slot shown and reserved immediately,
prediction only when the lot is full or for future booking.

## Features
- Vacant slot detection and instant reservation
- Sensor fusion: magnetometer wake-up, gated second sensor
- On-chip edge decision, low energy per event
- Sparse GCN availability prediction for full lot
- Vehicle class: vacant / car / EV / bike / false trigger
- Simulation study with synthetic traces, assumed parameters

## Results (simulation)
- Gated fusion accuracy 93.1%, second sensor on 30.9% events
- GCN free-slot MAE 0.91 / 1.32 / 1.91 at +15/+30/+60 min
- Event-driven energy 5.36 J/day vs polling 8.77 J/day

## Run
python3 code/src/run_simulation.py
