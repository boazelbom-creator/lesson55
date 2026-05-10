# PRD: Dueling DQN Trading System

## Overview
A minimal but complete reinforcement learning trading prototype using a Dueling DQN agent trained on stock market data.

---

## Environment
- Python inside a virtual environment (venv)
- Dependencies: `numpy`, `pandas`, `torch`, `matplotlib`, `psutil`, `yfinance`
- Each source file must not exceed 150 lines
- All parameters stored in a configuration file (`config.py`)

---

## Data
- Source: `yfinance`
- Ticker: configurable (default: `SPY`)
- Period: 6 months of daily OHLCV data
- Split: 80% train / 20% validation (chronological, no shuffling)
- Window: 30-day sliding window
- State shape per sample: `(30, num_features)`

---

## Features (per timestep)
4–6 features:
1. Log return (from close price)
2. RSI (14-period)
3. MACD or simplified momentum
4. Normalized volume

## Normalization
- All features normalized before being fed to the model
- Method: min-max scaling per feature, fitted on train set only, applied to both train and val sets (no data leakage)

---

## Model
- Framework: PyTorch
- Architecture: CNN + Dueling DQN
  - Conv1D: 32 filters → 64 filters, kernel_size=5
  - Input transposed inside `forward()`: `(batch, 30, features)` → `(batch, features, 30)`
  - Flatten → small Dense layer
  - Split into:
    - Value stream → scalar V(s)
    - Advantage stream → 3 values A(s, a)
  - Combined: `Q = V + (A - mean(A))`
- Output: 3 Q-values → actions: `0=HOLD`, `1=BUY`, `2=SELL`

---

## RL Setup
- Episodes: 20
- Max steps per episode: 150
- Batch size: 16
- Train every: 7 steps
- Minimum replay buffer size before training starts: configurable (default: 32)
- Exploration: epsilon-greedy
  - epsilon start: 1.0
  - epsilon end: 0.01
  - epsilon decay: 0.995 (applied after each episode)
  - all configurable in `config.py`
- Replay buffer: simple list

---

## Reward
- Reward = change in portfolio value
- Transaction cost: 0.002 per trade (applied on BUY or SELL)
- No additional trade penalty

---

## Reproducibility
- Random seed: configurable in `config.py`, applied to `numpy`, `torch`, and `random`

---

## Output / Visualization
Four matplotlib plots generated after training:
1. Price chart with BUY/SELL signals overlaid
2. Portfolio value over time
3. Reward per episode
4. System telemetry: CPU usage and memory usage (via `psutil`)

---

## Project Structure
```
lesson55/
├── config.py       # All parameters
├── data.py         # Data fetching and train/val split
├── features.py     # Feature engineering (RSI, MACD, volume norm, log return)
├── model.py        # Dueling DQN model definition
├── train.py        # RL training loop + replay buffer
├── plot.py         # All visualization
└── main.py         # Entry point — wires everything together
```

---

## Constraints & Notes
- This is a research prototype — not production trading software
- No runtime constraint — run until completion
- Validation is for observation only (no backprop on val data)
