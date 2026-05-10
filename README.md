# Dueling DQN Trading System

A minimal reinforcement learning trading prototype. A Dueling DQN agent learns to trade a stock (default: SPY) using a CNN-based model trained on OHLCV data.

---

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install numpy pandas torch matplotlib psutil yfinance
```

---

## Run

```bash
python main.py
```

All parameters (ticker, episodes, epsilon, seed, etc.) can be changed in `config.py` before running.

---

## Project Structure

```
lesson55/
├── config.py       # All tunable parameters
├── data.py         # Data fetching and train/val split
├── features.py     # Feature engineering + normalization
├── model.py        # Dueling DQN model (CNN + Value/Advantage streams)
├── train.py        # RL training loop and replay buffer
├── plot.py         # All visualization
└── main.py         # Entry point
```

---

## Output Visualizations

> Results below are generated after a full training run. Run `python main.py` to reproduce.

![Training Results](results.png)

The plot contains four panels:

| Panel | Description |
|---|---|
| **Price + Signals** | Validation period close price with green ▲ BUY and red ▼ SELL markers |
| **Portfolio Value** | Normalized portfolio value (cash + position) across validation steps |
| **Reward per Episode** | Total reward accumulated each training episode — shows learning progress |
| **System Telemetry** | CPU % and memory (MB) sampled once per episode during training |

---

## Run Observations (50 episodes, CPU)

| Metric | Value |
|---|---|
| Training days | 200 |
| Validation days | 51 |
| Train windows | 170 |
| Val windows | 21 |
| Final epsilon | 0.778 |
| Validation BUY | 9 |
| Validation SELL | 5 |
| Validation HOLD | 6 |
| Final portfolio value | 1.0257 |

**Notes:**
- With 50 episodes the agent started issuing BUY actions during validation (9 buys vs 0 with 20 episodes), indicating early learning signal.
- Final portfolio value of 1.0257 represents a +2.57% gain over the validation period — a small but positive result.
- Rewards remain noisy throughout training — epsilon is still ~0.78 at the end, so roughly 78% of training actions are still random. More episodes are needed for stable convergence.
- The validation set is only 21 windows (very small). A +2.57% gain on 21 steps could partially be luck rather than learned skill.
- A real convergence signal would require: epsilon below ~0.3 (needs 230+ episodes with decay 0.995), training rewards trending upward consistently, and portfolio value above 1.0 across multiple runs.
- To see stronger learning, increase `EPISODES` to 200+ in `config.py` to allow epsilon to decay to ~0.36 and the replay buffer to accumulate richer experience.

---

## Configuration (config.py)

| Parameter | Default | Description |
|---|---|---|
| `TICKER` | `SPY` | Stock ticker to train on |
| `EPISODES` | `20` | Number of training episodes |
| `MAX_STEPS` | `100` | Max steps per episode |
| `BATCH_SIZE` | `16` | Replay buffer sample size |
| `TRAIN_EVERY` | `7` | Steps between training updates |
| `MIN_BUFFER` | `32` | Min buffer size before training |
| `EPSILON_START` | `1.0` | Initial exploration rate |
| `EPSILON_END` | `0.01` | Minimum exploration rate |
| `EPSILON_DECAY` | `0.995` | Decay factor per episode |
| `RANDOM_SEED` | `42` | Seed for reproducibility |
| `TRAIN_SPLIT` | `0.8` | Fraction of data used for training |
| `WINDOW_SIZE` | `30` | Sliding window size (days) |
| `TRANSACTION_COST` | `0.002` | Cost per trade |
