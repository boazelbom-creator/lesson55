CONFIG = {
    "TICKER": "SPY",
    "PERIOD": "1y",          # 1y gives ~252 days; 6mo (~126 days) leaves too few val windows with W=30
    "WINDOW_SIZE": 30,
    "TRAIN_SPLIT": 0.8,
    "EPISODES": 100,
    "MAX_STEPS": 150,
    "BATCH_SIZE": 16,
    "TRAIN_EVERY": 7,
    "MIN_BUFFER": 32,
    "EPSILON_START": 1.0,
    "EPSILON_END": 0.01,
    "EPSILON_DECAY": 0.995,
    "RANDOM_SEED": 42,
    "TRANSACTION_COST": 0.002,
    "LR": 1e-3,
    "GAMMA": 0.99,
    "HIDDEN_DIM": 64,
}
