import numpy as np
import torch
import torch.nn as nn
import random
import psutil
from collections import deque
from config import CONFIG
from model import DuelingDQN
from env import TradingEnv


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(train_windows, train_prices):
    set_seed(CONFIG["RANDOM_SEED"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_features = train_windows.shape[2]

    model = DuelingDQN(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["LR"])
    loss_fn = nn.MSELoss()
    buffer = deque(maxlen=10000)
    epsilon = CONFIG["EPSILON_START"]
    episode_rewards, cpu_log, mem_log = [], [], []
    proc = psutil.Process()
    env = TradingEnv(train_windows, train_prices)

    for ep in range(CONFIG["EPISODES"]):
        state = env.reset()
        total_reward = 0.0

        for step in range(CONFIG["MAX_STEPS"]):
            if np.random.rand() < epsilon:
                action = np.random.randint(3)
            else:
                with torch.no_grad():
                    s = torch.FloatTensor(state).unsqueeze(0).to(device)
                    action = model(s).argmax().item()

            next_state, reward, done = env.step(action)
            buffer.append((state, action, reward, next_state, float(done)))
            state = next_state
            total_reward += reward

            if len(buffer) >= CONFIG["MIN_BUFFER"] and step % CONFIG["TRAIN_EVERY"] == 0:
                batch = random.sample(buffer, CONFIG["BATCH_SIZE"])
                s_, a_, r_, ns_, d_ = zip(*batch)
                s_  = torch.FloatTensor(np.array(s_)).to(device)
                ns_ = torch.FloatTensor(np.array(ns_)).to(device)
                a_  = torch.LongTensor(a_).to(device)
                r_  = torch.FloatTensor(r_).to(device)
                d_  = torch.FloatTensor(d_).to(device)

                q   = model(s_).gather(1, a_.unsqueeze(1)).squeeze()
                with torch.no_grad():
                    tgt = r_ + CONFIG["GAMMA"] * model(ns_).max(1)[0] * (1 - d_)
                loss = loss_fn(q, tgt)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if done:
                break

        epsilon = max(CONFIG["EPSILON_END"], epsilon * CONFIG["EPSILON_DECAY"])
        episode_rewards.append(total_reward)
        cpu_log.append(psutil.cpu_percent(interval=0.05))
        mem_log.append(proc.memory_info().rss / 1024 ** 2)
        print(f"Ep {ep + 1:02d}/{CONFIG['EPISODES']} | Reward: {total_reward:+.6f} | Epsilon: {epsilon:.3f}")

    return model, episode_rewards, cpu_log, mem_log


def validate(model, val_windows, val_prices):
    device = next(model.parameters()).device
    env = TradingEnv(val_windows, val_prices)
    state = env.reset()
    actions = []
    model.eval()

    with torch.no_grad():
        for _ in range(CONFIG["MAX_STEPS"]):
            s = torch.FloatTensor(state).unsqueeze(0).to(device)
            action = model(s).argmax().item()
            actions.append(action)
            state, _, done = env.step(action)
            if done:
                break

    return env.portfolio_values, actions
