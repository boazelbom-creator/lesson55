from config import CONFIG


class TradingEnv:
    def __init__(self, windows, prices):
        self.windows = windows
        self.prices = prices
        self.n = len(windows)
        self.tc = CONFIG["TRANSACTION_COST"]

    def reset(self):
        self.idx = 0
        self.cash = 1.0
        self.shares = 0.0
        self.portfolio_values = [1.0]
        return self.windows[0]

    def _portfolio_value(self):
        return self.cash + self.shares * self.prices[min(self.idx, self.n - 1)]

    def step(self, action):
        price = self.prices[self.idx]

        if action == 1 and self.cash > 0:       # BUY
            self.shares = self.cash * (1 - self.tc) / price
            self.cash = 0.0
        elif action == 2 and self.shares > 0:   # SELL
            self.cash = self.shares * price * (1 - self.tc)
            self.shares = 0.0

        self.idx += 1
        done = self.idx >= self.n - 1 or self.idx >= CONFIG["MAX_STEPS"]

        curr_val = self._portfolio_value()
        reward = curr_val - self.portfolio_values[-1]
        self.portfolio_values.append(curr_val)

        next_state = self.windows[min(self.idx, self.n - 1)]
        return next_state, reward, done
