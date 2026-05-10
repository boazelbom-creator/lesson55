import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def plot_all(prices, actions, portfolio_values, episode_rewards, cpu_log, mem_log, save_path="results.png"):
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig)

    # 1. Price + buy/sell signals
    ax1 = fig.add_subplot(gs[0, 0])
    n = len(actions)
    ax1.plot(prices[:n], color="gray", label="Price")
    buy_idx  = [i for i, a in enumerate(actions) if a == 1]
    sell_idx = [i for i, a in enumerate(actions) if a == 2]
    if buy_idx:
        ax1.scatter(buy_idx, [prices[i] for i in buy_idx],  marker="^", color="green", s=80, zorder=5, label="BUY")
    if sell_idx:
        ax1.scatter(sell_idx, [prices[i] for i in sell_idx], marker="v", color="red",   s=80, zorder=5, label="SELL")
    ax1.set_title("Price + Signals")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Price ($)")
    ax1.legend(fontsize=8)

    # 2. Portfolio value over time
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(portfolio_values, color="steelblue")
    ax2.set_title("Portfolio Value Over Time")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Value (normalized)")

    # 3. Reward per episode
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(range(1, len(episode_rewards) + 1), episode_rewards, marker="o", color="purple")
    ax3.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax3.set_title("Reward per Episode")
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("Total Reward")

    # 4. System telemetry
    ax4 = fig.add_subplot(gs[1, 1])
    ax4b = ax4.twinx()
    ax4.plot(cpu_log, color="orange", label="CPU %")
    ax4b.plot(mem_log, color="teal", linestyle="--", label="Memory MB")
    ax4.set_title("System Telemetry")
    ax4.set_xlabel("Episode")
    ax4.set_ylabel("CPU %")
    ax4b.set_ylabel("Memory (MB)")
    ax4.legend(loc="upper left", fontsize=8)
    ax4b.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Plot saved to {save_path}")
