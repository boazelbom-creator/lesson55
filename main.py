from config import CONFIG
from data import fetch_data, split_data
from features import build_features, normalize, build_windows
from train import train, validate
from plot import plot_all


def main():
    print(f"Fetching {CONFIG['TICKER']} data ({CONFIG['PERIOD']})...")
    df = fetch_data()
    train_df, val_df = split_data(df)
    print(f"Train: {len(train_df)} days | Val: {len(val_df)} days")

    train_feat = build_features(train_df)
    val_feat   = build_features(val_df)
    train_feat, val_feat = normalize(train_feat, val_feat)

    W = CONFIG["WINDOW_SIZE"]
    train_windows = build_windows(train_feat)
    val_windows   = build_windows(val_feat)
    train_prices  = train_df["Close"].values.astype(float)[W:]
    val_prices    = val_df["Close"].values.astype(float)[W:]

    print(f"Train windows: {len(train_windows)} | Val windows: {len(val_windows)}")
    print("Training...")
    model, episode_rewards, cpu_log, mem_log = train(train_windows, train_prices)

    print("Validating...")
    portfolio_values, actions = validate(model, val_windows, val_prices)

    buy_count  = actions.count(1)
    sell_count = actions.count(2)
    hold_count = actions.count(0)
    print(f"Validation actions — BUY: {buy_count} | SELL: {sell_count} | HOLD: {hold_count}")
    print(f"Final portfolio value: {portfolio_values[-1]:.4f}")

    print("Plotting...")
    plot_all(val_prices, actions, portfolio_values, episode_rewards, cpu_log, mem_log)


if __name__ == "__main__":
    main()
