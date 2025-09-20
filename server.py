# server.py

import os
import time
import csv
import numpy as np
import flwr as fl

# ---------- Helper: aggregate evaluation metrics ----------
def aggregate_eval_metrics(eval_metrics):
    """
    eval_metrics: لیستی از تاپل‌های (num_examples: int, metrics: Dict[str, Scalar])
    خروجی: dict مثل {"acc_mean": ..., "acc_std": ...} اگر "acc" باشد.
    """
    accs = []
    for num_examples, metrics in eval_metrics:  # ← توجه: دو‌تایی است
        if isinstance(metrics, dict) and "acc" in metrics:
            accs.append(float(metrics["acc"]))
    if not accs:
        return {}
    return {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs))}

def main():
    server_addr = os.getenv("SERVER_ADDR", "127.0.0.1:8081")
    num_clients = int(os.getenv("NUM_CLIENTS", "3"))
    rounds = int(os.getenv("ROUNDS", "3"))

    # ---------- آماده‌سازی فایل CSV ----------
    logfile = f"history_{int(time.time())}.csv"
    with open(logfile, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "acc_mean", "acc_std"])

    # شمارنده‌ی ساده برای شمارهٔ راند (evaluate_metrics_aggregation_fn خودش round را نمی‌گیرد)
    round_counter = {"r": 0}  # از دیکشنری استفاده می‌کنیم تا در closure قابل تغییر باشد

    def eval_metrics_agg_fn(eval_metrics):
        """
        این تابع را Flower بعد از evaluate هر راند صدا می‌زند.
        ورودی: لیست [(num_examples, metrics_dict), ...]
        """
        agg = aggregate_eval_metrics(eval_metrics)
        # اگر چیزی برای نوشتن داریم، round_counter را افزایش بده و در CSV ذخیره کن
        if agg:
            round_counter["r"] += 1
            with open(logfile, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([round_counter["r"], agg["acc_mean"], agg["acc_std"]])
            # برای چاپ روی لاگ سرور هم مفیده:
            print(f"[server] Round {round_counter['r']} agg eval -> {agg}")
        return agg

    # ---------- Strategy ----------
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        on_fit_config_fn=lambda rnd: {"epochs": 1},
        evaluate_metrics_aggregation_fn=eval_metrics_agg_fn,  # ← تجمیع متریک‌ها
    )

    # ---------- Start Server ----------
    print(f"[server] Binding on {server_addr} (min_clients={num_clients})")
    fl.server.start_server(
        server_address=server_addr,
        strategy=strategy,
        config=fl.server.ServerConfig(num_rounds=rounds),
    )

if __name__ == "__main__":
    main()
