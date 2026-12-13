"""
Generate a reproducible synthetic mobile-phone price dataset.
Run: python generate_dataset.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N_RECORDS = 1500
OUTPUT = Path("dataset/mobile_prices.csv")

def main():
    rng = np.random.default_rng(SEED)
    ram = rng.integers(512, 12289, N_RECORDS)
    battery = rng.integers(2000, 7001, N_RECORDS)
    camera = np.clip(rng.normal(24, 13, N_RECORDS), 2, 108).round(1)
    screen = np.clip(rng.normal(6.2, 0.65, N_RECORDS), 4.5, 7.8).round(2)

    latent_score = (
        0.42 * (ram / 12288)
        + 0.20 * (battery / 7000)
        + 0.24 * (camera / 108)
        + 0.14 * ((screen - 4.5) / (7.8 - 4.5))
        + rng.normal(0, 0.095, N_RECORDS)
    )
    thresholds = np.quantile(latent_score, [0.25, 0.50, 0.75])
    price_range = np.digitize(latent_score, thresholds).astype(int)

    brands = ["Aster", "Nova", "Orion", "Pixelon", "Zenith", "Mobi"]
    model_names = [f"{brands[i % len(brands)]} Model {i+1:04d}" for i in range(N_RECORDS)]
    data = pd.DataFrame({
        "model_name": model_names,
        "ram_mb": ram,
        "battery_power_mah": battery,
        "camera_mp": camera,
        "screen_size_in": screen,
        "price_range": price_range
    })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT, index=False)
    print(f"Saved {len(data)} rows to {OUTPUT}")
    print("Duplicate model names:", data["model_name"].duplicated().sum())
    print("Class counts:")
    print(data["price_range"].value_counts().sort_index())

if __name__ == "__main__":
    main()
