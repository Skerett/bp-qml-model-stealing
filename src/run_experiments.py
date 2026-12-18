import argparse
import subprocess
import sys
import time
import csv
import requests
from src.common import VICTIMS_DIR, STOLEN_DATASETS_DIR, RESULTS_DIR,  ApiMode

def load_completed_runs():
    results_path = RESULTS_DIR / "results.csv"
    if not results_path.exists():
        return set()

    completed = set()
    with open(results_path, mode="r", newline="") as f:
        for row in csv.DictReader(f):
            completed.add((row["victim"], row["mode"], row["surrogate"],
                           row["budget"], row["epochs"], row["seed"]))
    return completed

def run_single_attack(victim, mode, surrogate, budget, epochs, seed, completed):
    key = (victim, mode.value, surrogate, str(budget), str(epochs), str(seed))
    if key in completed:
        print(f"Skipping...")
        return
    subprocess.run([sys.executable, 
                    "-m", "src.attack.train_surrogate", 
                    "--victim", victim, "--mode", mode.value, "--surrogate", surrogate, 
                    "--budget", str(budget), "--epochs", str(epochs), 
                    "--seed", str(seed)], check=True)
    completed.add(key)

# Argument parsing
parser = argparse.ArgumentParser()
parser.add_argument(
    "--stage",
    choices=["victims", "collect", "attack", "all"],
    required=True,
    help="Which stage to run?",
)
args = parser.parse_args()

# Constants
VICTIMS = ["mlp", "cnn", "hybrid_mlp", "hybrid_cnn"]
SURROGATES = ["mlp", "cnn", "hybrid_mlp_real_amp", "hybrid_mlp_su2", "hybrid_cnn_real_amp", "hybrid_cnn_su2"]
BUDGETS = [100, 250, 500, 1000, 2000]
SEEDS = [42]
EPOCHS = 15

# Whole pipeline
if args.stage in ("victims", "all"):
    # Training victim models
    for victim in VICTIMS:
        model_path = VICTIMS_DIR / f"victim_model_{victim}.pth"
        if model_path.exists():
            print(f"Skipping {victim}, already exists")
            continue
        subprocess.run([sys.executable, "-m", "src.victim.train", "--model", victim], check=True)

if args.stage in ("collect", "all"):
    # Collecting victims answers for surrogate training
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.victim.api_server:app"])
    try:
        # Try to connect to API
        for _ in range(30):
                try:
                    if requests.get("http://localhost:8000/docs", timeout=1).status_code == 200:
                        break
                except requests.ConnectionError:
                    time.sleep(1)
        else:
            raise RuntimeError("API server se nepodařilo spustit!")

        # Collecting answers for victims and modes that don't locally exist already
        for victim in VICTIMS:
            for mode in ApiMode:
                stolen_data_path = STOLEN_DATASETS_DIR / f"{victim}__{mode.value}__2000.pt"
                if stolen_data_path.exists():
                    print(f"Skipping {victim}__{mode.value}__2000.pt, already exists")
                    continue
                subprocess.run(
                    [sys.executable,
                        "-m", "src.attack.collect",
                        "--victim", victim,
                        "--mode", mode.value], check=True)
    finally:
        # Shuting down API
        server.terminate()
        server.wait()

if args.stage in ("attack", "all"):
    # Training attackers surrogate models
    completed = load_completed_runs()
    run_single_attack(victim="hybrid_cnn", mode=ApiMode.HARD_LABEL, surrogate="mlp", budget=10, epochs=50, seed=42, completed=completed)