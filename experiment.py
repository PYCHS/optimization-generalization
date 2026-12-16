"""CPU experiment. The training and tuning paths never load the test partition."""

import argparse
import csv
import json
import multiprocessing as mp
import platform
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dataset import corrupt, read_idx, tensors, training_data

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "protocol.json").read_text())
OUT = ROOT / "results"
MODELS = ROOT / "artifacts"
BATCH = None


def write_rows(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def network(p):
    first, second = CFG["hidden"]
    return nn.Sequential(
        nn.Linear(784, first), nn.ReLU(), nn.Dropout(p),
        nn.Linear(first, second), nn.ReLU(), nn.Dropout(p),
        nn.Linear(second, 10),
    )


def grid(stage, rates):
    for opt, options in rates.items():
        for lr in options:
            for seed in CFG[stage + "_seeds"]:
                for noise in CFG["noise_rates"]:
                    for dropout in CFG["dropout_rates"]:
                        yield dict(optimizer=opt, lr=lr, seed=seed, noise=noise, dropout=dropout)


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def init_worker():
    global BATCH
    configure()
    BATCH = training_data(CFG)


def accuracy(logits, y):
    return (logits.argmax(1) == y).double().mean().item()


@torch.no_grad()
def diagnostics(model, batch, observed):
    x, true, vx, vy = batch
    model.eval()
    train, val = model(x), model(vx)
    flipped = true != observed
    pred = train.argmax(1)[flipped]
    wrong = (pred == observed[flipped]).sum().item()
    recovered = (pred == true[flipped]).sum().item()
    return dict(
        train_ce=F.cross_entropy(train, observed).item(),
        train_acc=accuracy(train, observed), train_true_acc=accuracy(train, true),
        val_ce=F.cross_entropy(val, vy).item(), val_acc=accuracy(val, vy),
        flipped=len(pred), fit_wrong=wrong, recovered=recovered,
        other=len(pred) - wrong - recovered,
    )


def run_id(spec):
    return "{optimizer}-{lr}-{seed}-{noise}-{dropout}".format(**spec)


def fit(task):
    stage, spec = task
    x, true, _, _ = BATCH
    seed = spec["seed"]
    observed = corrupt(true, spec["noise"], seed)
    # Initialization, dropout and data order have separate random streams.
    torch.manual_seed(seed)
    model = network(spec["dropout"])
    torch.manual_seed(seed + 10000)
    order = torch.Generator().manual_seed(seed + 20000)
    if spec["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=spec["lr"], momentum=CFG["momentum"])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=spec["lr"])
    history, best = [], float("inf")
    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        for idx in torch.randperm(len(true), generator=order).split(CFG["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[idx]), observed[idx])
            loss.backward()
            optimizer.step()
        row = dict(**spec, epoch=epoch, **diagnostics(model, BATCH, observed))
        if not np.isfinite([row["val_ce"], row["train_ce"]]).all():
            raise FloatingPointError(f"Non-finite loss in {spec}, epoch {epoch}")
        history.append(row)
        if row["val_ce"] < best:
            best = row["val_ce"]
            if stage == "evaluation":
                selected = deepcopy(model.state_dict())
    if stage == "evaluation":
        torch.save({"selected": selected, "final": model.state_dict()}, MODELS / f"{run_id(spec)}.pt")
    return history


def select_rates(histories):
    scores = defaultdict(list)
    for history in histories:
        row = min(history, key=lambda r: r["val_ce"])
        scores[row["optimizer"], row["lr"]].append(row["val_ce"])
    table = [dict(optimizer=o, lr=lr, n=len(v), mean_min_val_ce=mean(v))
             for (o, lr), v in sorted(scores.items())]
    rates = {}
    for opt in CFG["learning_rates"]:
        candidates = [r for r in table if r["optimizer"] == opt]
        rates[opt] = min(candidates, key=lambda r: (r["mean_min_val_ce"], r["lr"]))["lr"]
    return rates, table


def train(pool, stage, rates):
    specs = list(grid(stage, rates))
    histories = []
    for i, rows in enumerate(pool.map(fit, [(stage, spec) for spec in specs]), 1):
        histories.append(rows)
        if i % 4 == 0:
            print(f"{stage}: {i}/{len(specs)}", flush=True)
    write_rows(OUT / f"{stage}.csv", [r for history in histories for r in history])
    return histories


@torch.no_grad()
def score(histories, rates):
    specs = list(grid("evaluation", {opt: [lr] for opt, lr in rates.items()}))
    assert len(histories) == len(specs)
    paths = [MODELS / f"{run_id(spec)}.pt" for spec in specs]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Fit all evaluation models before test scoring.")
    x, y = tensors(*read_idx("t10k"))
    rows = []
    for spec, history, path in zip(specs, histories, paths, strict=True):
        states = torch.load(path, map_location="cpu", weights_only=True)
        model = network(spec["dropout"]).eval()
        for name, row in [("selected", min(history, key=lambda r: r["val_ce"])), ("final", history[-1])]:
            model.load_state_dict(states[name])
            logits = model(x)
            rows.append(dict(**spec, checkpoint=name, epoch=row["epoch"],
                             test_correct=int((logits.argmax(1) == y).sum()), test_n=len(y),
                             test_acc=accuracy(logits, y), test_ce=F.cross_entropy(logits, y).item()))
    write_rows(OUT / "test.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    configure()
    MODELS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if set(CFG["tuning_seeds"]) & set(CFG["evaluation_seeds"]):
        raise ValueError("Tuning and evaluation seeds overlap")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=init_worker) as pool:
        tuning = train(pool, "tuning", CFG["learning_rates"])
        rates, table = select_rates(tuning)
        write_rows(OUT / "rates.csv", table)
        (OUT / "selected_rates.json").write_text(json.dumps(rates, indent=2) + "\n")
        print(f"Locked rates: {rates}", flush=True)
        runs = train(pool, "evaluation", {opt: [lr] for opt, lr in rates.items()})
    score(runs, rates)
    env = dict(python=platform.python_version(), platform=platform.system(), machine=platform.machine(),
               torch=str(torch.__version__), numpy=np.__version__, device="cpu", workers=args.workers,
               torch_threads_per_worker=torch.get_num_threads())
    (OUT / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    print("Test results written.", flush=True)


if __name__ == "__main__":
    main()
