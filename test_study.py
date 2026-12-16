"""Offline checks for the published experiment. No data download needed."""
import json
import unittest
from collections import defaultdict
from statistics import mean

import numpy as np
import torch

from analyze import read
from dataset import indices, corrupt
from experiment import CFG, OUT, grid, network, run_id


def key(row):
    return run_id({k: row[k] for k in ("optimizer", "lr", "seed", "noise", "dropout")})


class StudyTests(unittest.TestCase):
    def test_disjoint_split(self):
        y = np.repeat(np.arange(10), 6000)
        train, val = indices(y, CFG)
        self.assertEqual(len(set(train) | set(val)), 17000)
        np.testing.assert_equal(np.bincount(y[train]), [1200]*10)
        np.testing.assert_equal(np.bincount(y[val]), [500]*10)

    def test_noise(self):
        y = torch.arange(10).repeat_interleave(1200)
        flipped = corrupt(y, .2, 101)
        self.assertTrue(torch.equal(y, corrupt(y, 0, 101)))
        self.assertTrue(torch.equal(flipped, corrupt(y, .2, 101)))
        self.assertEqual(torch.bincount(y[y != flipped]).tolist(), [240]*10)
        self.assertTrue(((flipped >= 0) & (flipped < 10)).all())

    def test_initialization(self):
        torch.manual_seed(101)
        a = network(0)
        torch.manual_seed(101)
        b = network(.3)
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))

    def histories(self, stage, rates):
        groups = defaultdict(list)
        for r in read(stage):
            groups[key(r)].append(r)
            total = sum(int(r[k]) for k in ("fit_wrong", "recovered", "other"))
            self.assertEqual(total, int(r["flipped"]))
            self.assertEqual(total, int(float(r["noise"])*12000))
        self.assertEqual(set(groups), {run_id(s) for s in grid(stage, rates)})
        for rows in groups.values():
            self.assertEqual([int(r["epoch"]) for r in rows], list(range(1, 41)))
        return groups

    def test_tuning_and_checkpoints(self):
        self.assertFalse(set(CFG["tuning_seeds"]) & set(CFG["evaluation_seeds"]))
        rates = json.loads((OUT / "selected_rates.json").read_text())
        scores = defaultdict(list)
        for rows in self.histories("tuning", CFG["learning_rates"]).values():
            scores[rows[0]["optimizer"], float(rows[0]["lr"])].append(min(float(r["val_ce"]) for r in rows))
        for opt, grid_rates in CFG["learning_rates"].items():
            self.assertEqual(rates[opt], min((mean(scores[opt, lr]), lr) for lr in grid_rates)[1])
        histories = self.histories("evaluation", {o: [v] for o, v in rates.items()})
        expected = {}
        for k, rows in histories.items():
            expected[k, "selected"] = min(rows, key=lambda r: float(r["val_ce"]))["epoch"]
            expected[k, "final"] = rows[-1]["epoch"]
        for r in read("test"):
            self.assertEqual(r["epoch"], expected.pop((key(r), r["checkpoint"])))
            self.assertEqual(int(r["test_n"]), 10000)
            self.assertEqual(int(r["test_correct"])/10000, float(r["test_acc"]))
        self.assertFalse(expected)

    def test_pairs(self):
        counts = {}
        for r in read("test"):
            counts[r["optimizer"], r["noise"], r["dropout"], r["seed"], r["checkpoint"]] = int(r["test_correct"])
        for r in read("pairs"):
            k = (r["optimizer"], r["noise"], r["dropout"], r["seed"])
            self.assertEqual((counts.pop((*k, "selected"))-counts.pop((*k, "final")))/100,
                             float(r["gain_pp"]))
        self.assertFalse(counts)


if __name__ == "__main__":
    unittest.main()
