# Deep Learning Optimization and Generalization

**When does a lower training loss give you a worse classifier?** In one Fashion-MNIST run, Adam cut training loss from 0.97 to 0.61 between epochs 19 and 40. Over those same epochs, test accuracy fell from 85.02% to 80.81%. The model had learned to predict hundreds more of the labels deliberately set to the wrong class.

This independent PyTorch study grew out of UC Berkeley’s public CS W182/282A lectures on [optimization](https://cs182sp21.github.io/static/slides/lec-4.pdf) and [dropout](https://cs182sp21.github.io/static/slides/lec-7.pdf), along with the discussion of noisy labels in [CS 189/289A, Lecture 19](https://people.eecs.berkeley.edu/~jrs/189s24/lec/19.pdf). The experiment and code are independent of the courses.

[Experiment plan](PROTOCOL.md) · [All 64 pairs](results/pairs.csv) · [Epoch logs](results/evaluation.csv) · [Summary with ranges](results/summary.csv)

![Training and validation losses diverge most for Adam without dropout, which also fits the most corrupted labels.](results/curves.png)

## Following the mistakes

For each seed, 2,400 training images received a uniformly sampled incorrect label. Keeping both labels makes it possible to count exactly how often the model predicts the injected error. Here is the first evaluation seed (101), with Adam and no dropout.

| Prediction on the 2,400 altered examples | Epoch 19 | Epoch 40 |
|---|---:|---:|
| Original class | 2,001 | 1,340 |
| Injected wrong class | 108 | 795 |
| Any other class | 291 | 265 |

Epoch 19 had the lowest cross-entropy on a clean validation set. By epoch 40, the model matched 687 more injected labels. These are aggregate counts. A wrong prediction can also arise from ordinary classification error, so the match rate alone cannot establish memorization for any particular image.

## Does the checkpoint matter across seeds?

All models ran for 40 epochs. For each run, compare the checkpoint with minimum validation cross-entropy to the last one on the same 10,000 test images. Each row averages eight seeds. Gain is the paired accuracy difference in percentage points, computed before rounding. The spread is one sample standard deviation across seeds.

| Training noise | Optimizer | Dropout | Epoch 40 | Selected | Gain ± SD (pp) | Wins |
|---|---|---:|---:|---:|---:|---:|
| 20% | Adam | 0 | 80.54% | 84.53% | +4.00 ± 1.51 | 8/8 |
| 20% | Adam | 0.3 | 84.64% | 85.27% | +0.64 ± 0.55 | 7/8 |
| 20% | Momentum SGD | 0 | 82.28% | 84.22% | +1.94 ± 1.19 | 8/8 |
| 20% | Momentum SGD | 0.3 | 84.59% | 84.91% | +0.32 ± 0.53 | 4/8 |
| Clean | Adam | 0 | 85.97% | 85.98% | +0.01 ± 0.62 | 3/8 |
| Clean | Adam | 0.3 | 86.76% | 86.43% | −0.34 ± 0.28 | 1/8 |
| Clean | Momentum SGD | 0 | 85.56% | 85.98% | +0.42 ± 0.40 | 7/8 |
| Clean | Momentum SGD | 0.3 | 85.95% | 86.22% | +0.26 ± 0.55 | 6/8 |

With noisy labels, **which optimizer looks better depends on when you compare them**. Without dropout, SGD led Adam by 1.75 points at epoch 40. Selecting by validation loss put Adam ahead by just 0.31 points. That small difference is weak evidence for choosing an optimizer.

Dropout reduced how much checkpoint selection mattered. At epoch 40, Adam matched 32.4% of the injected labels without dropout and 10.6% with dropout. The corresponding benefit of checkpoint selection shrank from 4.00 to 0.64 points. On clean data with dropout, the last Adam checkpoint actually won seven of eight comparisons. Cross-entropy depends on the probabilities assigned to the classes, so its minimum need not maximize accuracy.

## Design and limits

- A two-hidden-layer ReLU network (784 → 256 → 128 → 10) trained on a fixed, balanced subset of [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist). The split uses 12,000 training images and 5,000 clean validation images. The remaining 43,000 training images are unused.
- [48 tuning runs](results/rates.csv) covered three rates per optimizer, two seeds, two dropout settings and two noise levels. Averaging each run’s minimum validation loss selected 0.001 for Adam and 0.03 for SGD with momentum 0.9. This tuning rule favors validation-selected checkpoints.
- The 64 evaluation runs used eight fresh seeds. Within each seed, initial weights and minibatch order matched across conditions. All noisy conditions shared the same flips. Test scoring began after training finished.
- The results describe one split, one MLP and synthetic noise with a clean validation set. Seed variation includes the choice of flipped labels. It says little about a different dataset or systematic annotation errors. Checkpoint selection here saved no training time.

## Reproduce

The [reference run](results/environment.json) used Python 3.13.1 on an Apple M2 CPU. From the repository root, create a virtual environment and check the committed logs offline after installing the dependencies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python analyze.py
```

To retrain, run the commands below in a fresh checkout or keep a copy of the reference results. Training overwrites the logs. The downloader verifies four SHA-256 digests. Raw images and model weights stay local.

```sh
python dataset.py
python experiment.py --workers 3
python analyze.py
python -m unittest -v
```

The full run took about 2½ minutes on the reference machine. Floating-point results may vary across platforms. The two losses in the figure are cross-entropies measured at each epoch’s end with dropout disabled. In the logs, training accuracy uses the observed labels and `train_true_acc` uses the original ones.

Codex assisted with experimental design, implementation, execution, tests and writing.
