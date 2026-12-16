# When does fitting the training labels hurt?

**Primary comparison.** With 20% synthetic training-label noise, how much does
selecting the checkpoint with the lowest clean validation cross-entropy change
test accuracy relative to using epoch 40? Report paired differences in percentage
points for every optimizer and dropout setting. The first minimum wins a tie.
Keep training through epoch 40 even after the validation minimum.

**Secondary comparisons.** Repeat without corruption. At a common learning
rate within each optimizer, compare dropout to no dropout at epoch 40 and
at the selected checkpoint. Track the fraction of corrupted training examples
classified as their assigned wrong label, their original class, or another class.
Inspect training and validation loss together. Fitting a wrong label need not
imply a drop in aggregate accuracy.

## Design fixed before training

- Use a fixed stratified draw from the official Fashion-MNIST training set.
  Take 1,200 examples per class for training, then 500 per class for validation.
  Leave the rest unused. This small-data design makes it feasible to run many
  matched trials on a CPU. Reserve all 10,000 official test examples for scoring.
- Scale intensity to [0, 1]. Use a 784 → 256 → 128 → 10 ReLU network with
  dropout after each hidden activation. No augmentation, weight decay, learning
  rate schedule, batch normalization or test-time dropout.
- For each seed corrupt exactly 20% of each training class by choosing uniformly
  among the other nine classes. Hold these assignments, initialization and
  minibatch order fixed across the paired conditions. The clean arm keeps the
  original labels. Change the corruption and training randomness between seeds.
- Tune three constant learning rates per optimizer. For each rate, average the
  minimum validation cross-entropy over two tuning seeds and all four
  dropout × noise conditions, giving each run equal weight. Use the lowest
  mean (smaller rate breaks ties). Share that rate across conditions so that
  a dropout or noise comparison does not also change the learning rate.
  This criterion favors checkpoint selection. It does not optimize final-epoch
  performance separately.
- Freeze the rates. Train all eight conditions on eight new seeds. Score both
  checkpoints on the official test set only after all models have been fitted.
  Show all paired results, their means, sample standard deviations and ranges.
  Seed variation is conditional on this split and test set. It does not measure
  uncertainty from resampling the population.
- Keep the same number of updates per run, including the last partial batch.
  Treat the two optimizers as specific training recipes under this budget.
  Do not claim a universal ranking or extrapolate to naturally occurring noise.

All grid values and seeds are specified in [protocol.json](protocol.json).
