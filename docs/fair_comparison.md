# Experimental comparison and compute-budget note

The three methods were selected using validation data and evaluated on the same held-out CIFAR-10 test images at noise standard deviations 0.05, 0.10, and 0.20. The classical baselines each evaluated three candidate settings (Gaussian sigma 0.5, 1.0, 1.5; median window sizes 3, 5, 7). The autoencoder evaluated three learning rates (0.001, 0.0005, 0.0001), with five epochs per candidate and tuning seed 42. Final autoencoder results were obtained from three separately seeded ten-epoch runs (123, 456, 789).

This is a matched-data and validation-selection comparison, not an equal-compute comparison. Classical filtering is non-parametric and requires no iterative model training, while each autoencoder candidate requires five training epochs and each final seed requires ten more. Therefore, the study compares restoration quality under the chosen validation protocol; it does not claim equal wall-clock time, energy use, or compute budget. No compute-time measurements were recorded, so none are reported.

The test set was not used to select filter settings or the autoencoder learning rate. All methods use the same fixed noisy test tensors within each noise level. For PSNR and SSIM, higher values indicate better quality; for MSE, lower is better.
