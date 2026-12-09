# Model Card: CIFAR-10 Convolutional Autoencoder

## Model summary
A compact PyTorch convolutional autoencoder. The encoder uses convolution layers with channel sizes 3 to 32, 32 to 64, and 64 to 128. The decoder uses transposed convolution layers 128 to 64 and 64 to 32, followed by a 32 to 3 convolution and sigmoid output. ReLU activations are used. The model has 258,051 trainable parameters.

## Intended use
Experimental removal of additive Gaussian noise from CIFAR-10-like 32 x 32 RGB images. Intended for coursework and research comparison, not production image restoration.

## Training data
CIFAR-10 training split: 45,000 images after a seeded split of the official 50,000-image training set. Validation: 5,000 images. Noise standard deviations used during training: 0.05, 0.10, and 0.20. The standard CIFAR-10 test split contains 10,000 images.

## Training setup
- Framework: PyTorch.
- Loss: mean squared error.
- Optimizer: Adam.
- Selected learning rate: 0.001.
- Learning-rate tuning: 0.001, 0.0005, and 0.0001; five epochs per configuration; seed 42.
- Final model evaluation used three training seeds: 123, 456, and 789.

## Evaluation
PSNR, SSIM, and MSE on 10,000 test images at noise levels 0.05, 0.10, and 0.20. Paired bootstrap confidence intervals used 1,000 resamples.

## Known limitations
Performance falls as noise increases. Some individual high-noise images score better with Gaussian filtering. The model was tested only on CIFAR-10 and synthetic Gaussian noise. It has not been tested on high-resolution photographs or other noise types.

## Ethical considerations
Denoising can remove or change image details. Outputs should not be treated as faithful evidence in high-stakes settings. Keep original images and review restored images before relying on them. Confirm dataset terms before redistribution.
