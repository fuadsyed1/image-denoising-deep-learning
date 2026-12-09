# CIFAR-10 dataset provenance and licensing note

This project loads CIFAR-10 through `torchvision.datasets.CIFAR10`, which downloads the dataset from the official CIFAR-10 distribution source maintained by the University of Toronto:

- Dataset page: https://www.cs.toronto.edu/~kriz/cifar.html
- Original technical report: Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images* (2009).

The original distribution page provides dataset access and citation information, but an explicit, standard open-source dataset license was not identified in the source material reviewed for this project. Third-party mirrors and software-loader licenses should not be treated as a license grant for the underlying image data.

Accordingly, this repository does not redistribute the CIFAR-10 image archive. The dataset is downloaded by torchvision at runtime. Users should review the current terms and attribution instructions on the original dataset page before any redistribution or use beyond this academic experiment. This note is a provenance disclosure, not legal advice or a claim that the dataset is public domain.
