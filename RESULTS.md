# Completed pilot results

These values come from the saved outputs in the [Colab notebook](https://colab.research.google.com/drive/1k68tkPylJEJL1c5vVVt-rO8UThYXlDHg?usp=sharing), not from a run in this repository package. The pilot used 5,000 training images, 1,000 validation images, the official 10,000-image CIFAR-10 test set, five epochs, and one seed (0).

| Objective | Test accuracy | Confidence on wrong predictions | ECE | NLL | Training and validation time |
|---|---:|---:|---:|---:|---:|
| Cross-entropy | 10.00% | 10.2500% | 0.002502 | 2.302389 | 60.04 s |
| Label smoothing | 10.00% | 10.2375% | 0.002377 | 2.302421 | 60.76 s |
| MaxSup | 11.20% | 10.0198% | 0.011801 | 2.302312 | 61.57 s |

MaxSup met the project's descriptive wrong-confidence and accuracy criterion. The ordering of wrong-prediction confidence also held on the 7,886 test images misclassified by all three methods. However, every accuracy is near the 10% chance level, all NLL values are near log(10), and MaxSup had the highest ECE. This pilot does not show a useful or generally more reliable classifier. The planned 20-epoch, three-seed comparison has not been completed in the saved notebook.

The saved notebook displays outputs but a fresh Colab runtime has no result files until the training cells are rerun. To reproduce these values, run the pilot commands in the README in a fresh environment. Do not use the test set to tune settings.
