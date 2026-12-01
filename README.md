# Can AI Be Less Confident When Wrong?

**Smruti Anwesha · Manikanta Reddy Ambati · Saaivignesh Sivakumar**

A controlled CIFAR-10 study of three training objectives for a compact AlexNet-inspired image classifier: cross-entropy, label smoothing, and Max Suppression (MaxSup).

## Research question

Can MaxSup reduce confidence on incorrect predictions while preserving classification accuracy? Our project hypothesis was that MaxSup would produce lower average confidence on its errors than both comparators, with accuracy no more than one percentage point below cross-entropy.

[AlexNet](https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) provides the convolutional classifier baseline. [MaxSup](https://proceedings.nips.cc/paper_files/paper/2025/hash/ec0707dee9db289906dfc38bd673415f-Abstract-Conference.html) motivates a change to its training objective, using label smoothing as the intermediate comparison. The architecture and evaluation protocol remain fixed across objectives.

## Completed pilot

The saved [Colab notebook](https://colab.research.google.com/drive/1k68tkPylJEJL1c5vVVt-rO8UThYXlDHg?usp=sharing) documents a five-epoch, one-seed pilot with 5,000 training images, 1,000 validation images, and the official 10,000-image CIFAR-10 test set.

| Objective | Test accuracy | Mean confidence on errors | ECE | NLL |
|---|---:|---:|---:|---:|
| Cross-entropy | 10.0% | 10.2500% | 0.002502 | 2.302389 |
| Label smoothing | 10.0% | 10.2375% | 0.002377 | 2.302421 |
| MaxSup | 11.2% | 10.0198% | 0.011801 | 2.302312 |

MaxSup met the pilot's descriptive hypothesis criterion, including on the 7,886 images misclassified by all three models. However, every model performed near the 10% chance level, and MaxSup had the highest calibration error. The pilot therefore does not establish a useful classifier or a general reliability improvement. See [RESULTS.md](RESULTS.md) for the full interpretation and limitations. The planned 20-epoch, three-seed comparison is not reported as completed work.

## Implementation

- `src/experiment.py` defines the compact five-convolution-layer model, objectives, seeded splits, training loop, checkpoint selection, and test metrics.
- `src/analyze.py` aggregates complete run sets and produces comparison, calibration, and learning-curve figures.
- `src/build_deliverables.py` can generate draft PDFs from measured output files.
- `project_links.json` stores the author, Colab, and repository links.

PyTorch and torchvision provide neural-network operations, optimization, transforms, and CIFAR-10 access. NumPy and Matplotlib support analysis; ReportLab supports PDF generation. The project code adapts the cited ideas for a smaller model and budget. No pretrained weights are used.

## Reproduce the pilot

Use Python 3.10 or newer. A GPU is recommended; internet access is needed to download CIFAR-10.

```bash
python -m pip install -r requirements.txt
python src/experiment.py --smoke
python src/experiment.py --epochs 5 --seeds 0 --train-size 5000 --val-size 1000 --out results_pilot
python src/analyze.py --results results_pilot
```

The smoke check uses synthetic tensors. The experiment script saves configurations, split indices, per-run metrics, selected weights, predictions, and learning curves. Checkpoints are selected by validation negative log-likelihood; the test set is reserved for evaluation. Use a fresh output directory for each new experiment.

## Planned larger comparison

```bash
python src/experiment.py --epochs 20 --seeds 0 1 2 --out results_main
python src/analyze.py --results results_main
```

This protocol uses 45,000 training images, 5,000 validation images, and three seeds per objective. It was not completed in the saved notebook. The compact 32×32 network, fixed regularization coefficient (0.1), and limited pilot budget restrict comparison with the original papers.

## References

1. Krizhevsky, Sutskever, and Hinton. [*ImageNet Classification with Deep Convolutional Neural Networks*](https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html). NeurIPS, 2012.
2. Zhou et al. [*MaxSup: Overcoming Representation Collapse in Label Smoothing*](https://proceedings.nips.cc/paper_files/paper/2025/hash/ec0707dee9db289906dfc38bd673415f-Abstract-Conference.html). NeurIPS, 2025.
3. Szegedy et al. [*Rethinking the Inception Architecture for Computer Vision*](https://openaccess.thecvf.com/content_cvpr_2016/html/Szegedy_Rethinking_the_Inception_CVPR_2016_paper.html). CVPR, 2016. Supporting reference for label smoothing.
4. Krizhevsky. [*Learning Multiple Layers of Features from Tiny Images*](https://www.cs.toronto.edu/~kriz/cifar.html). 2009. CIFAR-10 dataset.
