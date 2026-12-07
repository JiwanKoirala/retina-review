# Retina Review

[Open the live Retina Review demo](https://jiwankoirala.github.io/retina-review/)

Can a small CNN make fewer mistakes on the images it labels automatically by sending low-score images for review? On the official OCTMNIST test set, the answer was yes for this model. Accuracy rose from **71.90% across all images to 77.57% on accepted images**, while **153 of 1,000 images** were deferred.

![Retina Review showing the validation threshold, test metrics, and three labeled OCTMNIST examples](docs/showcase.png)

## Try the demo

Open `docs/index.html` in a browser. Start at the validation-selected threshold and compare a correct automatic label, an incorrect automatic label, and a deferred example. Use the arrows to see other test images in each group. Move the exploratory slider to **Predict all**, then **Defer all**, and reset it to return to the reported policy. Class coverage changes along with the overall metrics. Everything runs offline from the bundled test scores and image atlas.

## Held-out test results

| Metric | Always predict | Defer below threshold |
| --- | ---: | ---: |
| Coverage | 100.00% | 84.70% |
| Accuracy on accepted images | 71.90% (719/1,000) | 77.57% (657/847) |
| Incorrect automatic labels | 281 | 190 |
| Deferred images | 0 | 153 |
| Of those, top prediction was incorrect | 0 | 91 |
| Of those, top prediction was correct | 0 | 62 |

The always-predict baseline had **0.6831 macro F1**, giving each of the four classes equal weight. The frozen policy improved accepted accuracy by **5.67 percentage points**. It caught 91 of the original mistakes and also sent 62 images for review that the model would have labeled correctly. Accepted accuracy measures only the images the model keeps. A higher score on that smaller group comes with more work for whoever reviews the deferred images.

| Dataset label | Accepted | Test coverage |
| --- | ---: | ---: |
| Choroidal neovascularization (CNV) | 244/250 | 97.6% |
| Diabetic macular edema (DME) | 214/250 | 85.6% |
| Drusen | 165/250 | 66.0% |
| Normal | 224/250 | 89.6% |

The policy deferred 34.0% of Drusen images and just 2.4% of CNV images. The overall coverage hides that uneven review burden.

## Model and threshold

The 11,884-parameter CNN starts with random weights. Three convolutional layers slide small filters across each 28 × 28 grayscale image, learning patterns that help distinguish the four labels. The first two blocks shrink the feature maps with max pooling. The last block averages features into a 3 × 3 grid, preserving rough position. A linear layer turns that grid into four class scores. The highest softmax output is the score used for deferral.

The training script draws 16,000 of the 97,477 official training images uniformly without replacement using seed 42. It trains on CPU for 10 epochs and picks the earliest checkpoint with the highest accuracy on the full 10,832-image validation split. Epoch 10 won at **87.10%**. To choose the threshold, the script sorts that checkpoint's validation scores from highest to lowest and takes the score of the 9,749th image, accepting scores at or above it. The saved cutoff was **0.58637309**, with **9,749/10,832 accepted (90.00%)** on validation. It freezes the weights and cutoff before opening the official test split. The slider is for exploring the test scores after evaluation.

## Run on macOS

Use Python 3.11 or newer and run these commands from the project directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --verify
open docs/index.html
```

Verification checks the OCTMNIST archive checksum, reruns inference with `retina_cnn.pt`, compares the validation policy and test results, and checks the bundled test images. The first run downloads the official archive (54.9 MB). Use `--data /path/to/octmnist.npz` with an existing copy.

Run `python train.py` to train from scratch and regenerate the weights and browser data. The bundled run used CPU PyTorch 2.15.0 on Apple silicon. Floating-point scores can vary slightly by version and platform, especially near the cutoff.

To deploy a fork on GitHub Pages, use **Settings → Pages → Deploy from a branch** and choose your default branch and **/docs**. [GitHub Pages documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

## Limits and data credits

These results describe one checkpoint on a low-resolution benchmark. Softmax scores are uncalibrated, and coverage can shift when the image population changes. The experiment measures which predictions a threshold withholds. It does not measure reviewer accuracy, review time, or clinical performance.

OCTMNIST is part of MedMNIST by Yang et al. and derives from the OCT dataset by Daniel Kermany, Kang Zhang, and Michael Goldbaum. The source images were cropped and resized by MedMNIST. This project packs the resulting test images into a PNG atlas and enlarges them for display. Test IDs are zero-based indices into the official split. The bundled images are attributed under CC BY 4.0 for this educational benchmark. [OCTMNIST archive](https://doi.org/10.5281/zenodo.10519652) · [MedMNIST paper](https://doi.org/10.1038/s41597-022-01721-8) · [Source dataset](https://doi.org/10.17632/rscbjbr9sj.3) · [Kermany et al. paper](https://doi.org/10.1016/j.cell.2018.02.010) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
