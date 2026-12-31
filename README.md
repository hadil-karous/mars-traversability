# Mars terrain traversability from Curiosity images

This project builds a green / orange / red map that shows where a Mars rover can drive. It combines two sources:

- **Segmentation**: a neural network labels each pixel as soil, bedrock, sand or big rock ([AI4Mars](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars) classes).
- **Stereo 3D**: RAFT-Stereo turns Curiosity's left/right Navcam pairs into heights and slopes in metres.

The notebooks run on Kaggle, and their text and comments are in French.

**To run the project, follow the [step-by-step Kaggle guide](docs/KAGGLE_GUIDE.md).**

![Image, label, U-Net, height, U-Net corrected by height](figures/rule_examples.png)

*3D geometry notebook, left to right: image, AI4Mars label, U-Net prediction, height above ground, and U-Net corrected with the 15 cm height rule. Blue is bedrock, pink is big rock, yellow is sand and brown is soil.*

## Main result

A network often mistakes a big rock for bedrock, because both look alike in a photo. The 3D geometry notebook tests whether height can tell them apart, on 27 validation scenes chosen because they contain big rocks.

- On pixels the U-Net calls bedrock, height separates big rocks from bedrock with **AUC 0.793** (95% CI 0.730 to 0.858, 19 scenes containing both classes). The target set in advance was 0.75.
- The rule "predicted bedrock but more than 15 cm above the ground becomes big rock" changes the scores as follows:

| Network | Big rock IoU, before → after | Big rock recall, before → after | mIoU, before → after |
|---|---|---|---|
| U-Net | 67.4 → **71.1** | 69.7 → 75.0 | 81.1 → 82.1 |
| DeepLabV3+ | 61.7 → **67.2** | 63.6 → 70.7 | 80.2 → 81.7 |

The 15 cm threshold was compared on these same scenes, so this is a preview, not a final test score. These numbers come from the original run, with network weights that are not in this repo. A rerun with the new training notebook will give somewhat different values.

## How the notebooks connect

Run them in this order:

| Order | Notebook | Needs | Produces | GPU |
|---|---|---|---|---|
| 1 | [Exploration](notebooks/exploration_ai4mars.ipynb) | AI4Mars | `ai4mars_index.csv` | No |
| 2 | [Segmentation training](notebooks/entrainement_segmentation.ipynb) | AI4Mars, `ai4mars_index.csv` | `ai4mars_index_train.csv`, weights of the three networks | Yes |
| 3 | [Stereo validation](notebooks/validation_stereo.ipynb) | AI4Mars, internet | `stereo_pds.py`, `validation_50/` | Yes |
| 4 | [3D geometry](notebooks/geometrie_3d.ipynb) | AI4Mars, internet, files from 2 and 3 | `geo3d_resultats.zip` | Yes |
| 5 | [Traversability map](notebooks/carte_praticabilite.ipynb) | AI4Mars, `segformer_b2_best.pt`, `geo3d_resultats.zip` | `carte_v2_resultats.zip` | No |

```mermaid
flowchart TD
    D[(AI4Mars dataset)] --> E[Exploration]
    E -->|ai4mars_index.csv| T[Segmentation training]
    D --> T
    D --> V[Stereo validation]
    P[(NASA PDS archive<br/>stereo pairs + XYZ)] --> V
    P --> G[3D geometry]
    D --> G
    V -->|stereo_pds.py| G
    T -->|ai4mars_index_train.csv<br/>U-Net and DeepLabV3+ weights| G
    G -->|geo3d_resultats.zip| C[Traversability map]
    V -.->|error by distance,<br/>typed in by hand| C
    T -->|SegFormer weights| C
    C --> S[Maps, cartes.json, PNGs for a website]
```

## What each notebook does

### Exploration of AI4Mars

**Question: which dangers appear in the images, and which can be detected?**

It matches each label to its image, rover mask and 30 m mask, then measures how common each danger is. It also sorts images into easy, medium and difficult.

- There are 16,064 training labels and 322 test images. The test images are labelled at three agreement levels.
- Big rocks are rare: 0.92% of labelled pixels, present in 13.9% of training images.
- Bedrock is the most common class (49.8% of pixels), followed by soil (37.2%) and sand (12.0%).
- In usable training images, 15.5% have a sand patch covering at least a quarter of the labelled area, 18.8% have only smaller patches, and 51.6% are at least half bedrock.
- After resizing to 512 × 512, 30.6% of big rocks cover fewer than 64 pixels, so they are hard to learn.
- Labels cannot separate flat bedrock from fractured bedrock, or show slopes. That is why the project adds 3D.

### Segmentation training

**Question: how well can a network recognise soil, bedrock, sand and big rocks?**

It trains U-Net, DeepLabV3+ and SegFormer on 512 × 512 images. Training and validation images are separated by rover position, so near-identical views never appear on both sides. Images with big rocks are drawn more often, because that class is rare. The best epoch on validation is kept, and each network is then scored once on the test labels where at least three annotators agree.

The original training notebook was lost. This one was rewritten to match what the later notebooks load.

### Validation of the stereo pipeline

**Question: is RAFT-Stereo more accurate than the classic SGBM method, and is it stable?**

It is designed to pick 50 observations spread over the mission, rebuild each in 3D with both methods, filter unreliable points, and compare distances with NASA's XYZ products. Pass/fail criteria are fixed in advance. NASA's XYZ come from the same images, so this measures agreement with NASA, not independent accuracy.

It also writes `stereo_pds.py`, the module that the 3D geometry notebook reuses. A copy is in [`src/`](src/stereo_pds.py).

**It has no saved results yet.** See [Status](#status).

### Metric 3D geometry

**Question: can height separate a big rock from flat bedrock where the network gets it wrong?**

For each scene it computes the 3D points, aligns them with gravity, fits the local ground on a 10 cm grid, and derives height, slope and roughness. It then runs U-Net and DeepLabV3+ and tests the height rule.

- The hypothesis is confirmed (see [Main result](#main-result)).
- RAFT and NASA 3D agree: AUC 0.793 against 0.796, and a median rock height difference of 0.5 cm over 69 rocks.
- Height works well up to 10 m (AUC 0.83 at 0 to 5 m, 0.82 at 5 to 10 m) and drops to 0.65 at 10 to 15 m. The map therefore limits 3D to 10 m.

### Traversability map

**Question: where can the rover drive?**

It combines SegFormer's segmentation with the 3D from the previous notebook:

| Colour | Meaning within 10 m, where 3D exists |
|---|---|
| Red, avoid | Rock of 25 cm or more, or slope of 30° or more |
| Orange, difficult | Rock of 15 to 25 cm, slope of 20° or more, sand, or a predicted big rock that 3D does not confirm |
| Green, drivable | Everything else |
| Grey | Not evaluated (rover, or beyond 30 m) |

Pale colours mean the decision used the image alone. The notebook also compares two ways of outlining rocks: v1 marks only the tops, v2 the whole rock. Its notes keep v1 for correcting the segmentation and v2 for the map. The maps have not been evaluated, because AI4Mars has no traversability ground truth.

## How to run

Follow the [step-by-step Kaggle guide](docs/KAGGLE_GUIDE.md). It covers opening the notebooks, attaching the data, settings, what each notebook should print, and common errors.

## Status

| Notebook | State |
|---|---|
| Exploration | Rerun on Kaggle on 31 December 2026: it finished, saved an index of 17,030 rows, and gave the same numbers as above. The file here still has the older outputs, so the depth trial figure (section 7) is missing. |
| Segmentation training | New. Not yet trained on the real data. |
| Stereo validation | Fixed. Not yet rerun, so it shows no results. |
| 3D geometry | Saved results are real, from the original run. |
| Traversability map | No saved outputs. Its notes on v1 and v2 come from an earlier run. |

The full chain was tested from start to finish on small artificial scenes, only to check that the code runs and that files pass from one notebook to the next. The stereo validation was also run on two real scenes from NASA's server, where the download, alignment and SGBM steps worked. No test used a GPU or the real RAFT-Stereo weights, and none of the test numbers are in this repo.

The error by distance used in the map (`ERREUR_STEREO`) comes from an earlier stereo run. After rerunning the stereo validation, compare it with `erreur_par_distance.csv` and update it if needed.

## Structure

```
notebooks/   the five notebooks
docs/        the Kaggle guide
src/         stereo_pds.py, a copy of the module written by the stereo validation notebook
figures/     figures taken from the notebook outputs
```

Datasets, weights and results are not in Git. See `.gitignore`.

## Credits

- AI4Mars: Swan et al., *AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars*, CVPR Workshops 2021
- [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) (Princeton Vision & Learning Lab)
- Depth Anything V2, and segmentation-models-pytorch
- Navcam images and XYZ products: NASA/JPL, Planetary Data System
