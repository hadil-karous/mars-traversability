# Mars terrain traversability from Curiosity images

This project builds a green / orange / red map that shows where a Mars rover can drive. It combines two sources:

- **Segmentation**: a neural network labels each pixel as soil, bedrock, sand or big rock ([AI4Mars](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars) classes).
- **Stereo 3D**: RAFT-Stereo turns Curiosity's left/right Navcam pairs into heights and slopes in metres.

The notebooks were written for Kaggle, and their text and comments are in French.

![Image, label, U-Net, height, U-Net corrected by height](figures/06_rule_examples.png)

*Notebook 06, left to right: image, AI4Mars label, U-Net prediction, height above ground, and U-Net corrected with the 15 cm height rule. Blue is bedrock, pink is big rock, yellow is sand and brown is soil.*

## Main result

A network often mistakes a big rock for bedrock, because both look alike in a photo. Notebook 06 tests whether height can tell them apart, on 27 validation scenes chosen because they contain big rocks.

- On pixels the U-Net calls bedrock, height separates big rocks from bedrock with **AUC 0.793** (95% CI 0.730 to 0.858, 19 scenes containing both classes). The target set in advance was 0.75.
- The rule "predicted bedrock but more than 15 cm above the ground becomes big rock" changes the scores as follows:

| Network | Big rock IoU, before → after | Big rock recall, before → after | mIoU, before → after |
|---|---|---|---|
| U-Net | 67.4 → **71.1** | 69.7 → 75.0 | 81.1 → 82.1 |
| DeepLabV3+ | 61.7 → **67.2** | 63.6 → 70.7 | 80.2 → 81.7 |

The 15 cm threshold was compared on these same scenes, so this is a preview, not a final test score.

## How the notebooks connect

```mermaid
flowchart TD
    D[(AI4Mars dataset)] --> N1[01 Exploration]
    N1 -->|ai4mars_index.csv| T[Training notebook<br/>NOT IN THIS REPO]
    D --> T
    D --> N5[05 Stereo validation]
    P[(NASA PDS archive<br/>stereo pairs + XYZ)] --> N5
    P --> N6[06 3D geometry]
    D --> N6
    N5 -->|stereo_pds.py| N6
    T -->|ai4mars_index_train.csv<br/>unet_r34_best.pt<br/>deeplab_r34_best.pt| N6
    N6 -->|geo3d_resultats.zip| N7[07 Traversability map]
    N5 -.->|error by distance,<br/>typed in by hand| N7
    T -->|segformer_b2_best.pt| N7
    N7 --> S[Maps, cartes.json, PNGs for a website]
```

The link from 01 to the training notebook is inferred: `ai4mars_index_train.csv` uses the same columns plus `fold` and `sclk`.

| Notebook | Needs | Produces | GPU |
|---|---|---|---|
| [01 Exploration](notebooks/01_exploration_ai4mars.ipynb) | AI4Mars | `ai4mars_index.csv` | No |
| [05 Stereo validation](notebooks/05_validation_stereo.ipynb) | AI4Mars, internet | `stereo_pds.py`, `validation_50/` | T4 |
| [06 3D geometry](notebooks/06_geometrie_3d.ipynb) | AI4Mars, `stereo_pds.py`, `ai4mars_index_train.csv`, `unet_r34_best.pt`, optionally `deeplab_r34_best.pt`, internet | `geo3d_resultats.zip` | T4 |
| [07 Traversability map](notebooks/07_carte_praticabilite.ipynb) | `geo3d_resultats.zip`, `segformer_b2_best.pt`, optionally AI4Mars | `carte_v2_resultats.zip` | No |

## What each notebook does

### 01. Exploration of AI4Mars

**Question: which dangers appear in the images, and which can be detected?**

It matches each label to its image, rover mask and 30 m mask, then measures how common each danger is. It also sorts images into easy, medium and difficult.

- There are 16,064 training labels and 322 test images. The test images are labelled at three agreement levels.
- Big rocks are rare: 0.92% of labelled pixels, present in 13.9% of training images.
- Bedrock is the most common class (49.8% of pixels), followed by soil (37.2%) and sand (12.0%).
- After resizing to 512 × 512, 30.6% of big rocks cover fewer than 64 pixels, so they are hard to learn.
- Labels cannot separate flat bedrock from fractured bedrock, or show slopes. That is why the project adds 3D.

### 05. Validation of the stereo pipeline

**Question: is RAFT-Stereo more accurate than the classic SGBM method, and is it stable?**

It is designed to pick 50 observations spread over the mission, rebuild each in 3D with both methods, filter unreliable points, and compare distances with NASA's XYZ products. Pass/fail criteria are fixed in advance. NASA's XYZ come from the same images, so this measures agreement with NASA, not independent accuracy.

It also writes `stereo_pds.py`, the module that notebook 06 reuses. A copy is in [`src/`](src/stereo_pds.py).

**The saved run has no results.** See [Known issues](#known-issues).

### 06. Metric 3D geometry

**Question: can height separate a big rock from flat bedrock where the network gets it wrong?**

For each scene it computes the 3D points, aligns them with gravity, fits the local ground on a 10 cm grid, and derives height, slope and roughness. It then runs U-Net and DeepLabV3+ and tests the height rule.

- The hypothesis is confirmed (see [Main result](#main-result)).
- RAFT and NASA 3D agree: AUC 0.793 against 0.796, and a median rock height difference of 0.5 cm over 69 rocks.
- Height works well up to 10 m (AUC 0.83 at 0 to 5 m, 0.82 at 5 to 10 m) and drops to 0.65 at 10 to 15 m. Notebook 07 therefore limits 3D to 10 m.

### 07. Traversability map

**Question: where can the rover drive?**

It combines SegFormer's segmentation with the 3D from notebook 06:

| Colour | Meaning within 10 m, where 3D exists |
|---|---|
| Red, avoid | Rock of 25 cm or more, or slope of 30° or more |
| Orange, difficult | Rock of 15 to 25 cm, slope of 20° or more, sand, or a predicted big rock that 3D does not confirm |
| Green, drivable | Everything else |
| Grey | Not evaluated (rover, or beyond 30 m) |

Pale colours mean the decision used the image alone. The notebook also compares two ways of outlining rocks: v1 marks only the tops, v2 the whole rock. Its notes keep v1 for correcting the segmentation and v2 for the map. The maps have not been evaluated, because AI4Mars has no traversability ground truth.

## How to run

1. On Kaggle, create a notebook and choose **File → Import Notebook**.
2. Attach the inputs listed in the table above. Turn on internet, and choose GPU T4 for 05 and 06.
3. Run in order: 01, training, 05, 06, 07. Attach each notebook's output to the next one that needs it.

Notebooks 05 to 07 search `/kaggle/input` for their files, so dataset names do not matter. Notebook 01 has a fixed path in `BASE`.

## Known issues

- **The training notebook is missing.** Notebooks 06 and 07 cannot be rerun without its index and weights. The text also mentions a notebook 04, which is not here.
- **05 found no images.** The saved run reports 0 candidates and stops with `KeyError: 'split'`. The notebook's metadata lists no attached dataset.
- **05 looks like an older version.** Notebook 06 refers to a "05 v2" that also searches NASA's `DATA_V1` folder. All 27 scenes in 06 came from that folder, and this 05 never looks there. The stereo errors quoted in 06 and 07 therefore cannot be checked from this repo.
- **01 stopped before saving its index.** The depth trial failed on `r.cat`, which pandas reads as a special accessor. The code here is corrected to `r["cat"]`, but has not been rerun, so the old error is still displayed and the depth trial has no result yet.
- **07 has no saved outputs**, so its v1/v2 conclusion cannot be checked here.

## Structure

```
notebooks/   the four notebooks, in order
src/         stereo_pds.py, extracted from notebook 05
figures/     figures taken from the notebook outputs
```

Datasets, weights and results are not in Git. See `.gitignore`.

## Credits

- AI4Mars: Swan et al., *AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars*, CVPR Workshops 2021
- [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) (Princeton Vision & Learning Lab)
- Depth Anything V2, and segmentation-models-pytorch
- Navcam images and XYZ products: NASA/JPL, Planetary Data System
