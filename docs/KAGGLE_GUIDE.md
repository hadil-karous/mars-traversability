# Run the whole project on Kaggle, step by step

You run five notebooks, one after another. Each one saves files that a later one needs, so **the order matters**.

| Order | Notebook | Open in Kaggle | Accelerator | Internet | Add as input |
|---|---|---|---|---|---|
| 1 | Exploration | [open](https://kaggle.com/kernels/welcome?src=https://github.com/hadil-karous/mars-traversability/blob/main/notebooks/exploration_ai4mars.ipynb) | None | On | AI4Mars |
| 2 | Segmentation training | [open](https://kaggle.com/kernels/welcome?src=https://github.com/hadil-karous/mars-traversability/blob/main/notebooks/entrainement_segmentation.ipynb) | GPU T4 x2 | On | AI4Mars + output of 1 |
| 3 | Stereo validation | [open](https://kaggle.com/kernels/welcome?src=https://github.com/hadil-karous/mars-traversability/blob/main/notebooks/validation_stereo.ipynb) | GPU T4 x2 | On | AI4Mars |
| 4 | 3D geometry | [open](https://kaggle.com/kernels/welcome?src=https://github.com/hadil-karous/mars-traversability/blob/main/notebooks/geometrie_3d.ipynb) | GPU T4 x2 | On | AI4Mars + outputs of 2 and 3 |
| 5 | Traversability map | [open](https://kaggle.com/kernels/welcome?src=https://github.com/hadil-karous/mars-traversability/blob/main/notebooks/carte_praticabilite.ipynb) | None | On | AI4Mars + outputs of 2 and 4 |

Notebooks 2 and 3 do not depend on each other, so you can run them in either order.

## Before you start (once)

1. Sign in to [Kaggle](https://www.kaggle.com).
2. Verify your phone number in **Settings → Phone verification**. Without it, Kaggle blocks both the GPU and the internet.
3. Check your GPU quota. Kaggle gives about [30 GPU hours a week, with sessions of 12 hours at most](https://docs.ultralytics.com/integrations/kaggle). Training uses up to 10 of those hours.

**You do not need to upload the dataset.** It is already on Kaggle: [AI4MARS: Terrain-Aware Autonomous Driving on Mars](https://www.kaggle.com/datasets/yash92328/ai4mars-terrainaware-autonomous-driving-on-mars). You only attach it to each notebook. The NASA images download by themselves.

## The five actions you repeat for every notebook

**A. Open it.** Click its *open* link in the table. If the link does not work, download the `.ipynb` file from GitHub, then on Kaggle choose **Create → New Notebook → File → Import Notebook** and upload it.

**B. Attach the inputs.** In the right-hand panel click **Add Input**.
- For the dataset, search for `ai4mars terrainaware` and click **+** next to the one by `yash92328`.
- For the output of an earlier notebook, filter by your own notebooks, find it by name and click **+**. It only appears once that notebook has finished running (action D).

**C. Choose the settings.** In the same panel, under **Session options**, set **Accelerator** and **Internet** as in the table.

**D. Run it.** Click **Save Version**, choose **Save & Run All (Commit)**, then **Save**. It runs in the background, so you can close the page.

**Running the cells is not enough.** In the editor, results belong to a temporary *Draft Session*, and other notebooks cannot use its files. If the number next to **Save Version** is 0, nothing has been saved yet.

**E. Check it.** Open the notebook's page. When the version has finished, results are in the **Notebook** tab and files are in the **Output** tab.

Kaggle sometimes renames or moves these buttons, so yours may look slightly different.

## Notebook 1: Exploration

**What it does:** reads every label, counts how often each danger appears, shows examples and lists the usable images.

**Check that it worked:** the last line starts with `Index sauvegardé`, and Output contains `ai4mars_index.csv`. The original run gave 16,064 training labels and 0.92% big rock pixels, so you should see the same.

**What was fixed:** it crashed in section 7 (`r.cat`), before saving that file. It also finds the dataset's folder by itself now.

## Notebook 2: Segmentation training

**What it does:** teaches three networks to label soil, bedrock, sand and big rocks. It keeps 1/7 of the images for validation and separates them by rover position, so near-identical images never end up on both sides.

**Try it first (recommended):** open the notebook, change the `RAPIDE = ...` line in the first code cell to `RAPIDE = True`, and choose **Run All**. This checks your inputs and GPU on a few images. Then set it to `RAPIDE = False` and do action D. The quick run's scores mean nothing.

**Check that it worked:** Output contains:
- `ai4mars_index_train.csv`
- `unet_r34_best.pt`, `deeplab_r34_best.pt` and `segformer_b2_best.pt`
- `resultats_segmentation.csv`

**How to read the results:** look at `IoU gros rocher` first, because big rocks are the rarest and most dangerous class. IoU goes from 0 (nothing right) to 100 (perfect).

**What is new:** the original training notebook is lost, so this one was written from what the later notebooks expect. Its weights and scores will differ from the original's.

## Notebook 3: Stereo validation

**What it does:** picks 50 scenes, downloads the left and right photos from NASA, rebuilds each in 3D with two methods (SGBM and RAFT-Stereo), and compares the distances with NASA's own 3D. It also writes `stereo_pds.py`, which notebook 4 needs. The notebook estimates about one hour.

**Check that it worked:** near the top it prints thousands of `images gauches candidates`, not 0. At the end it prints answers Q1 to Q5. Output contains the folder `validation_50/`.

**How to read the results:** a lower `rmse` (error in metres) and `bad3` (share of large errors) are better. `Q1_raft_meilleur: true` means RAFT-Stereo clearly beats SGBM.

**What was fixed:**
- With no dataset attached, it printed 50 empty lines and crashed. It now tells you what to add.
- It only looked in NASA's `DATA` folder. It now also looks in `DATA_V1`, where all 27 scenes of the 3D geometry notebook were found.
- NASA's folder listing can hang for about a minute, so it now checks each file directly. The 3D geometry notebook has the same change.
- Its results file broke when scenes had different columns, for example training and test scenes.

## Notebook 4: 3D geometry

**What it does:** measures how high each point is above the ground, then tests whether height separates a big rock from flat bedrock where the network confuses them.

**Check that it worked:** it prints `CRITÈRE PRINCIPAL : AUC = ...`, and Output contains `geo3d_resultats.zip`.

**How to read the results:** AUC is 0.5 for pure chance and 1 for perfect separation. The target is 0.75. The original run gave 0.793. Yours will differ, because the networks and the validation images are new.

## Notebook 5: Traversability map

**What it does:** combines the segmentation and the 3D into the final map: green is drivable, orange is difficult, red is to avoid, grey is not evaluated.

**Check that it worked:** the maps appear in section 4, and Output contains `carte_v2_resultats.zip`, with the figures and the images for a website.

**Keep in mind:** nobody has marked the "true" drivable areas in these images, so the maps show what the method decides, not a measured accuracy.

## If something goes wrong

| Message | What to do |
|---|---|
| `Dataset AI4Mars introuvable` or `aucune image AI4Mars trouvée` | Attach the AI4Mars dataset (action B) |
| `ai4mars_index.csv introuvable` | Attach the output of notebook 1, once it has finished |
| `ai4mars_index_train.csv introuvable`, `unet_r34_best.pt introuvable` | Attach the output of notebook 2 |
| `stereo_pds.py introuvable` | Attach the output of notebook 3 |
| `Ni geo3d/scenes/*.npz ni geo3d_resultats.zip` | Attach the output of notebook 4 |
| `Active le GPU` | Set Accelerator to GPU T4 x2 (action C) |
| `aucune observation valide ... Internet` | Turn internet on. If it is on, NASA's server may be down, so try again later |
| `poids RAFT introuvables` | The automatic download failed. Download the Middlebury model from the link in the [RAFT-Stereo README](https://github.com/princeton-vl/RAFT-Stereo#readme), upload `raftstereo-middlebury.pth` with **Create → New Dataset**, and attach it to notebooks 3 and 4 |
| `CUDA out of memory` in notebook 2 | In `MODELES`, halve the last number of each line (16 → 8, 8 → 4) |

## Put your results on GitHub

For each finished notebook, open its Kaggle page and choose **⋮ → Download code**. Use the file to replace the one in `notebooks/` on GitHub, with the same name. Do not upload the `.pt` weights, because GitHub refuses files over 100 MB.
