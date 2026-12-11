# Training the CHROMAS network on the lab's squid skin

CHROMAS can segment chromatophores with a neural network instead of a lookup table. The network that comes with it,
`sepia_2classes_fcn_resnet50.pth`, was trained on cuttlefish. This guide shows how to check it on the lab's own squid
videos and, if it falls short, fine-tune it on frames you paint by hand.

**Do this only if it is needed.** On isolated skin with dark chromatophores on a light background the
lookup method already works well. Training pays off when lookup fails: live animals,
uneven or changing light, chromatophores of several colours, or a lot of debris. Step 5 tells you whether it was worth it.

What you need:

| | |
|---|---|
| Time | about a day of painting for 20-30 frames (less when you correct drafts, step 2); training from an hour on a GPU to much longer on a CPU |
| Software | this project's environment (steps 1-3), the CHROMAS environment `gillylab_chromas\.venv` (steps 4-5), and an image editor with layers (GIMP is free) |
| Hardware | the CHROMAS paper says training needs an NVIDIA GPU. It can start on a CPU after the patch below, but no CPU training run has been timed on this laptop; for real work use a GPU machine (for example a cloud GPU instance). See "CPU or GPU: which PyTorch" below |
| CHROMAS patch | run `gillylab_chromas\.venv\Scripts\python gillylab_chromas\extras\apply_patches.py` once. Without it, `chromas train` stops at once with the installed PyTorch (see "Known problems") |

How CHROMAS trains (read from its code, version 0.1.1): it reads pairs of PNG images and masks, cuts them into
512 x 512 windows overlapping by half, drops windows without any chromatophore, keeps 10 % of the windows for
validation, and trains an FCN ResNet-50 with random shifts, rotations, colour and brightness changes, perspective
distortion and flips. It saves the weights with the lowest validation loss. The binary cuttlefish model's own training
set in `Chromas2025.zip` is only 8 image/mask pairs, so a few dozen squid frames are a reasonable start.

---

## Two ways to do it: the Training tab or the command line

Everything in this guide can be done with buttons in the dashboard's **7 Training** tab, or with the commands in
steps 1-5 below. They do the same things and write the same files, so you can mix them: export frames in the tab and
train on a GPU machine from the command line, for example. The command-line steps stay the reference, and they are what
you use on a computer without the dashboard.

### The Training tab

Start the dashboard (`scripts\windows\chromatophore_dashboard.bat`) and open **7 Training**. The page shows where
everything goes, then five numbered sections and a Setup section. Each button runs one job; its output appears in the
box at the bottom, and only one job runs at a time (**Stop** ends it). The switch **Working on: Training set / Test
set** at the top says which set sections 1 to 3 work on.

Where things go (shown at the top of the tab with this computer's folders):

```
C:\Users\<you>\gillylab_chromas\data\<video>.mp4         the video: only read, never copied or changed
  -> 1  training\squid\train\images\<video>_f00100.png   frames you save (frame 100 of the video)
  -> 2  training\squid\train\painted\<same name>.png     your paint (red); pictures for Paint in edit\<name>.png
  -> 3  training\squid\train\masks\<same name>.png       masks: 0 = background, 1 = chromatophore (look black)
  -> 4  gillylab_chromas\training_runs\<model name>\     the trained model (rf_segmentation_model_wrapper.pkl or .pth)
  -> 5  scores, then the model is used in Run CHROMAS
```

| Section | What you do and see | Same as |
|---|---|---|
| **1. Get frames from a video** | Pick a video from the CHROMAS data folder, `gillylab_chromas\data\` (the box's title shows the folder; only the file names are listed), then *Spread over the video* (how many) or *At these seconds*. Or pick one frame yourself: drag the **Frame** slider under them (or step with ◀ 1 / 1 ▶) until the moment you want is shown, then **Add this frame to the set**; the note under the slider says when that frame is already in the set. The tab shows the video's size, frame rate and length and which frames the choice gives, with an example file name. **Show these frames** shows them as pictures first; **Save these frames** saves them in `images\`. *Frames in this set* shows every frame of the set as a picture, with its paint in red and whether it has a mask; **Look** opens it in section 2. Frames you do not need: tick **remove** under them and press **Remove the ticked frames** twice (the first press only asks); it deletes the frame with its paint, mask and Paint picture, never the video. | `chromas_training.py frames` |
| **2. Paint the chromatophores** | **Make drafts**: a lookup table's guess, as red paint, for every frame that has none yet, with the **Edge fit** (every chromatophore's rim out to the halfway point between the skin around it and its inside colour, and holes inside chromatophores filled; the table's own edge point, else 50%). Still correct each draft: erase the electrode and halos, fill chromatophores the colours missed, since the model learns exactly what you paint. Choose a frame (or ◀ ▶) to see three pictures side by side: the **Frame**, its **Paint** in red, and its **Mask** (white = chromatophore). **Open this frame in Paint** opens it in Microsoft Paint ready to correct (see below); **Bring the paint back from Paint** copies what you saved into `painted\`. *Painting rules for this set* is a note saved with the set as `PAINTING_RULES.md`. | `chromas_training.py draft`, step 2 |
| **3. Make the masks** | Brings back any paint saved in Paint, converts the paint to masks and checks the pairs; it ends with *Ready for chromas train*. Do it for both sets. | `chromas_training.py masks` and `check` |
| **4. Train** | **Random forest** (no GPU needed): **Make crops**; *Which squares are cropped* shows each training frame with the squares drawn on it (orange = automatic, green = chosen by you: **click on the frame** to place a square, **Undo last square**, **Back to automatic**), and *The crops made* shows the crops as pictures. Then **Train random forest**, *Quick* (one forest of *Trees* trees, at most *Depth* deep; default 32 and 32: minutes) or *Search the best settings* (`chromas train -m rf`: hours). A progress bar, the step it is on and **Stop training** show while it trains. **Neural network** (folded away): *Start from* (the supplied network, a network you trained, or ImageNet only), *Passes* (`-e`), *Validate every* (`-v`), *Run name*, the same command to copy to a GPU machine, and *Results of a run* (`metrics_plot.png`, `predictions.png`). | `chromas_training.py crops`, `rf_quick_train.py` or `chromas train -m rf`; step 4 |
| **5. Score and use** | Scores any lookup table, random forests and networks on the test set: mean Dice, IoU, precision, recall, chromatophores found and extra regions per method, also saved as `scores_<date>_<time>.csv` in the test set's folder. **Use it in Run CHROMAS** chooses *neuralnet* (`.pth`) or *randomforest* (`.pkl`) in the Datasets tab and puts the model in its *Model file* box. | step 5, "Using the trained network" |
| **Setup** | Checks this computer (CHROMAS installed, the training patch, the supplied network, an NVIDIA GPU or CPU only; **Check again**), and chooses or creates the training and test sets: folders `training\<group>\<name>`, default `squid/train` and `squid/test`. | "What you need", step 1 |

**Correcting the paint in Microsoft Paint from the tab.** Paint comes with Windows and has no layers, so the tab gives
it one flat picture per frame: the frame with the current paint shown as a **red checkerboard** (every other pixel red),
so you can still see the chromatophore under it.

1. Choose the frame in section 2 and press **Open this frame in Paint**. The tab writes `edit\<name>.png` in the set's
   folder and opens it in Paint.
2. **Remove paint** that is not a chromatophore (the probe, smudges, debris, shadows): rub it out with the **Eraser**.
   Painting over the checkerboard with any colour other than red removes it too.
3. **Add a chromatophore the draft missed**: choose **red** in Paint's colours and fill it with the **Pencil** or a
   **Brush**. Any strong red works, Paint's own red included. Zoom with Ctrl + mouse wheel; **Ctrl+Z** undoes a stroke.
4. Save with **Ctrl+S**: same name, PNG. Not JPEG, which changes the colours.
5. Press **Bring the paint back from Paint**. The *Paint* picture changes to what you painted (solid red), and counts
   like *5 of 5 drafts edited* go up. Section 3 also brings paint back before making masks, so a forgotten press does no
   harm.

How it is read back: a checkerboard pixel that is no longer red means you painted over it, so that spot is removed;
every red pixel counts as paint. The frame's own colours are toned down where they could pass for red, so the picture
itself is never read as paint. Opening a frame again shows your corrections as the checkerboard. Any editor that saves
PNG works the same way on `edit\<name>.png`, and paint made elsewhere (GIMP, Fiji) still works when saved as
`painted\<same name>.png`, red on transparent, the same size as the frame.

What the tab does for you, compared with the command line:

* the network run always passes `-c 2` (two classes), creates the output folder `training_runs\<run name>\` before the
  run, and refuses a run name that is already used, so a run is never overwritten;
* it starts `chromas train` with Matplotlib set to draw off screen (`MPLBACKEND=Agg`), so the two preview windows should
  not open and wait (not yet confirmed on a real run on this laptop; see "Known problems");
* models go where `chromas train` puts them, `gillylab_chromas\training_runs\<name>\`; CHROMAS itself is not changed.

Keep the page open while a job runs. A network run that is stopped saves no network (CHROMAS writes it at the end).

### Example 1: fine-tune the network for the FASTEC recordings

1. **Setup**: check that the training patch and the supplied network show a tick. "No NVIDIA GPU" means the network
   will train on the CPU: fine for a first try with few passes, slow for real work (see example 4). Leave the sets
   `squid/train` and `squid/test`, or type `fastec/train` in *New set (group/name)* and press **Create**, then
   `fastec/test` with the switch on *Test set*, and **Create** again.
2. **1. Get frames**, switch on *Training set*: video `FASTEC-IL5-714_2024-07-10_000029_h264.mp4`, *Spread over
   the video*, 8 frames. **Show these frames** to look at them, then **Save these frames**. They appear under *Frames in
   this set*, for example `frame 450 - not painted yet`. Do the same for two or three other videos.
3. Switch to *Test set* and save 2 frames from a video **not** used for training, for example *At these seconds*
   `1.5 4`.
4. **2. Paint**, for each set: lookup table `FASTEC-IL5-714_2024-07-10_000029_h264_colorchromas.lookup_table.npz` (one
   the colour picker saved), **Make drafts**. The gallery and the *Paint* picture now show the drafts in red. Write the
   rules under *Painting rules for this set*, for example *"Every chromatophore, small ones too, as large as its pigment
   in this frame. Partly hidden: the visible part. Out of focus: leave out. The electrode, debris, bubbles: never."*,
   and **Save the rules**. Then, frame by frame (◀ ▶): **Open this frame in Paint**, erase what is not a
   chromatophore and add missed ones in red, Ctrl+S, **Bring the paint back from Paint**. The counts at the top show, for example, *8 paint layers (8 of 8
   drafts edited since they were made)* when all are done.
5. **3. Make the masks**, for the training set, then for the test set. Both should end with *Ready for chromas train*,
   and the *Mask* picture of each frame shows the chromatophores in white.
6. **4. Train**, *Neural network*: *Start from* `supplied: sepia_2classes_fcn_resnet50.pth`, *Passes* 50, *Validate
   every* 5, *Run name* `fastec_v1`, **Train the network**. When it finishes, choose `fastec_v1` in *Results of a run*
   and look at `metrics_plot.png`: validation should improve and then level off.
7. **5. Score**: lookup table `FASTEC-..._colorchromas.lookup_table.npz`, networks `supplied: ...` and
   `trained: fastec_v1/fcn_resnet50_50_best_model.pth`, **Score on the test set**.
8. If the trained network wins (example 3), choose `network: fastec_v1/...` under *Use it*, **Use it in Run CHROMAS**,
   then run CHROMAS on a video in the Datasets tab and check its overlay video.

### Example 2: a random forest instead (no GPU)

Sections 1 to 3 as in example 1, then **4. Train**, random forest:

1. *Crop size* 512, *Crops per frame* 1. Under *Which squares are cropped*, look at each frame: the orange square is
   where the masks hold the most chromatophores. To include the probe, debris or plain skin as well, click there on
   the frame (green squares; each click adds one). **Make crops** (into `training\fastec\train_crops\`); *The crops
   made* shows what the forest will learn from.
2. *Train on* Crops, *Model name* `rf_fastec_v1`, **Quick**, *Trees* 32, *Depth* 32, **Train random forest**. A few
   minutes; the bar shows the step it is on.
3. Score it in section 5 under *Random forests*, next to lookup and the networks, and use it with **Use it in Run
   CHROMAS** (it sets *randomforest*).

**Quick or Search the best settings.** *Search the best settings* runs `chromas train -m rf`: it tries 144 settings 3
times each (432 fits) on every pixel and keeps the best, usually 200 trees up to 25 deep. On this laptop that took
about 4 h 20 min for 5 crops of 512 x 512, and the forest it made segmented a 598-frame video at 10-20 s per frame
(about 2.5-3 hours). *Quick* trains one forest of 32 trees, 32 deep (CHROMAS's own setting when it does not search) in
minutes, segments several times faster, and is the place to start: with few frames, more painted frames improve a
forest far more than the search does. Both write the same kind of model file, `training_runs\<name>\
rf_segmentation_model_wrapper.pkl`, used by Run CHROMAS and the scores in the same way.

**Specks.** CHROMAS sets the smallest scale the forest looks at from the thinnest painted region in the masks. A
1-pixel speck of paint (or a 1-pixel hole) makes it 0; the training then prints `sigma_min=0.00`, part of each pixel's
description is invalid (the log fills with "divide by zero encountered in log2"), duplicate pixels are not removed and
training takes far longer. So painted specks and holes under 4 pixels are left out of the crop masks (**Make crops**)
and of the masks *Quick* trains on, and *Quick* never uses a scale under 0.5 pixel. The set's own masks are not
changed. *Search the best settings* on *Full frames* uses the masks as they are: avoid it, or clean specks in Paint.

**Small chromatophores: CHROMAS's clean-up and the squid modification.** After the forest has labelled a frame,
CHROMAS cleans the result: it shrinks every region by 1 pixel twice, grows it back twice and fills small gaps
(binary erosion, erosion, dilation, dilation, closing). This removes noise, but it also erases every region narrower
than about 5 pixels, and relaxed Humboldt squid chromatophores are often only 3-6 pixels across: on the painted
training frames it removed 252 of 509 regions (median 12 px), even with a perfect forest. The lookup method and the
network have no such step.

So Run CHROMAS (Datasets tab) offers two random-forest methods:

| Method | What it is |
|---|---|
| *randomforest (CHROMAS clean-up)* | CHROMAS as it is: `chromas run --method randomforest`. |
| *randomforest, keep small chromatophores (squid modification)* | **A modification made in this project, not part of CHROMAS.** The same `chromas run`, started through `rf_keep_small.py` in the CHROMAS Python, which replaces only the clean-up after the forest: regions under 4 pixels are removed and holes under 20 pixels filled. CHROMAS's files are not changed. |

A dataset made with the modification records it: in the dataset itself (attribute `segmentation_postprocess` of the
`.zarr`), as method `randomforest-keep-small` in the Datasets table, in `run_info.json` and in the
`segmentation_postprocess` row of a shared dataset's `dataset_info.csv`. Do not compare datasets segmented with
different methods (lookup, the CHROMAS clean-up, the modification) with each other: their areas differ. In section 5,
each forest is scored twice, once with each clean-up, so you can see what the modification changes on your test
frames (on two TS frames with `rf_v1_mix` it raised the chromatophores found from about half to 89-95 % of lookup's,
with no loss of precision). **Use it in Run CHROMAS** chooses the modification for a forest unless the CHROMAS
clean-up is already chosen. From the command line:

```
C:\Users\<you>\gillylab_chromas\.venv\Scripts\python rf_keep_small.py run <video> --output-name <out>.zarr --method randomforest --weights <forest>.pkl
```

From the command line, *Quick* is (in the squid project folder, with the CHROMAS Python):

```
C:\Users\<you>\gillylab_chromas\.venv\Scripts\python rf_quick_train.py training\squid\train_crops C:\Users\<you>\gillylab_chromas\training_runs\rf_quick_v1 --trees 32 --depth 32
```

### Example 3: reading the scores

Section 5 shows one row per method, for example (made-up numbers, to show how to read it):

| method | Dice | IoU | precision | recall | found | extra |
|---|---|---|---|---|---|---|
| lookup (FASTEC-..._colorchromas.lookup_table.npz) | 0.71 | 0.55 | 0.63 | 0.82 | 118 of 124 | 41 |
| network (sepia_2classes_fcn_resnet50.pth) | 0.64 | 0.47 | 0.70 | 0.59 | 97 of 124 | 12 |
| network (fcn_resnet50_50_best_model.pth) | 0.83 | 0.71 | 0.85 | 0.81 | 120 of 124 | 9 |

Here lookup finds most chromatophores but marks a lot that is not one (low precision, 41 extra regions: probably the
electrode and debris); the supplied cuttlefish network misses many (low recall); the fine-tuned network has a clearly
higher Dice, far fewer extra regions and finds at least as many, so by the rule in step 5 it is worth using. If the
trained row were no better than lookup, keep lookup.

### Example 4: train on a GPU machine, use the result here

1. Do sections 1 to 3 in the tab, then copy the training set folder (for example `training\fastec\train\`) to the GPU
   machine, which needs the same CHROMAS install with the training patch and `model_weights\`.
2. Under **4. Train**, *Neural network*, the line *On a GPU machine instead* shows the command for the settings you
   chose. On the GPU machine, change its paths to that machine's folders, create the output folder, and run it (the
   same command as step 4 below).
3. Copy the whole run folder back into `gillylab_chromas\training_runs\` on this laptop (it must hold
   `fcn_resnet50_<passes>_best_model.pth`). Press **Refresh lists**: it appears in *Results of a run*, *Start from*,
   and section 5 like a run made here.

---

## The command line

Steps 1 to 5 below are the same work done from a terminal.


## Step 1. Choose and export frames

Choose frames that cover what the network will meet:

* several animals or preparations, and several videos;
* chromatophores both relaxed and expanded (before, during and after a stimulus);
* the difficult parts: the electrode, debris, bubbles, iridescent patches, blur, bright and dark lighting;
* the same magnification as the videos you will analyse (CHROMAS wants at least about 10 pixels across a fully
  expanded chromatophore).

**Keep two sets apart from the start**: about 80 % of the frames for training and 20 % for testing, preferably from
different videos. The test frames are never shown to the network; they are what step 5 scores against. (CHROMAS's own
10 % validation comes from the same frames as the training, so it says little about new videos.)

Export the frames with this project's environment:

```
python chromas_training.py frames <your video> training\squid\train --times 0 3 4 10
python chromas_training.py frames <another video> training\squid\train --n 8
python chromas_training.py frames <a third video> training\squid\test --n 5
```

`--n` spreads the frames evenly over the video; `--times` takes them at the given seconds. Frames go to
`<folder>\images\` as `<video>_f<frame number>.png`. Frames must be at least 512 pixels on each side.

---

## Step 2. Paint the chromatophores

For each image you make a **paint layer**: chromatophores painted, everything else transparent. Save it under the
same file name in `<folder>\painted\`.

**Start from a draft (recommended).** Painting hundreds of chromatophores from nothing is slow; correcting a draft is
quick. A lookup table made for your video (the dashboard's colour picker saves one in the CHROMAS `output` folder as `<name>.lookup_table.npz`) gives drafts:

```
python chromas_training.py draft training\squid\train --lookup <your lookup_table.npz>
python chromas_training.py draft training\squid\test  --lookup <your lookup_table.npz>
```

This writes a red draft layer for each image into `painted\`. For other videos, make a lookup table for them first
(a CHROMAS lookup run saves `lookup_table.npz` next to its dataset), or paint from nothing.

**Painting in GIMP:**

1. Open the image (`images\<name>.png`).
2. *File > Open as Layers* and choose `painted\<name>.png` (the draft). Without a draft: *Layer > New Layer*, fill
   with *Transparency*.
3. Select the paint layer. Use the **Pencil** tool (N), not the brush: it has hard edges, so a pixel is either painted
   or not. Any colour; red is easiest to see. For removing paint use the **Eraser** with *Hard edge* ticked.
4. Zoom to 200-400 % and work across the image:
   * paint every chromatophore completely, as large as its pigment is in this frame, small ones too;
   * erase paint from the electrode, debris, bubbles, shadows and anything else that is not a chromatophore;
   * where two expanded chromatophores touch, paint both; CHROMAS separates them later by their territories.
5. Hide the image layer (eye icon) so only the paint layer is visible.
6. *File > Export As...*, `painted\<same name>.png`, overwrite the draft. (GIMP exports what is visible.)

Fiji / ImageJ works too: paint on a new image of the same size and save it as PNG under the same name.

Be consistent: the network learns exactly what you paint. Decide once whether partly hidden or out-of-focus
chromatophores count, write it down, and apply it everywhere. If more than one person paints, have both paint the
same two frames and compare (step 5's scores between the two show how consistent you are).

---

## Step 3. Convert and check

```
python chromas_training.py masks training\squid\train
python chromas_training.py check training\squid\train
python chromas_training.py masks training\squid\test
python chromas_training.py check training\squid\test
```

`masks` turns each paint layer into the mask format CHROMAS trains on: a single-channel PNG in `masks\` where
**0 = background and 1 = chromatophore**. These masks look completely black in an image viewer; that is correct.
`check` confirms that every image has a mask of the same size, at least 512 pixels on a side, with only 0 and 1, and
prints how much of each frame is chromatophore. It ends with *Ready for chromas train*.

(CHROMAS also has `chromas unify-training-data`, an interactive tool that turns colour-painted masks into this format.
`chromas_training.py masks` does the same for the paint-layer method above, without the clicking.)

---

## Step 4. Fine-tune the network

In the CHROMAS environment, starting from the supplied cuttlefish model:

```
cd <chromas folder>
.venv\Scripts\activate
mkdir training_runs\squid_v1
chromas train <squid folder>\training\squid\train ^
    -m fcn_resnet50 -c 2 --weights model_weights\sepia_2classes_fcn_resnet50.pth ^
    -e 50 -v 5 -o training_runs\squid_v1
```

| Option | Meaning |
|---|---|
| `-m fcn_resnet50` | the architecture of the supplied model |
| `-c 2` | **two classes, background and chromatophore. Required**: the default is 4, which does not fit the supplied model |
| `--weights ...` | start from the supplied model (fine-tuning). Leave it out to train from ImageNet weights only, which needs far more frames |
| `-e 50` | number of passes over the training windows (the CHROMAS default is 100) |
| `-v 5` | validate every 5 passes |
| `-o ...` | output folder; **it must exist already** |

At the start it shows two windows (one mask, one image); **close them** and training continues. The first run
downloads the ImageNet starting weights (about 135 MB) once. It prints the number of training and validation windows,
then the loss and scores as it goes.

The results in `training_runs\squid_v1\`:

* `fcn_resnet50_50_best_model.pth`: the trained network (the passes with the lowest validation loss);
* `metrics_plot.png`: loss, accuracy, IoU and Dice for training and validation over the passes. Validation should
  improve and then level off; if training keeps improving while validation gets worse, the network is memorising:
  use fewer passes or more frames;
* `predictions.png`: some validation windows with the hand mask and the prediction.

The learning rate is fixed in CHROMAS's code (0.001, lowered automatically when progress stalls). For fine-tuning a
lower rate is often better; if results are unstable, that is a change to make in its code.

---

## Step 5. Score lookup against the network on the test frames

In the CHROMAS environment, with the test folder from step 1:

```
.venv\Scripts\python <squid folder>\chromas_score_segmentation.py ^
    <squid folder>\training\squid\test ^
    --lookup <your lookup_table.npz> ^
    --weights model_weights\sepia_2classes_fcn_resnet50.pth training_runs\squid_v1\fcn_resnet50_50_best_model.pth ^
    --out training_runs\squid_v1\test_scores.csv
```

It segments every test frame with each method and compares it with your painted mask:

| Score | Meaning |
|---|---|
| IoU, Dice | pixel overlap with your mask, 0 to 1 (1 = identical). Dice is the more forgiving of the two |
| precision | share of what the method calls chromatophore that really is (low = it marks debris, electrode, background) |
| recall | share of the real chromatophore pixels it finds (low = it misses or shrinks chromatophores) |
| found | chromatophores in your mask that the method touches at all |
| extra | regions the method marks that are not chromatophores |

**How to decide.** Use the fine-tuned network if, on the test frames, it has a clearly higher Dice than lookup, fewer
*extra* regions, and finds at least as many chromatophores. If lookup is as good, keep lookup: it is faster and needs
no GPU. Then check the effect on the actual question: run CHROMAS on a test video with each segmentation and compare
`chromas_activation.py` results (events, coupling, waves). Conclusions that change with the segmentation are not yet
solid.

**Using the trained network.** In the dashboard's **Datasets** tab (Run CHROMAS form) choose *neuralnet* and put the new `.pth` file in the
*Model file* box (**Use it in Run CHROMAS** in section 5 of the **Training** tab does both for you), or on the command line:

```
python chromas_bridge.py run <video> --method neuralnet --weights <chromas folder>\training_runs\squid_v1\fcn_resnet50_50_best_model.pth
```

---

## CPU or GPU: which PyTorch

`setup.bat` installs the **CPU-only build** of PyTorch in the CHROMAS environment (`2.15.0+cpu`), because it is a much
smaller download. That build can never use a GPU, even on a computer that has one; the Setup section of the Training tab says so,
and *Use GPU* in the Datasets tab is greyed out.

**On a computer without an NVIDIA graphics card, keep the CPU build.** A CUDA build would also run on the CPU there, so
it gives nothing extra, after a download of several gigabytes. Train the random forest here, try the network with few
passes, and do real network training on a GPU machine (Training tab, example 4).

**On a computer with an NVIDIA card**, a CUDA build of PyTorch gives GPU and CPU support in one install: it uses the GPU
when one is there and the CPU when it is not, because CHROMAS's training, scoring and (patched) neural-net segmentation
all choose "GPU if available, otherwise CPU". Only one card is used: the first one (set `CUDA_VISIBLE_DEVICES` before
starting the dashboard or a command to choose another). Only PyTorch is replaced; CHROMAS and its other packages stay.

PyTorch 2.15.0 for Windows and Python 3.12 is published as CUDA 13.2 (`cu132`) and CUDA 13.4 (`cu134`) builds. The
installed `torchvision 0.29.2` and `torchaudio 2.11.1` work with any PyTorch 2.14 or newer, so they stay.

1. **Check the NVIDIA driver.** Run `nvidia-smi`; *CUDA Version* in its top right corner must be at least 13.2 for the
   `cu132` build (13.4 for `cu134`). If it is lower, update the driver first.
2. **Replace PyTorch** in the CHROMAS environment (a download of several gigabytes):

   ```
   cd C:\Users\joeac\gillylab_chromas
   .venv\Scripts\activate
   pip install torch==2.15.0+cu132 --index-url https://download.pytorch.org/whl/cu132 --force-reinstall --no-deps
   ```

   For CUDA 13.4 write `cu134` in both places. `--no-deps` replaces only PyTorch and leaves the other packages as they are.
3. **Check it:**

   ```
   .venv\Scripts\python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
   ```

   `2.15.0+cu132 13.2 True` means the GPU is ready; `False` means no usable card or driver (it then runs on the CPU).
4. **Restart the dashboard.** The Setup section of the Training tab shows the card with a tick. *Use GPU* in the Datasets tab
   first reads "checking for an NVIDIA GPU ..." for a few seconds, then "NVIDIA GPU found" and can be ticked. If it
   reads "off: no NVIDIA GPU found; check the board and its driver", PyTorch cannot reach the card: check that
   `nvidia-smi` lists it and that the NVIDIA driver is up to date.

**To go back to the CPU build:**

```
pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu --force-reinstall --no-deps
```

**Note:** running `setup.bat` again puts the CPU build back (its step 4 installs from the CPU index). After rebuilding
the environment on a GPU machine, repeat step 2.

These commands were not run on this laptop (it has the CPU build); the build names come from PyTorch's package index.

---

## Keep the training data

Store `training\squid\` (images, painted layers, masks, and a note of the painting rules) with the lab's data, for
example in the data repository. The masks are small. With them, every later model, or a newer CHROMAS, can be scored
on exactly the same frames, and the network can be retrained when new kinds of video come in.

---

## Known problems in CHROMAS 0.1.1 training

| Problem | Effect | What to do |
|---|---|---|
| The learning-rate scheduler is created with `verbose=True`, which the installed PyTorch (2.15) no longer accepts | `chromas train` stops at once with a TypeError | fixed by `extras\apply_patches.py` (training patch) |
| Starting weights saved on a GPU are loaded without `map_location` | fails on a computer without a GPU | fixed by the same patch |
| Masks must hold class numbers (0, 1) in the first channel; the colour table in its code is never used | colour-painted masks give nonsense classes | `chromas_training.py masks` (or `chromas unify-training-data`) |
| `-c` defaults to 4 classes | the supplied 2-class model does not load | always pass `-c 2` (the Training tab does) |
| Two preview windows open at the start and wait | the run cannot be left unattended until they are closed | close them; on a server without a screen, set `MPLBACKEND=Agg` before `chromas train` (the Training tab does this; not yet confirmed on a real run) |
| The output folder given with `-o` must exist | stops with an error | create it first (the Training tab does) |
| Validation windows come from the training frames | its validation scores are optimistic | score on separate test frames (step 5) |

The training patch was applied to the CHROMAS install on this computer on 13 November 2026. A full training run has
not been made yet on this laptop.

---

## The tools

| File | Environment | Does |
|---|---|---|
| `training_view.py` (the **7 Training** tab) | this project | all the steps of this guide with buttons; it runs the tools below |
| `chromas_training.py frames / draft / masks / check` | this project | export frames, draft paint layers from a lookup table, convert paint layers to masks, check the pairs |
| `chromas_score_segmentation.py` | CHROMAS | score lookup tables and networks against hand masks |
| `chromas train` | CHROMAS | fine-tune or train the network |
| `gillylab_chromas\extras\apply_patches.py` | CHROMAS | the patches CHROMAS needs on this laptop, including the training patch |

`chromas_training.py` was tested on a squid skin video (frames, drafts, masks, check); its masks have the same format
as the masks in CHROMAS's own training set. `chromas_score_segmentation.py` was tested with the lookup method. The
Training tab was tested with its sections 1 to 3 on a real video (the pictures, and the Paint pictures written and read
back after simulated erasing and red strokes; Paint itself was not started in the test) and with sections 4 and 5 against a stand-in for CHROMAS; a
real network training run from the tab has not been made yet.