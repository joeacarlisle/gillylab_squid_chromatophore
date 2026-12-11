# Gilly Lab Squid Chromatophores

An interactive dashboard for analysing chromatophores in close-up skin video of squid and other cephalopods with [CHROMAS](https://elifesciences.org/articles/106509) (Ukrow et al. 2025). From one browser window you prepare a video, run CHROMAS (segmentation, tracking, area of every chromatophore over time), and explore the result: chromatophore maps and traces, activation and waves, wedge (slice) traces, motor units and groups of chromatophores that move together.

A separate **Signal** add-on measures the brightness of boxes on the whole animal in distant footage (flashing and flickering in free-swimming Humboldt squid, *Dosidicus gigas*). It does not use CHROMAS and is described in Part 2 below.

**Demo data.** The Signal add-on comes with a synthetic demo video (two drawn shapes with known flashing and flickering) and four short real clips (Movies 1 to 4 of Rosen et al. 2015; see *Real clips used for testing* and the *Acknowledgment*).

## Which part do you need?

| | **CHROMAS analysis** (the main part) | **Signal add-on** |
|---|---|---|
| For | close-up skin video, one chromatophore at a time | distant footage of a whole animal |
| Measures | area of every chromatophore over time, activation, waves, motor units, groups | brightness of boxes on the animal: flashing, flickering, phase |
| Needs | the separate CHROMAS install (`gillylab_chromas`) | nothing besides this project |
| Dashboard tabs | Video, Datasets, Chromatophores, Activation, CHROMAS Reports, Advanced Analytics, Training | Signal |
| Database | `processed/gl_chromas.duckdb` | `processed/gl_chromatophore.duckdb` |
| Demo | none | `chromatophore_signal_demo` script (see *Signal demo*) |

The installation, the start scripts and the dashboard are shared; everything else is in one of the two parts below.

## Installation

### Root Directory Notes

The project root can be named anything (e.g., `gillylab_squid_chromatophore`).

To avoid Windows permission issues, place the root folder inside your Windows user directory:
`C:\Users\<your_username>\gillylab_squid_chromatophore`

### Python Installation Requirements

This project requires **Python 3.13**.

#### Windows

Install Python 3.13 from python.org (not from the Microsoft Store, which puts it in a different folder than the instructions below assume).

1. If you installed Python 3.13 from the Microsoft Store, remove it first: Windows Settings, Apps, "Python 3.13", Uninstall.
2. Download the "Windows installer (64-bit)" for Python 3.13 from https://www.python.org/downloads/windows/.
3. Run it and choose **Install Now**. Leave **"Install for all users"** unticked, so it installs for your user only. Leave the **py launcher** ticked.
4. When the installer asks to **"Add python.exe to PATH"**, select **No** (leave it unticked).
5. Python installs to `C:\Users\<your_username>\AppData\Local\Programs\Python\Python313\`.
6. Check it in Command Prompt: `py -0p` should list `Python313` under `AppData\Local\Programs\Python`.

#### macOS (Homebrew)

    brew install python@3.13

#### Linux (Ubuntu / Debian)

Use Python from your distribution's own repositories if it offers 3.13. Check with:

    apt-cache policy python3.13

If it lists a candidate version, install it with `sudo apt install python3.13 python3.13-venv`. Otherwise install Python
with [pyenv](https://github.com/pyenv/pyenv). It builds Python in your home folder, needs no root rights for Python
itself, and leaves the system Python alone.

First install the packages pyenv needs to build Python:

    sudo apt update
    sudo apt install build-essential curl git libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev \
        libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev libffi-dev liblzma-dev

Then install pyenv and Python 3.13:

    curl -fsSL https://pyenv.run | bash

Add these lines to the end of `~/.bashrc`, then open a new terminal:

    export PYENV_ROOT="$HOME/.pyenv"
    [[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"
    eval "$(pyenv init - bash)"

Then:

    pyenv install 3.13

This does not change your default Python. In Setup below, you select 3.13 for the project folder only.

### Prerequisites

**Git** must be installed to download the software from GitHub (`git clone`). Download it from [git-scm.com](https://git-scm.com/downloads) and confirm with `git --version`.

Python 3.13 is required (see above). All dependencies, including OpenCV and a bundled ffmpeg, are declared in `pyproject.toml` and installed from PyPI when you run `pip install -e .` - no manual download required.

**Updating an existing install:** after pulling a new version, run `pip install -e .` again in the activated `.venv` (or `setup.bat`), so new dependencies are installed.

### Getting Started

    git clone https://github.com/joeacarlisle/gillylab_squid_chromatophore.git
    cd gillylab_squid_chromatophore

Then follow the **Prerequisites** and **Setup** sections to install Python 3.13 and the project dependencies.

### Setup: Virtual Environment and Installation

*Run from the project root directory.*

#### Windows (Command Prompt)

The quick way (needs Python 3.13; `winget install Python.Python.3.13`):

    cd C:\Users\<your_username>\gillylab_squid_chromatophore
    setup.bat

`setup.bat` creates `.venv` with Python 3.13 and runs `pip install -e .`. `scripts\windows\setup.bat` does the same and can be started from any folder. To do it by hand:

    cd C:\Users\<your_username>\gillylab_squid_chromatophore
    C:\Users\<your_username>\AppData\Local\Programs\Python\Python313\python.exe -m venv .venv
    .venv\Scripts\activate
    pip install -e .

#### macOS / Linux

The quick way (needs `python3.13` on the PATH):

If you installed Python with pyenv, first run `pyenv local 3.13` in the project folder, so that `python3.13` is found:

    cd gillylab_squid_chromatophore
    pyenv local 3.13

Then:

    cd gillylab_squid_chromatophore
    ./setup.sh

`setup.sh` creates `.venv` and runs `pip install -e .`. `scripts/linux_mac/setup.sh` does the same and can be started from any folder. To do it by hand:

    cd gillylab_squid_chromatophore
    python3.13 -m venv .venv
    source .venv/bin/activate
    pip install -e .

### Running the dashboard

* **Windows:** `scripts\windows\chromatophore_dashboard.bat`
* **Linux / macOS:** `./scripts/linux_mac/chromatophore_dashboard.sh`

Or run `python -m panel serve chromatophore_holoviews.py --port 5009 --static-dirs videos=videos --show` from the project root with the virtual environment activated. The `--static-dirs` option lets the browser play the videos. The dashboard runs on port 5009 (http://localhost:5009/chromatophore_holoviews).

The tabs come in two groups, each following its own choice in the sidebar: the CHROMAS tabs (Part 1) and the Signal tab (Part 2).

## Part 1 - CHROMAS analysis (single chromatophores)

[CHROMAS](https://elifesciences.org/articles/106509) (Ukrow, Renard, Moghimi and Laurent, eLife 2025) segments and tracks individual chromatophores in close-up skin video and measures the area of each over time. This part of the dashboard runs CHROMAS for you and shows what comes out, so everything is done from the dashboard. CHROMAS needs about 10 pixels across a fully expanded chromatophore, so it suits close-up skin video such as the authors' example videos, not distant footage of a whole animal (for that, see Part 2). The CHROMAS paper is in `gillylab_chromas/docs/chromas-v2.pdf`.

**Quick start**

1. Install CHROMAS from `gillylab_chromas` (see its `INSTALL.md`) next to this folder, and this project (see *Installation*).
2. Start the dashboard (see *Running the dashboard*). It opens on the **Datasets** tab.
3. In the **Video** tab, check a video and prepare it if needed; in the **Datasets** tab, run CHROMAS on it. The result is chosen in the sidebar by itself.
4. Explore it in the **Chromatophores**, **Activation**, **CHROMAS Reports** and **Advanced Analytics** tabs.

### What it does

* **Runs CHROMAS from the dashboard:** the dashboard starts CHROMAS in its own environment (chunking, segmentation, registration, stitching, area), then loads the result and chooses it in the sidebar.
* **Three segmentation methods:** a **lookup table** (colours you choose in the built-in colour picker; no weights needed), a **random forest** trained on your own painted frames, and the CHROMAS **neural network** (needs the trained weights, which are not shipped), which can be fine-tuned on the same frames. The **Training** tab takes you through both step by step. For the random forest there is also **randomforest, keep small chromatophores**, a **squid-project modification** (not part of CHROMAS; CHROMAS itself is not changed): the same CHROMAS run, but the clean-up after the forest removes only specks under 4 px instead of everything narrower than about 5 px, so relaxed chromatophores are kept ([docs/TRAINING_THE_NETWORK.md](docs/TRAINING_THE_NETWORK.md)). Datasets made with it are marked `randomforest-keep-small`.
* **Stores the results in DuckDB:** the area of every chromatophore in every frame, the focus check and a record of each run go to `processed/gl_chromas.duckdb` (tables `chromas_runs`, `chromas_areas` and `chromas_focus`). Everything else the tabs use (positions, quality checks, wedges, motor units, activation results) stays in files in `processed/chromas_export/<dataset>/` and `processed/chromas_activation/<dataset>/`. DuckDB is pinned to 2.0, because a file written by 2.0 cannot be opened by 1.x. DuckDB keeps the space of deleted rows inside its file, so after **Remove from Dashboard** the file is rewritten without it when at least a fifth of it is free (a second or so); `python chromas_bridge.py compact` does the same at any time, with the dashboard closed.

### The CHROMAS tabs

The sidebar shows the chosen **CHROMAS dataset** and how far it is (in the database, positions, analysed), with what to do next.

| Tab | What it is for |
|---|---|
| **Video** | Check codec, frame rate and exact frame count, place and check a crop, and cut or convert the video for CHROMAS with ffmpeg. The original is never changed. |
| **Datasets** | Numbered cards in workflow order, each with a coloured strip by kind of action (blue: set up and bring in; teal: CHROMAS processing; green: share; red: removes data): **1 Run CHROMAS** (shared settings, then **1a** the new method with the colour picker and **1b** the original method with CHROMAS's own window), **2 Datasets** (the table, with each dataset's CHROMAS result location; under it **Remove from Dashboard**, **Archive CHROMAS result (.zarr)**, **Restore CHROMAS result**, **Send to another computer**, **Add from another computer** and the archive folder), **3 Pixels per mm** (per original video), **4 Extra CHROMAS steps** (quality checks, slice step, grouping, motor units; **4a** motion-marker limits), **5 Measure areas again**, **6 Quality-control video** and **7 Share datasets (CSV)**. A card's header names the ticked dataset its buttons act on, and a job's progress and result appear in the card whose button started it. The table lists every dataset with its next step and how good the run is: chromatophores measured out of numbered (in total and per chunk), median area per chunk, whether the chunks agree, frames in focus, the lookup table used, and which later steps are done (columns show yes or no; stale means a step was run before the areas were measured again). The last columns say how each result was made: focus threshold, min chunk, mask widening, border and min territory area (recorded with the result from now on; for older results read from `processed/chromas_last_run.log`, with CHROMAS's own defaults where a run left a setting out), the number of colours the lookup table counts, and the **Edge fit** setting with its edge point and the table's colour steps (older tables: Yellow edges, or whether pale colours were added, and their warmth) (kept inside the table file by the colour picker; "not recorded" for tables made before 9 Dec 2026). Changing any of them gives different territories, so a different count and numbering. |
| **Chromatophores** | A map of the chromatophores coloured by a measure (click one, or drag a box, to plot it); the area of each over time (**Sort the list by**: **Hand picked**, the default: empty at first, it lists the chromatophores you click on the map, in number order, kept for each dataset; nothing is highlighted (plotted) until you pick it in the list or on the map, a second click takes it off the graph but keeps it listed, and **Clear graph** empties the list; or biggest change in px, biggest change for its size, largest at rest, which only reorder the list: what is highlighted stays highlighted, and **Plot top 10** (next to Clear graph, hidden for Hand picked) chooses their top 10; areas in mm² by default) and a heat map; histograms of resting size, largest expansion and time expanded; groups that move together; flower plots (after the slice step); and quality checks: focus over time, pigment coverage, registration between chunks, sample frames next to their segmentation, and overlay videos. |
| **Activation** | Activation events per chromatophore, whether neighbours are activated together, wave speed and direction, and a replay next to the video (see below). |
| **Training** | Train a random forest or fine-tune the neural network on frames you paint by hand, step by step as in [docs/TRAINING_THE_NETWORK.md](docs/TRAINING_THE_NETWORK.md), in five sections with pictures along the way: **1** frames from a video in the CHROMAS data folder (shown before saving; frames not needed can be removed), **2** drafts from a lookup table, corrected in **Microsoft Paint** (frame, paint and mask side by side), **3** masks, **4** training: a random forest (**Quick**: one forest of 32 trees in minutes, or the full settings search of `chromas train`, hours; crop squares shown on each frame and chosen by clicking; progress bar and Stop) or the network, **5** scores on the test frames against lookup, and putting the model in the Run CHROMAS form. |
| **CHROMAS Reports** | Reports modelled on the figures of the CHROMAS papers: the 36 wedge traces of a chromatophore, motor units (the papers' method), wedge correlation clusters (a shortcut of this project, not motor units), cluster statistics and network, wedge orientation, CHROMAS's own groups, expansion against relaxation speed, and the overlap of two chunks. The wedge reports need the slice step. |
| **Advanced Analytics** | The lab's own reports on the CHROMAS areas: the **rate of area change** of each chosen chromatophore (central difference as Igor Pro's *Differentiate* and the lab's original *Derivatives* figure, or forward difference), in mm² or pixels per frame or second; the **Activation Threshold** (activation = first frame with a rate above it) and **Retraction Threshold** (end = the first frame back above minus this value for good, after falling below it), with duration = end - activation, in a table; a **map** to click chromatophores into the graph; downloads of the rates, the table and the settings, each saved with its exact settings. |

Panels that open and close have a small button at the left of the title bar: **▸ click to open** while closed, **▾ close** while open (clicking the title text does nothing). Cards stay openable after switching tabs. While a job runs (a CHROMAS run, an import, an extra step, a share), the black header shows **⏳ … elapsed** and where it was started, from any tab.

### Choosing the colours (lookup method)

For a step-by-step guide to getting the best results with this method, with how to read the dataset table and improve a run, see [docs/TUTORIAL_LOOKUP.md](docs/TUTORIAL_LOOKUP.md).

* **1a Run CHROMAS on a video (new method, recommended): the colour picker.** Load a frame and click the colours yourself (**Background** first, then **Chromatophore**), or press **Suggest colours** to replace your clicks with colours found in the frame. Check the preview, correct it with your own clicks (any number of **Background** and **Chromatophore** clicks), step through other suggestions with **Next suggestion** and **Previous suggestion**, then press **Use these colours and run CHROMAS**. The two pictures resize to the page and fill the screen with the toolbar's full-screen button.
* **1b Run CHROMAS (original method): CHROMAS's own window.** Press **Run CHROMAS** with the lookup method and CHROMAS opens its window on the first frame, every run, as `chromas run` does. Click the background first, then at least one chromatophore, then press Q. Only the first click is background.
* **Running the same video again.** Use a new dataset name: a run never replaces an existing dataset (if the name is taken it stops before starting and suggests a free one). In the dashboard the colours are chosen again for each run (1a or 1b); the command line of `chromas_bridge.py` reuses the table saved for the video. A copy of the colours behind each result is kept in `processed/chromas_export/<dataset>/lookup_table.npz`.
* **Measure areas again** (Datasets tab) repeats CHROMAS's area step with another minimum territory area, border and mask widening without a new run. This project's defaults are **1000 px, 0 px and 60** (`config.defaults.toml`; CHROMAS's own are 200, 40 and 10), Run CHROMAS uses them too, and values used for a video are saved for it and win. CHROMAS keeps only the largest connected group of pigmented regions as the body and gives territories only inside it, so chromatophores far from that group (for example separate patches in a close-up) get none; a larger **mask widening** joins them to it, and also adds territory in the gaps. Mask widening counts passes: each grows the pigment by about 4.5 px on every side, so spots join across gaps under about 9 px per pass (about 90 px at CHROMAS's 10, which suits dense skin; about 540 px at this project's 60, which joins the spread-out chromatophores of the FASTEC recordings). Border 0 keeps chromatophores cut off by the frame edge; their areas read too small. Territory numbers can change, so run the slice, grouping and motor-unit steps again afterwards.
* **Choosing Min. territory area.** Rule of thumb: about ¼ × (spacing between neighbouring chromatophores, in px)². The **Suggest a minimum** button in card 5 instead checks the ticked dataset's own results: it counts a chromatophore as real when it is found in at least half the frames and its largest area is at least a quarter of the typical largest area, and suggests the largest minimum that loses none of those (or says to keep the current value). Small territories are sensitive to debris and to how crowded the skin is, so check the map on Advanced Analytics after measuring again.
* **Why "measured of numbered" can be low.** CHROMAS numbers every candidate spot first, then deletes territories smaller than Min. territory area (and, with Border, those at the frame edge, and with too little Mask widening, those outside the skin mask). Deleted numbers stay in the count but get no area. Example: FASTEC 000005_h264 numbered 300; about 98 territories were under 200 px (specks and debris), about 109 more were 200–2,999 px, so Min. territory area 200 measures 202 and 3,000 measures 93. Lower the minimum in card 5 to bring the mid-sized ones back.
* **Settings of card 1, filled in per video.** Choosing a video fills in its **Focus threshold**, **Min chunk** and the three area settings (**Min. territory area**, **Border**, **Mask widening**) from the values saved for it, else the project defaults (0.01, 100 and 1000 / 0 / 60); the values a run uses are saved for the video. CHROMAS drops frames below the focus threshold and keeps only in-focus stretches of at least Min chunk frames: a short or soft video can have no stretch that long, and a lower threshold or Min chunk (the FASTEC recordings use 0.008 and 50) fixes it. Card 1 also shows the video's **pixels per mm** read-only, or a box to type it for a video that has none yet (saved when the run starts).
* **Progress and Stop.** While CHROMAS runs, a bar with the elapsed time and the step's percentage, a **Stop** button and then the result appear right under the button that started the run (1a or 1b); the header shows the run from any tab. The last 40 output lines are in the closed **CHROMAS output** panel at the bottom of card 1, and the whole output in `processed/chromas_last_run.log`.

### CHROMAS demos

* **Check the activation method on synthetic data** - the **Check the method** button in the Activation tab builds two synthetic patches with known waves and checks that the analysis finds them.
* **Check or fine-tune the neural network on your own squid video** - [docs/TRAINING_THE_NETWORK.md](docs/TRAINING_THE_NETWORK.md) (not a demo; do it only if the lookup method falls short). The **Training** tab runs the same steps with buttons.

### How it fits together

CHROMAS lives in its own project, `gillylab_chromas` (Python 3.12, its own `.venv`), because it needs `opencv-python` 4.x and this project pins `opencv-python-headless` 5.0: both write to the same `cv2` folder. The dashboard never imports CHROMAS; it starts it as a separate process:

    video  --chromas run-->  output/<name>.zarr  -->  exported files  -->  processed/gl_chromas.duckdb  -->  dashboard

The CHROMAS results have their own database file because the dashboard holds `gl_chromatophore.duckdb` (Signal) open read-only, and DuckDB does not allow another process to write to a file that is open. The location of the CHROMAS project is `[chromas] home` in `config.defaults.toml` (default `../gillylab_chromas`, next to this folder; the environment variable `GL_CHROMAS_HOME` overrides it).

### Yellow chromatophores: counting their pale edges

An expanded yellow or orange chromatophore spreads as thin, pale pigment. A colour table made from clicks on its deeper-coloured centre (CHROMAS's own click window narrows the clicked colours, so this happens easily) does not count that pale edge: the measured area stops growing too early and drops too soon when it relaxes, while timing (activation) is still right. On FASTEC 000034, #57 and #110 were measured about 30-40% too small at full expansion.

* **New run:** the colour picker (Run CHROMAS card) makes **32-step colour tables** (32 steps per colour channel; CHROMAS's own are 16) and has one setting beside the pictures, **Edge fit** (**On** by default, or Off). Why 32 steps: at 16 the pale rim of a very pale yellow shares its colour step with skin (38% of the outer 3 px of the pale yellow in FASTEC 000160, frame 181), so no clicks can separate them; at 32 none of it did, and a click on that pale yellow left 4 px of holes instead of 333. **Edge fit** grows every chromatophore the colours find (30 px or more) out to the halfway point between the skin in a ring around it and its own inside colour (Lab), only through pixels joined to it, at most 10 px, 3 px clear of other chromatophores, never so that two chromatophores' additions meet (a 1 px gap is kept, so neighbours are not joined), and not for regions within 4 px of the frame's edge (vignetting, and the electrode, which usually enters from the edge). It also fills holes completely enclosed by a chromatophore (up to half its area, never one touching another chromatophore of 30 px or more), as the lab's Unified tracker does by filling its outlines. It never takes away what the colours count (a trim to halfway cut real pale pigment from a large pink chromatophore by 28%). **Fine-tune** has the edge point (15-70%; 50% = halfway, the best estimate of a blurred edge). The preview shows what is added in cyan. The table and setting are saved in the `.lookup_table.npz` (`edge_fit`, `edge_point`); a lookup run whose table has the edge fit on or is not 16 steps goes through `yellow_edges.py` (a squid-project modification like `rf_keep_small.py`: CHROMAS's files are not changed, its lookup step is replaced in that process only), and the dataset records it (`segmentation_postprocess`). Tables saved earlier (16 steps, no setting) run exactly as before through CHROMAS; tables saved with the short-lived Yellow edges Standard/Strong (9 Dec 2026) still grow yellow/orange chromatophores only. The pale colour search (Strong, `pale_margin`) is no longer offered in the picker; `python chromas_bridge.py pale-table <dataset>` still works on 16-step tables. A chromatophore the colours miss entirely (a very pale yellow whose colour the clicks put with the background) cannot be fitted: click **Chromatophore** on it. Tested on FASTEC 000026 (10 yellow chromatophores at their largest, against the Unified tracker): the old dataset's table 0.80x Unified, with Edge fit 0.98x; suggested colours as a 32-step table 1.00x, with Edge fit 1.02x (median). Over the whole frame the edge fit added 1.1% (dark chromatophores included), never joined two chromatophores (000026, 000034, 000160), and took 70-200 ms per frame (about 20-60 s per 289-frame run, with CHROMAS's workers sharing it); 32-step tables add 28 KB per table and no run time.
* **Existing dataset:** `python chromas_bridge.py pale-table <dataset>` writes `<dataset>_pale.lookup_table.npz` in the CHROMAS output folder (the dataset's table plus the missed colours, with how many pixels they add and how much background they touch) and prints the command that measures the video again under a new name. The old dataset stays.

## Datasets: remove, archive, restore

The table in card 2 lists every dataset in the dashboard (tick **Also show datasets not in the dashboard** to list removed ones and results not loaded yet, for restoring). Its **CHROMAS result (.zarr)** column shows where the dataset's CHROMAS result is: the CHROMAS output folder, the archive folder (set under the table), or empty when there is none. The tabs work from the dashboard's own tables (`processed/chromas_export/<name>/`, Parquet, plus the database), with or without the CHROMAS result; the extra steps (cards 4 to 6) need it. Three buttons under the table act on the ticked datasets:

| Button | CHROMAS result | Dashboard tables | Undo |
|---|---|---|---|
| **Remove from Dashboard** | kept | deleted, with the Activation results; settings kept | **Restore CHROMAS result** (it is made again from the result; then rerun Activation) |
| **Archive CHROMAS result (.zarr)** | moved to the archive folder (another drive or a server: copied, checked, then removed here) | kept: every tab works | **Restore CHROMAS result** |
| **Restore CHROMAS result** | an archived result comes back to the output folder | loaded again if it was removed (nothing is rerun) | — |

The dataset name is the `.zarr` folder's name, and the dashboard tables, settings and Activation results all use it: never rename a `.zarr`. A typical cycle for one video: run CHROMAS, do the extra steps and Activation, share, then **Archive CHROMAS result**.

### Moving datasets to another computer

Under the Datasets table, **Send to another computer** writes one zip per ticked dataset to `processed\packages` (the folder opens when they are ready). A package holds what another dashboard needs to show the dataset in every tab: its tables (Parquet), pictures and quality checks, Activation results, each tab's saved settings, the pixels per mm and run settings of its original video, and the record of the Video-tab copy CHROMAS ran on. Tick **include the CHROMAS result** to add its `.zarr` too (large; needed there only for the extra steps: slice, grouping, motor units, QC videos, measuring areas again).

On the other computer, copy the zip anywhere (USB drive, Drive, server), type its path (or a folder of packages) in **Package from another computer** and press **Add from another computer**. Every part goes to its place and the dataset is loaded. A dataset that already exists there is not overwritten (Remove from Dashboard first to replace it); a video whose pixels per mm is already set there keeps that computer's value, and the log says so if the package's differs.

**Share datasets (CSV)** (card 7) is for people (Excel, R, Python); packages are for dashboards.

### Activation, neighbours and waves

The **Activation** tab turns the areas and positions that CHROMAS measures into activation events, neighbour coupling tests and waves. Choose a dataset in the sidebar and press **Analyse dataset**. If the dataset has its own `examples/<name>/` folder with an `example.toml`, its settings (scale and region) are chosen by itself; otherwise choose a settings file and adjust the thresholds. The tab shows the result in words, the coupling test and coupling against distance, every activation onset (a wave is a slanted line of dots), the area traces with their onsets, the waves with an activation map of each, and a **replay**: the chromatophores animated over time next to the same moment of the video, with a ring at each activation onset coloured by its wave. The analysis builds on earlier analysis code from the Gilly lab; thanks to its authors.

**The method**

1. *Relative size.* Each chromatophore's area is divided by its resting size (10th percentile) minus 1, so 0.3 means 30 % larger than at rest. One threshold then suits small and large chromatophores.
2. *Activation events.* The expansion rate must rise above 4 times that chromatophore's own noise, and the chromatophore must grow by at least 10 % of its resting size. The onset is where the rate first left the noise, with sub-frame precision. Times are in seconds, so the settings do not depend on the frame rate.
3. *Neighbours.* A Delaunay triangulation links each chromatophore to the ones around it, whatever the density; long edges are dropped.
4. *Are neighbours coupled?* Two measures per pair: the correlation of the expansion rates, and the share of events that coincide within 0.2 s. The neighbour mean minus the mean of all other pairs is compared with 999 shuffles of the signals among the positions, which gives a p value.
5. *Waves.* Events on neighbouring chromatophores within 0.5 s of each other are joined into groups. A group counts as a wave only if it is larger than what the same events form by chance. A plane fitted to onset time against position gives the speed and direction; the wave is called travelling if R^2 >= 0.5 and a shuffle test gives p < 0.05.

Two further checks are included: a whole-patch synchrony test (a whole-body display such as Humboldt squid flashing gives no neighbour excess, so the neighbour test alone would look empty), and a cross-check event detector that picks peaks by prominence, after Renard, Ukrow et al. 2026.

**Results** are written to `processed/chromas_activation/<dataset>/`: `summary.txt` (the result in plain language), tables of events, coupling, neighbour pairs and waves, and pictures of the pathways and of each wave. The wide tables (`areas_wide`, `centroids_wide`: one column per chromatophore) are not stored, since they repeat the areas and positions; **Share** makes them when it writes a zip, so shared zips still have them.

**Limits.** Each CHROMAS chunk is analysed on its own (chromatophore numbers can differ between chunks). Positions are in CHROMAS's master frame, which is assumed to have the video's pixel grid for the region and the pixels per mm. The thresholds are starting values; check them on clips the lab has scored by hand.

### Network weights

The network weights (`sepia_2classes_fcn_resnet50.pth`, 141 MB) are not part of this repository. They come from the CHROMAS authors' data release (Ukrow et al. 2025; Edmond, doi:10.17617/3.MJI3HA); check the licence there before you share the file. Put the file in `models/`; if `models/` has none, the dashboard uses `model_weights/` in the CHROMAS folder.

The provided models were trained on manually annotated images of bobtail squid (*Euprymna berryi*) and cuttlefish (*Sepia officinalis*), not on Humboldt squid, so check them on your footage before relying on them. The paper says the neural-network method needs an NVIDIA GPU; this install runs it on the CPU through CHROMAS patch 2 (see `INSTALL.md` in the CHROMAS folder), which is slow. If you add large files of your own, `.gitattributes` stores `.pth` and `.pt` files with [Git LFS](https://git-lfs.com); run `git lfs install` once per computer.

## Part 2 - Signal add-on (box brightness on the whole animal)

A separate add-on (the **Signal** tab) for distant footage of a whole animal, such as the Humboldt squid clips of Rosen et al. (2015). It does not use CHROMAS and has its own database. The analysis is simple: it follows the brightness of one or more boxes on the animal and labels each moment as quiet, flickering or flashing.

### What it does

* **Brightness per box:** for each ROI box (a patch of skin) the mean grayscale value is taken for every video frame, the quantity Rosen et al. (2015, J Exp Biol 218:265) measured by hand.
* **States:** a sliding window (2 s) is analysed with an FFT. Each window is labelled **quiet**, **flickering** (broadband activity with no single rhythm) or **flashing** (one sharp rhythm, 1.5 to 5 Hz by default).
* **Measures:** dominant frequency and swing for every window, episodes (start, end, duration, mean flash frequency), and the phase between two animals when both flash. Cycle-by-cycle frequency, pauses and spatial synchrony are also written to the database.
* **Optional tracking:** a box can follow the animal through the video (optical flow, translation only). Windows where tracking was lost are labelled **untracked**.
* **DuckDB storage:** results go to `processed/gl_chromatophore.duckdb`, with the settings used and the video's SHA-256, separate from the CHROMAS database.

### Using it

1. Put an H.264 `.mp4` in `videos/` (browsers play only H.264). To convert another format: `ffmpeg -i input.mov -c:v libx264 -pix_fmt yuv420p videos/<video_id>.mp4`. The video id is the file name without `.mp4`.
2. Open the **Signal** tab, choose the video in **Analyse a video in gillylab_squid_chromatophore\videos\\** (or type the full path of a file elsewhere) and press **Add and analyse**. The video plays at the top, with the signal and detected states, spectrogram, episodes, phase and tracking below it, and a Setup section that shows the ROI boxes on the first frame.
3. Without a `.toml` file the analysis uses one box over the whole frame. To measure particular patches, edit `videos/<video_id>.toml` and analyse the video again. It has one box per animal, as `name = [x, y, width, height]` in pixels from the top-left corner of the frame:

        [rois]
        squid_1 = [320, 210, 120, 60]
        squid_2 = [610, 180, 100, 50]

   The files in `videos/` show the optional `[tracking]` and `[grids]` tables. An open-water box (for example `background`) is a useful reference: if it oscillates like the skin, the rhythm comes from the camera or the light, not from the animal.

### Signal demo

`scripts\windows\chromatophore_signal_demo.bat` (Linux / macOS: `./scripts/linux_mac/chromatophore_signal_demo.sh`) regenerates the synthetic two-squid demo video (about 30 seconds) and analyses it. The video has known quiet, flickering and flashing periods; start the dashboard and tick **Show known truth** in the Signal tab to compare them with what was detected. The first time the dashboard starts, it analyses the videos in `videos/` by itself.

### Settings

The window length and the thresholds are in `config.defaults.toml`; a video's own `.toml` can override them. They are placeholders: they were tuned on the synthetic demo and must be checked against hand-labelled footage before the numbers are used for anything scientific.

### Real clips used for testing

`videos/jeb114157_video1` to `jeb114157_video4` are Movies 1 to 4 of Rosen et al. (2015), grayscale Crittercam footage at 15 fps, included for testing only (see the *Acknowledgment*). With placeholder thresholds and fixed boxes they give plausible output, not a quantitative match to the paper. In Movie 1 the mantle box reads as flashing from about 3.4 s, but the background box shows a similar peak near 2.7 Hz, which points to camera shake or lighting, so check that clip by eye before treating it as flashing.

### Limits

* The thresholds are placeholders tuned on the synthetic demo, so the demo is not an independent test.
* Boxes are fixed unless tracking is switched on. Tracking follows translation only and drifts when the animal turns or leaves the frame.
* Only grayscale brightness is used; colour and lighting changes are not separated from brightness. Camera movement and swimming change every box.
* One frequency per window, and state changes are resolved only to about one window (2 s).
* The real clips are 4 to 15 s long, too short for statistics.
* The dashboard does not yet draw the cycle, pause and grid results; they are in the database.

## Project structure

*`processed/` and `logs/` are created automatically on first run.*

```
.
|   setup.bat, setup.sh                 creates .venv and installs the project (Windows; Linux / macOS)
|   pyproject.toml
|   config.defaults.toml                settings: the [chromas] table, and the Signal thresholds
|   chromatophore_holoviews.py          the dashboard (every tab)
|   plot_tools.py                       a full-screen button on every dashboard plot
|   dataset_state.py                    the CHROMAS dataset chosen in the sidebar, shared by the CHROMAS tabs
|   section_card.py                     the numbered, colour-coded cards and the "click to open" title bars
|   job_header.py                       the "job running" line in the header (seen from every tab)
|   territory_suggest.py                card 5's Suggest a minimum (min. territory area from the dataset's own results)
|   params_store.py, ppm_control.py     saved settings (per dataset, per video, snapshots) and the pixels-per-mm control
|
|   --- CHROMAS analysis ---
|   chromas_bridge.py                   runs CHROMAS in its own environment and loads its results into DuckDB
|   chromas_export.py                   reads CHROMAS Zarr output (runs in the CHROMAS environment)
|   import_view.py                      the Datasets tab (run CHROMAS, import its results)
|   training_view.py                    the Training tab (random forest and neural network, step by step)
|   paint_edit.py                       Training tab: opens a frame in Microsoft Paint ready to correct and brings the paint back
|   rf_quick_train.py                   Training tab: a quick random forest (32 trees, no settings search; CHROMAS environment)
|   rf_keep_small.py                    squid MODIFICATION of CHROMAS's forest run: keeps small chromatophores (CHROMAS environment)
|   share_datasets.py                   Share datasets (CSV) button: zips of a dataset's tables as CSV with a README for students
|   table_files.py                      reads and writes the dashboard's tables (Parquet; CSV only for sharing)
|   dataset_packages.py                 Send to / Add from another computer: dataset packages for another dashboard
|   rf_training_view.py                 helpers of the Training tab (training sets, videos, lookup tables, models)
|   video_view.py, video_prep.py        the Video tab and the ffmpeg / ffprobe steps behind it
|   chromas_view.py                     the Chromatophores tab and the Run CHROMAS form
|   chromatophore_views.py              the Chromatophores tab's map, distributions, groups, flowers and quality checks
|   chromas_activation.py               activation events, neighbour coupling and waves on CHROMAS results
|   activation_view.py, replay_view.py  the Activation tab and its replay
|   supplemental_view.py                the CHROMAS Reports tab (reports modelled on the CHROMAS paper figures)
|   customized_view.py                  the Advanced Analytics tab (rate of area change, thresholds, durations)
|   lookup_picker.py                    the colour picker of card 1a (lookup colours with a live preview)
|   chromas_training.py                 export frames, draft and convert hand-painted masks for training
|   chromas_score_segmentation.py       score lookup / random forest / network against hand masks (CHROMAS environment)
|   make_fake_chromas.py                writes a synthetic CHROMAS-style dataset for trying the bridge
|   docs/TUTORIAL_LOOKUP.md              tutorial: getting the best results with the lookup method
|   docs/TRAINING_THE_NETWORK.md        painting training frames, fine-tuning and scoring the CHROMAS network
|   models/                             put the CHROMAS network weights here (not in git)
|
|   --- Signal add-on ---
|   main.py                             orchestrator: video + ROIs -> DuckDB
|   chroma_analysis.py                  windowed FFT, states, phase, episodes, flash cycles, pauses, grid synchrony (numpy, pandas, scipy)
|   roi_tracker.py                      ROI box that follows the animal (OpenCV optical flow)
|   make_demo_video.py                  synthetic two-squid demo video with known truth
+---videos
|       demo_two_squid.mp4              synthetic demo video (small, kept in git)
|       demo_two_squid.toml             its ROI boxes
|       demo_two_squid_truth.json       what the generator drew (shown in the dashboard)
|       jeb114157_video1..4.mp4/.toml   real test clips (Rosen et al. 2015) and their ROIs
+---processed                           created automatically on first run
|       gl_chromas.duckdb               CHROMAS results
|       chromas_export/<dataset>/       Parquet tables exported from CHROMAS (areas, focus, centroids), outline picture, info.json
|       chromas_activation/<dataset>/   results of chromas_activation.py
|       gl_chromatophore.duckdb         Signal results (separate file)
|       <video_id>_roi_preview.png      Signal: first frame with the ROI boxes drawn on it
+---logs                                created automatically on first run
\---scripts
    +---linux_mac   chromatophore_signal_demo.sh, chromatophore_dashboard.sh, setup.sh
    \---windows     chromatophore_signal_demo.bat, chromatophore_dashboard.bat, setup.bat
```

### File descriptions

**Shared**

* **chromatophore_holoviews.py** - Read-only Panel dashboard.
* **config.defaults.toml** - Analysis settings. The Signal thresholds are described in Part 2, *Settings*.

**CHROMAS analysis**

* **chromas_bridge.py** - Starts CHROMAS (installed in `gillylab_chromas`) as a separate process, starts the export step, and loads the results into `processed/gl_chromas.duckdb`.
* **chromas_export.py** - Reads a CHROMAS Zarr dataset and writes Parquet tables, PNG and JSON files. It runs in the CHROMAS environment, not this one, which needs `pyarrow` (in `gillylab_chromas/requirements.txt`).
* **table_files.py** - Reads and writes the dashboard's tables as Parquet (pyarrow). Shared zips get them as CSV.
* **chromas_view.py** - Card 1 of the Datasets tab (Run CHROMAS: shared settings, 1a and 1b), and the Chromatophores tab: plots of the chromatophore areas.
* **video_view.py**, **video_prep.py** - The Video tab (the first tab). **Check video** (codec, size, frame rate, exact frame count), **Show full frame / Show frame with crop / Show 4 frames / Check crop** (place the crop; the **Preview time** slider chooses the frame), **Make H.264 copy and check it** (an H.264 `.mp4`, optionally cropped or trimmed, written to the CHROMAS data folder and checked against the original; a record, `processed/video_prep/<copy>.json`, keeps the original, its checksum, the crop, the frame rate and the checks; older `.txt` records are still read), and **Make clicking copy at the preview time** (a copy whose first frame is the frame at the preview time, optionally reversed, for clicking lookup colours on large chromatophores; use it only for clicking). The original is never changed.
* **chromas_activation.py** - Finds activation events in the CHROMAS areas, decides whether neighbouring chromatophores are activated together (permutation test), and measures the speed and direction of waves. See *Activation, neighbours and waves*.
* **make_fake_chromas.py** - Writes a synthetic CHROMAS-style dataset (60 chromatophores, 2 chunks) so the bridge can be tried before there is real CHROMAS output.

**Signal add-on**

* **main.py** - Orchestrator. Reads each video with OpenCV, extracts the mean grayscale per ROI and frame, runs the analysis, and writes the DuckDB atomically with build provenance.
* **chroma_analysis.py** - The analysis itself (no video or database code): window features, state classification, phase between ROIs and the in-phase share, episodes, flash cycles (frequency and amplitude), pauses, and grid synchrony.
* **roi_tracker.py** - `BoxTracker`: follows a box with the median motion of feature points inside it (Lucas-Kanade optical flow, each point checked by tracking it backwards).
* **make_demo_video.py** - Draws the synthetic demo video and writes the truth file. Uses the ffmpeg bundled with `imageio-ffmpeg` to write H.264, which plays in every browser.
* **videos/&lt;video_id&gt;.toml** - Per-video ROI boxes (written automatically as one whole-frame box if missing), optional `[tracking]` and `[grids]` tables, and optional overrides of any setting.

## References and acknowledgments

### CHROMAS

Ukrow J, Renard N, Moghimi M, Laurent G (2025). eLife 14:RP106509. https://elifesciences.org/articles/106509

The motor-unit analysis follows Renard et al. (2026), eLife RP110074. CHROMAS is released under the 3-Clause BSD licence; `gillylab_chromas` adds an installer and two small patches (see its README) and is not by the CHROMAS authors.

### Signal add-on

Rosen H, Gilly W, Bell L, Abernathy K, Marshall G (2015). Chromogenic behaviors of the Humboldt squid (*Dosidicus gigas*) studied in situ with an animal-borne video package. Journal of Experimental Biology 218: 265-275. https://doi.org/10.1242/jeb.114157

#### Acknowledgment

This project is built on the work of Rosen, Gilly, Bell, Abernathy and Marshall (2015), cited above. The idea of measuring skin brightness in a box on the animal, the definitions of flashing and flickering, the 2 to 4 Hz flash range, the cycle-by-cycle frequency, the pauses, and the grid of small boxes for spatial synchrony all come from their paper. The four real clips used for testing (`jeb114157_video1` to `jeb114157_video4`) are the paper's supplementary Movies 1 to 4, recorded with National Geographic's Crittercam on Humboldt squid in the Gulf of California. The footage belongs to the authors and the publisher and is included here only to test the method; the rights stay with them. This is an independent reimplementation; any errors in it are not theirs.

## Dashboard stops responding

The dashboard stops responding after a period of inactivity and needs to be refreshed (press F5 or reload the page). This is the browser's tab-sleeping setting, on Windows and on Mac: Edge puts an inactive tab to sleep (15 minutes on the Windows machine this was tested on; the time is configurable), and Chrome's Memory Saver can do the same. Either one cuts the tab's link to the dashboard server. In Edge, add the dashboard address to Settings > System and performance > Performance > "Always keep these sites active" (for example `localhost`), or turn off "Automatically put tabs to sleep". In Chrome, use Settings > Performance > "Always keep these sites active", or turn off Memory Saver.

## Contact

Joe Carlisle - joeacarlisle@gmail.com

## Where the data lives

Four formats, each for one job: **Zarr** (CHROMAS's results), **Parquet** (every table the dashboard keeps), **JSON** (settings and records) and **CSV** (only in what is shared, and in downloads). Every kind of data has **one home** (its source of truth); everything else is a copy
or a record, and the copies can always be made again from the home.

| Kind of data | Home (source of truth) | Copies and records |
|---|---|---|
| CHROMAS's own results (segmentation, registration, per-frame data) | `<CHROMAS output>/<dataset>.zarr` (Zarr, written by CHROMAS) | none; the extra steps (slice, grouping, motor units, QC video, areas again) read it |
| Measurements: areas, positions, focus, quality checks | `processed/chromas_export/<dataset>/` (Parquet, plus `info.json` and `run_info.json`: how it was made) | **DuckDB** `processed/gl_chromas.duckdb` is a working copy for fast plots; **Restore CHROMAS result** (after Remove from Dashboard) rebuilds it, so a broken database loses nothing |
| Activation results | `processed/chromas_activation/<dataset>/` (Parquet, `summary.json`) | the summary also records the pixels per mm and settings that analysis used |
| Pixels per mm | `processed/recordings/<original video>.json` only (set in card 3 of the **2 Datasets** tab for any video, or in card 1 for a video that has none yet) | read by every tab; nothing else stores it |
| Run settings that work for a video: focus threshold, min chunk, min. territory area, border, mask widening | the same `processed/recordings/<original video>.json` (`chromas_run`) | filled into card 1 (Run CHROMAS) and card 5 (Measure areas again) |
| Each tab's settings for a dataset | `processed/settings/<dataset>/<tab>.json` only | a tab with nothing saved uses its defaults |
| Record of a download, an Analyse or a slice run | `processed/exports/<dataset>/<time>_<tab>/` (`settings.json` and the files) | snapshots: written once, never changed |
| Data for a collaborator | made on request: `processed/shared/*.zip` (CSV, PNG, README, `settings.csv`) | a copy; make it again after a change |

**Rules of thumb**
- Change a value only where it lives (the dashboard does this for you): never edit a copy such as the database, a
  snapshot or a shared zip.
- To move a dataset to another computer, use **Send to another computer** and **Add from another computer** under the
  Datasets table (see *Moving datasets to another computer*).
- Older places that held pixels per mm (a dataset's `calibration.json`, the value inside an Activation summary) are
  no longer read; their values were checked and are in the recording files.
- `processed/gl_chromatophore.duckdb` belongs to the Signal add-on (Part 2); it is made from the videos in `videos/` by
  `main.py` and can be made again the same way.

## Saved parameters

The dashboard saves its parameters as JSON (see `params_store.py`), each with what it describes:

- **Pixels per mm belongs to the original recording**: `processed/recordings/<original video>.json`. Every dataset made
  from that video (cropped copies, re-runs) uses it, on every tab; a crop keeps the pixel size, and the dashboard finds
  a copy's original through its record in `processed/video_prep/`. Changing it keeps the earlier values in `history`.
  It is entered on the **2 Datasets** tab: in card 3, where you choose the **original video** (every video of the
  CHROMAS data folder is listed with its value and how many datasets use it, including videos with no dataset yet), or
  in card 1 for a video that has no value yet (saved when its run starts; a video that has one shows it read-only);
  the Chromatophores, Activation and Advanced Analytics tabs only show it. A change is deliberate: typing a value only proposes it, with the old and new value and the datasets that share the
  video, and nothing changes until **Set** is pressed. Every open tab (and every other browser window of the dashboard)
  then shows the new value at once, and Activation results analysed with another value say so until analysed again
  (`ppm_control.py`).
- **Each tab's current settings per dataset**: `processed/settings/<dataset>/<tab>.json` (Chromatophores, Activation,
  Advanced Analytics). Saved as you change them and restored when you choose the dataset again; **Reset to defaults** puts the
  defaults back (pixels per mm is not reset).
- **A snapshot with every result**: `processed/exports/<dataset>/<date-time>_<tab>/settings.json` plus a copy of the
  files, written on every download from the Advanced Analytics tab and every **Analyse dataset** on the Activation tab. It
  holds the exact values, the definitions in force (for example how duration is measured), pixels per mm and where it
  came from, and the code version. Snapshots are never changed afterwards. The Advanced Analytics tab's table also carries its
  settings in extra columns, so the numbers stay tied to their settings when the CSV is passed on.

Every file has a `version` field so later versions of the dashboard can read older files.

