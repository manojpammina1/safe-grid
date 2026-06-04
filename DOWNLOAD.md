# Data download reference

The three smart-grid datasets used in this project are hosted by Kaggle, UCI,
and Mendeley respectively. They are **not** included in this repository
because (a) the Kaggle datasets have redistribution restrictions and (b)
the UCI Household file alone is 133 MB. The notebook reads the
**pre-aligned daily CSVs** in `legacy/v1_data/aligned/` (bundled, ~1.2 MB total) and
does not need the raw files for routine reproduction. Raw files are only
required if you want to regenerate `legacy/v1_data/aligned/*.csv` via
`align_all(overwrite=True)`.

If you do want the raw sources, follow the steps below.

---

## 1. Files needed by this project

Place these three files in `data/raw/` (filenames must match exactly — the
loaders in `dataset_alignment.py` look for them by name):

| File in `data/raw/` | Size | Rows | Resolution | Used by |
| --- | ---: | ---: | --- | --- |
| `victoria_demand.csv`     | 238 KB | 2,106 | Daily | `load_victoria()` |
| `household_power.txt`     | 133 MB | 2,075,259 | Minute | `load_household()` |
| `panama_continuous.csv`   | 10 MB  | 48,048 | Hourly | `load_panama()` |

**Total: ~143 MB.**

After placing the files, regenerate the aligned daily CSVs:

```bash
python -c "from dataset_alignment import align_all; align_all(overwrite=True)"
```

This rewrites `legacy/v1_data/aligned/{victoria,household,panama}_daily.csv`.

---

## 2. Source URLs

### 2.1 Victoria (Australia) daily electricity demand

**Primary URL:** https://www.kaggle.com/datasets/aramacus/electricity-demand-in-victoria-australia

- File on Kaggle: `complete_dataset.csv`
- A free Kaggle account is required.
- Rename to `victoria_demand.csv` after download.

### 2.2 UCI Household Electric Power Consumption

**Primary URL:** https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

- Direct download (no auth):
  https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip
- Unzip; the file inside is `household_power_consumption.txt` (semicolon-separated, 133 MB).
- Rename to `household_power.txt` after extraction.

### 2.3 Panama short-term load forecasting (Madrigal et al., 2021)

**Primary URL (Kaggle):** https://www.kaggle.com/datasets/saurabhshahane/electricity-load-forecasting

- File on Kaggle: `continuous dataset.csv` (note the space).
- Rename to `panama_continuous.csv` after download.

**Alternate URL (Mendeley DOI):** https://data.mendeley.com/datasets/byx7sztj59/1

- The same Madrigal et al. dataset; download `continuous dataset.csv`.
- Rename to `panama_continuous.csv`.

---

## 3. Two ways to download

### Option A — Kaggle CLI + curl (recommended for reproducibility)

```bash
pip install kaggle
# Configure: place kaggle.json (from your Kaggle account "Settings >
# API > Create New Token") at ~/.kaggle/kaggle.json  (chmod 600 on Linux/macOS).

mkdir -p data/raw && cd data/raw

# Victoria
kaggle datasets download -d aramacus/electricity-demand-in-victoria-australia
unzip electricity-demand-in-victoria-australia.zip
mv complete_dataset.csv victoria_demand.csv
rm electricity-demand-in-victoria-australia.zip

# UCI Household (no Kaggle auth needed)
curl -L -o household.zip "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
unzip household.zip
mv household_power_consumption.txt household_power.txt
rm household.zip

# Panama
kaggle datasets download -d saurabhshahane/electricity-load-forecasting
unzip electricity-load-forecasting.zip
mv "continuous dataset.csv" panama_continuous.csv
rm electricity-load-forecasting.zip test_dataframes.xlsx train_dataframes.xlsx "weekly pre-dispatch forecast.csv"

cd ../..
```

### Option A (Windows PowerShell)

```powershell
pip install kaggle
# Place kaggle.json at $env:USERPROFILE\.kaggle\kaggle.json

New-Item -ItemType Directory -Force data\raw | Out-Null
Set-Location data\raw

# Victoria
kaggle datasets download -d aramacus/electricity-demand-in-victoria-australia
Expand-Archive .\electricity-demand-in-victoria-australia.zip -DestinationPath . -Force
Rename-Item complete_dataset.csv victoria_demand.csv
Remove-Item electricity-demand-in-victoria-australia.zip

# UCI Household
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip" -OutFile household.zip
Expand-Archive .\household.zip -DestinationPath . -Force
Rename-Item household_power_consumption.txt household_power.txt
Remove-Item household.zip

# Panama
kaggle datasets download -d saurabhshahane/electricity-load-forecasting
Expand-Archive .\electricity-load-forecasting.zip -DestinationPath . -Force
Rename-Item "continuous dataset.csv" panama_continuous.csv
Remove-Item electricity-load-forecasting.zip, test_dataframes.xlsx, train_dataframes.xlsx, "weekly pre-dispatch forecast.csv" -ErrorAction SilentlyContinue

Set-Location ..\..
```

### Option B — Manual download

1. Create the directory `data/raw/` in the project root.
2. **Victoria:** log in to Kaggle, open the URL in §2.1, click **Download**,
   extract `complete_dataset.csv`, rename to `victoria_demand.csv`, place
   in `data/raw/`.
3. **UCI Household:** open the direct ZIP URL in §2.2 in a browser, save,
   extract `household_power_consumption.txt`, rename to `household_power.txt`,
   place in `data/raw/`.
4. **Panama:** log in to Kaggle, open the URL in §2.3, click **Download**,
   extract `continuous dataset.csv`, rename to `panama_continuous.csv`, place
   in `data/raw/`.

---

## 4. Verify the placement

```bash
python -c "
import os
need = ['data/raw/victoria_demand.csv',
        'data/raw/household_power.txt',
        'data/raw/panama_continuous.csv']
missing = [f for f in need if not os.path.exists(f)]
print('Missing:', missing) if missing else print('All three raw files present.')
"
```

Then regenerate the aligned CSVs:

```bash
python -c "from dataset_alignment import align_all; align_all(overwrite=True)"
```

Expected output:

```
  wrote data\aligned\victoria_daily.csv  (2103 rows)
  wrote data\aligned\household_daily.csv (1430 rows)
  wrote data\aligned\panama_daily.csv    (2000 rows)
```

---

## 5. Licensing

Redistribute responsibly. The three datasets are governed by their
respective licenses:

| Dataset | License / Terms |
| --- | --- |
| Victoria daily electricity demand (Kaggle) | Per the dataset's Kaggle page; redistribution requires checking the dataset owner's terms. |
| UCI Household Electric Power Consumption | Citable as Hebrail & Berard (2012); research-use permitted under UCI ML Repository terms. |
| Panama short-term load (Mendeley DOI: 10.17632/byx7sztj59.1) | Madrigal et al. (2021); cite the Mendeley DOI when used. |

This repository redistributes only the **derived daily aggregates** in
`legacy/v1_data/aligned/`, which are transformations of the raw sources and not the
raw files themselves.

---

## 6. Re-citing the sources in your work

```bibtex
@misc{aramacus_victoria_demand,
  title  = {Electricity Demand in Victoria, Australia},
  author = {Aramacus},
  year   = {2020},
  howpublished = {\url{https://www.kaggle.com/datasets/aramacus/electricity-demand-in-victoria-australia}},
}

@misc{hebrail_household_2012,
  title  = {Individual Household Electric Power Consumption Data Set},
  author = {Hebrail, Georges and Berard, Alice},
  year   = {2012},
  howpublished = {UCI Machine Learning Repository},
}

@article{madrigal_panama_2021,
  title   = {Power demand forecasting using a hybrid model based on Wavelet
             Transform, CNN, and BiLSTM},
  author  = {Madrigal, Eduardo and others},
  journal = {IEEE Access},
  volume  = {9},
  pages   = {116852--116861},
  year    = {2021},
}
```
