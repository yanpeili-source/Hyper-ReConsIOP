# Hyper-ReConsIOP: PACE-OCI inference and maps for Lake Erie

- **`model.py`**: defines the Hyper-ReConsIOP network.
- **`inference_for_PACE.py`**: reads PACE-OCI Level-2 Rrs files (`.nc`), screens and interpolates the
  spectra, runs the model, and saves the predicted a_phy(440), a_NAP(440), a_CDOM(440), Chl-a, and TSS
  of each scene as a CSV file. 
- **`plot_PACE_maps.py`**: reads the CSV files in `results/csv/` and plots the maps
  (`results/erie_maps.png`). 
- **`requirements.txt`**: required Python packages.
- **`data/`**: pure-water optical properties and the basemap.
- **`results/`**: predictions and maps for 2025-06-11, 2025-08-14, and 2025-10-03.
