# Remote sensing and geomatics in Python

**Reyhaneh Khodashenas** · University of Tehran

This portfolio collects work on hyperspectral imagery, satellite geometry, environmental monitoring, surface fitting and WebGIS. Numbers correspond to project briefs in my CV. The lettered entries explore different parts of the same project.

## 18 · Markazi Province WebGIS

[Map screenshot from the project report](18-markazi.png) · [Python raster processing](18-markazi-mosaic.py) · [OpenLayers viewer](18-markazi.html) · [Styles](18-markazi.css)

This team project combines satellite imagery with provincial boundaries, transport and water layers. The viewer supports drawing, measurement and GeoJSON export. The Python script stretches the RGB bands of two Landsat 9 scenes and mosaics them into a georeferenced display image.

* **Viewer:** Run `python -m http.server 8000 --bind 127.0.0.1` in this folder and open `http://127.0.0.1:8000/18-markazi.html`. The basemap and libraries require internet access. Additional layers require a local GeoServer with the `project_1` workspace, matching WMS layer names and cross-origin access for feature queries.
* **Mosaic:** Install `numpy` and `rasterio>=1.4`. Run `python 18-markazi-mosaic.py bands --prefixes A B` with files named `A_SR_B4.TIF`, `A_SR_B3.TIF`, `A_SR_B2.TIF` and the corresponding B files in the same CRS. The output is `markazi_mosaic_rgb.tif`. The revised script was checked on synthetic rasters. The original scenes and server configuration are excluded.

## 14 · 3D surface fitting

[Surface and residuals](14-surface.png) · [Parameter covariance](14-covariance.png) · [Python](14-surface-fitting.py) · [MATLAB](surface_fitting_14.m)

This team exercise fits a six-parameter quadratic surface and compares ordinary least squares, Cholesky factorization and Tikhonov regularization. The Python plots use 200 original observations. The fitted surface is effectively planar (`z ≈ 0.01x + 0.02y + 100`). The small residuals describe this sample only. The regularized covariance uses an approximate variance factor with 194 residual degrees of freedom for this sample.

Run `python 14-surface-fitting.py data_msc.mat` with a MAT file containing matching vectors `X`, `Y` and `z`. The script prints coefficients and saves both plots. The original MAT file is excluded.

## Notebook results

Open a notebook to inspect saved figures, tables and console output. The Python files contain the corresponding code cells. These are archived results from coursework and research, including collaborative work. They have not been regenerated for this repository. Local paths and notebook metadata have been cleaned. Raw imagery, private workbooks and research checkpoints are excluded.

| Study | Saved results | Python |
| --- | --- | --- |
| Natural hazards literature review · descriptive charts | [Notebook](03-hazards-review.ipynb) | [Source](03-hazards-review.py) |
| Two-date change detection · binary and multiclass maps, SVM | [Notebook](04-change-detection.ipynb) | [Source](04-change-detection.py) |
| Anomaly detection · global RX, local RX and K-means | [Notebook](05-anomaly-detection.ipynb) | [Source](05-anomaly-detection.py) |
| Spectral separability · Pavia University | [Notebook](06-spectral-reduction.ipynb) | [Source](06-spectral-reduction.py) |
| Weighted affine fit · estimating ground coordinates | [Notebook](07a-affine-estimation.ipynb) | [Source](07a-affine-estimation.py) |
| Affine validation · uncertainty and residuals | [Notebook](07b-affine-validation.ipynb) | [Source](07b-affine-validation.py) |
| SPOT rectification · resampling and check points | [Notebook](08-spot-rectification.ipynb) | [Source](08-spot-rectification.py) |
| RPC correction · affine adjustment and residuals | [Notebook](09-rpc-correction.ipynb) | [Source](09-rpc-correction.py) |
| Vegetation dynamics · filtering Sentinel-2 NDVI | [Notebook](11-ndvi-kalman.ipynb) | [Source](11-ndvi-kalman.py) |
| Spatial filters · frequency response | [Notebook](12a-filter-response.ipynb) | [Source](12a-filter-response.py) |
| Laplacian · spatial and frequency domains | [Notebook](12b-laplacian.ipynb) | [Source](12b-laplacian.py) |
| Gaussian noise · image quality | [Notebook](12c-gaussian-noise.ipynb) | [Source](12c-gaussian-noise.py) |
| Image transforms · 2D bases and reconstruction | [Notebook](12d-basis-functions.ipynb) | [Source](12d-basis-functions.py) |

## Flood mapping · research implementation

[Data loader](flood_data.py) · [Model](flood_models.py) · [Training](flood_training.py) · [Inference](flood_inference.py) · [Metrics](flood_metrics.py) · [Run configuration](flood_config.yaml)

This standalone implementation explores Sentinel-1 and Sentinel-2 fusion. It includes later additions to the research code. It is not an exact reconstruction of the historical model. No paper results or original checkpoints are bundled. The following commands generate synthetic inputs for testing only.

~~~bash
python flood_prepare_demo.py --root demo_data
python flood_run_all.py --index demo_data/index.csv --output demo_out --quick
~~~

## Local setup

Use a fresh virtual environment. Install the notebook packages with 'python -m pip install -r requirements.txt'. Open Jupyter Lab and run cells in order. Use a clean copy for reruns to preserve saved outputs. The flood pipeline additionally uses 'python -m pip install -r flood-requirements.txt'. Dependency versions are unpinned.

| File prefix | Expected inputs relative to the working directory |
| --- | --- |
| 03-hazards-review | Article Review Final Edition.xlsx and its Sheet1 CSV export |
| 04-change-detection | China_Change_Dataset.mat |
| 05-anomaly-detection | beach_hsi.npy and beach_mask.npy |
| 06-spectral-reduction | PaviaU.mat and PaviaU_gt.mat |
| 07a-affine-estimation | Embedded measurements |
| 07b-affine-validation | Embedded measurements |
| 08-spot-rectification | Standard_Sorted_Coordinates.csv and Imag_03_Spot.jpg |
| 09-rpc-correction | GCPsData.xlsx or GCPsData.txt, plus RPC.RPB |
| 11-ndvi-kalman | data/Sentinel2_NDVI_TimeSeries.csv and data/Sentinel2_Median_NDVI.tif |
| 12a-filter-response | Urban_Building_256x256.png and Gaussian_noise_256x256_8bit.png |
| 12b-laplacian | Urban_Building_256x256.png and Gaussian_noise_256x256_8bit.png |
| 12c-gaussian-noise | Urban_Building_256x256.png and Gaussian_noise_256x256_8bit.png |
| 12d-basis-functions | Generated basis matrices |

## Related team project

[Tehran urban change detection](https://github.com/ReyhanehKhodashenas2003/tehran-urban-change-detection) · multi-temporal Sentinel-2 data and geospatial quality control.
