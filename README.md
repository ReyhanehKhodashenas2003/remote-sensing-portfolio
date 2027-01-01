# Remote sensing and geomatics in Python

**Reyhaneh Khodashenas** · University of Tehran

This portfolio collects work on hyperspectral imagery, satellite geometry and environmental monitoring. Numbers correspond to project briefs in my CV. The lettered entries explore different parts of the same project.

## Reading the results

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
