from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import display

PROJECT = Path.cwd()
# If both inputs are next to the notebook, use that folder.
if (Path.cwd() / "Standard_Sorted_Coordinates.csv").is_file() and (Path.cwd() / "Imag_03_Spot.jpg").is_file():
    PROJECT = Path.cwd()
POINTS_FILE = PROJECT / "Standard_Sorted_Coordinates.csv"
IMAGE_FILE = PROJECT / "Imag_03_Spot.jpg"
OUTPUT = PROJECT / "rectification_results"
OUTPUT.mkdir(parents=True, exist_ok=True)

PIXEL_SIZE = 10.0  # meter
ROI_SIZE = 300
CHECK_IDS = [2, 7, 14, 25, 29, 34, 36, 40]
IMAGE_INDEX_BASE = 0
VECTOR_SCALE = 20

# Full-image processing is supplementary and disabled by default.
BLOCK_ROWS = 32
RUN_FULL_IMAGE = True

# %%
points = pd.read_csv(POINTS_FILE)
points.columns = points.columns.str.strip()
required = ["Point_ID", "Column", "Row", "X", "Y"]
if not set(required).issubset(points.columns):
    raise ValueError(f"Required columns: {required}")
points[required] = points[required].apply(pd.to_numeric, errors="raise")
if len(points) != 38 or points.Point_ID.duplicated().any():
    raise ValueError("Expected 38 unique points")
if not np.isfinite(points[required].to_numpy()).all():
    raise ValueError("Non-finite point coordinates")

points[["Column", "Row"]] = points[["Column", "Row"]] - IMAGE_INDEX_BASE
with Image.open(IMAGE_FILE) as source:
    image = np.array(source)
if image.dtype != np.uint8 or image.ndim not in (2, 3):
    raise ValueError("Expected an 8-bit grayscale or RGB image")
height, width = image.shape[:2]
if (width, height) != (6000, 6000):
    print("Warning: image size differs from assignment:", width, height)

check = points.loc[points.Point_ID.isin(CHECK_IDS)].copy()
control = points.loc[~points.Point_ID.isin(CHECK_IDS)].copy()
if len(check) != 8 or len(control) != 30:
    raise ValueError("Expected 30 GCP and 8 ICP")

ground_g = control[["X", "Y"]].to_numpy(dtype=float)
ground_i = check[["X", "Y"]].to_numpy(dtype=float)
pixel_g = control[["Column", "Row"]].to_numpy(dtype=float)
pixel_i = check[["Column", "Row"]].to_numpy(dtype=float)
if not ((points.Column.between(0, width-1)) &
        (points.Row.between(0, height-1))).all():
    raise ValueError("Image point outside source; check indexing convention")
print(f"GCP: {len(control)} | ICP: {len(check)} | Image: {width} x {height}")

# %%
def save_figure(fig, name):
    fig.savefig(OUTPUT / name, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 9))
ax.imshow(image, cmap="gray", origin="upper")
ax.scatter(*pixel_g.T, c="lime", s=30, label="GCP")
ax.scatter(*pixel_i.T, c="red", marker="x", s=45, label="ICP")
for p in points.itertuples():
    ax.annotate(str(p.Point_ID), (p.Column, p.Row), xytext=(4, 4),
                textcoords="offset points", color="yellow", fontsize=8)
ax.set(title="Control and check points", xlabel="Column (px)", ylabel="Row (px)")
ax.legend()
save_figure(fig, "ICP_GCP_Positioning.png")

# %%
def affine_matrix(xy):
    x, y = np.asarray(xy).T
    return np.column_stack((np.ones(len(x)), x, y))

A_back = affine_matrix(pixel_g)
coef_back = np.linalg.lstsq(A_back, ground_g, rcond=None)[0]
if np.linalg.matrix_rank(A_back) < 3:
    raise ValueError("Degenerate control point distribution")

corners = np.array([[0, 0], [width-1, 0],
                    [width-1, height-1], [0, height-1]])
footprint = affine_matrix(corners) @ coef_back
xmin, ymin = np.floor(footprint.min(axis=0) / PIXEL_SIZE) * PIXEL_SIZE
xmax, ymax = np.ceil(footprint.max(axis=0) / PIXEL_SIZE) * PIXEL_SIZE
ncols = int(round((xmax-xmin) / PIXEL_SIZE))
nrows = int(round((ymax-ymin) / PIXEL_SIZE))
print("Backward affine coefficients:\n", coef_back)
corner_table = pd.DataFrame(footprint, columns=["X_m", "Y_m"],
                            index=["C1", "C2", "C3", "C4"])
display(corner_table)
corner_table.to_csv(OUTPUT / "Image_Corners.csv")
print(f"Bounds: {xmin}, {ymin}, {xmax}, {ymax}")
print(f"Ground grid: {ncols} columns x {nrows} rows")

fig, ax = plt.subplots(figsize=(7, 7))
closed = np.vstack((footprint, footprint[0]))
ax.plot(*closed.T, "o--", label="Footprint")
ax.scatter(*ground_g.T, s=20, label="GCP")
ax.scatter(*ground_i.T, marker="x", label="ICP")
for name, pos in zip(corner_table.index, footprint):
    ax.annotate(name, pos)
ax.set(xlabel="X (m)", ylabel="Y (m)", title="Image footprint")
ax.set_aspect("equal")
ax.legend()
save_figure(fig, "Image_Footprint.png")

# %%
def residual_table(ids, observed, predicted):
    dx, dy = (observed - predicted).T
    return pd.DataFrame({"Point_ID": np.asarray(ids), "dx": dx, "dy": dy,
                         "dr": np.hypot(dx, dy),
                         "theta_deg": np.degrees(np.arctan2(dy, dx))})

def rmse(table):
    return float(np.sqrt(np.mean(table["dr"] ** 2)))

def plot_vectors(observed, table, title, filename, unit, image_axis=False):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(*observed.T, s=22, label="Observed point")
    ax.quiver(*observed.T, table.dx * VECTOR_SCALE, table.dy * VECTOR_SCALE,
              angles="xy", scale_units="xy", scale=1, color="red")
    for pos, pid in zip(observed, table.Point_ID):
        ax.annotate(str(pid), pos, fontsize=8)
    ax.set(title=title, xlabel=f"X ({unit})", ylabel=f"Y ({unit})")
    ax.set_aspect("equal")
    if image_axis:
        ax.invert_yaxis()
    ax.grid(alpha=.3)
    ax.legend()
    save_figure(fig, filename)

for label, ids, pixels, ground in [("GCP", control.Point_ID, pixel_g, ground_g),
                                    ("ICP", check.Point_ID, pixel_i, ground_i)]:
    table = residual_table(ids, ground, affine_matrix(pixels) @ coef_back)
    print(f"Backward affine / {label}: RMSE = {rmse(table):.4f} m")
    table.to_csv(OUTPUT / f"BackwardAffine_{label}_residuals_m.csv", index=False)
    plot_vectors(ground, table, f"Backward affine - {label}",
                 f"BackwardAffine_{label}_ErrorVectors.png", "m")

# %%
center = ground_g.mean(axis=0)
length_scale = np.max(np.ptp(ground_g, axis=0))
if length_scale <= 0:
    raise ValueError("Invalid ground point extent")

def normalize(xy):
    return (np.asarray(xy, dtype=float) - center) / length_scale

def polynomial_matrix(uv):
    u, v = uv.T
    return np.column_stack((np.ones(len(u)), u, v, u*u, u*v, v*v))

def fit(A, L):
    coefficients, _, rank, _ = np.linalg.lstsq(A, L, rcond=None)
    if rank < A.shape[1]:
        raise ValueError("Design matrix is rank deficient")
    return coefficients

uv_g = normalize(ground_g)
print("Normalization center:", center, "scale:", length_scale)

# %%
def similarity_matrix(uv, sign):
    u, v = uv.T
    one, zero = np.ones(len(u)), np.zeros(len(u))
    ax = np.column_stack((u, v, one, zero))
    ay = np.column_stack((sign*v, -sign*u, zero, one))
    return np.vstack((ax, ay))

similarity_options = []
for sign in (1, -1):
    A = similarity_matrix(uv_g, sign)
    L = np.concatenate((pixel_g[:, 0], pixel_g[:, 1]))
    p = fit(A, L)
    score = np.mean((A @ p - L)**2)
    similarity_options.append((score, sign, p))
_, similarity_sign, similarity_coef = min(similarity_options, key=lambda item: item[0])

def predict_conformal(xy):
    result = similarity_matrix(normalize(xy), similarity_sign) @ similarity_coef
    return result.reshape(2, -1).T

print("Conformal coefficients:", similarity_coef, "sign:", similarity_sign)

# %%
coef_aff = fit(affine_matrix(uv_g), pixel_g)

def predict_affine(xy):
    return affine_matrix(normalize(xy)) @ coef_aff

print("Forward affine:\n", coef_aff)

# %%
coef_poly = fit(polynomial_matrix(uv_g), pixel_g)

def predict_polynomial(xy):
    return polynomial_matrix(normalize(xy)) @ coef_poly

print("Polynomial degree 2:\n", coef_poly)

# %%
def projective_matrix(uv, pixels):
    u, v = uv.T
    x, y = pixels.T

    one = np.ones(len(u))
    zero = np.zeros(len(u))

    Ax = np.column_stack((
        u, v, one,
        zero, zero, zero,
        -u*x, -v*x
    ))

    Ay = np.column_stack((
        zero, zero, zero,
        u, v, one,
        -u*y, -v*y
    ))

    return np.vstack((Ax, Ay))


# Design matrix and observation vector
A_proj = projective_matrix(uv_g, pixel_g)

L_proj = np.concatenate((
    pixel_g[:, 0],
    pixel_g[:, 1]
))

# Least squares estimation
coef_proj = fit(A_proj, L_proj)


# Forward Projective prediction
def predict_projective(xy):

    u, v = normalize(xy).T

    a1, a2, a3, b1, b2, b3, c1, c2 = coef_proj

    denominator = 1 + c1*u + c2*v

    x = np.full(len(u), np.nan)
    y = np.full(len(u), np.nan)

    valid = np.abs(denominator) > 1e-10

    np.divide(
        a1*u + a2*v + a3,
        denominator,
        out=x,
        where=valid
    )

    np.divide(
        b1*u + b2*v + b3,
        denominator,
        out=y,
        where=valid
    )

    return np.column_stack((x, y))


# Print model coefficients
print("Forward 2D Projective coefficients:")

for name, value in zip(
    ["a1", "a2", "a3", "b1", "b2", "b3", "c1", "c2"],
    coef_proj
):
    print(f"{name} = {value:.10f}")

# %%
models = {
    "Conformal": predict_conformal,
    "Affine": predict_affine,
    "Projective": predict_projective,
    "Polynomial2": predict_polynomial
}
summary = []
for name, predict in models.items():
    scores = {}
    for label, ids, ground, pixels in [("GCP", control.Point_ID, ground_g, pixel_g),
                                        ("ICP", check.Point_ID, ground_i, pixel_i)]:
        predicted = predict(ground)
        table = residual_table(ids, pixels, predicted)
        table.to_csv(OUTPUT / f"{name}_{label}_residuals_px.csv", index=False)
        scores[label] = rmse(table) if np.isfinite(predicted).all() else np.inf
        if np.isfinite(predicted).all():
            plot_vectors(pixels, table, f"{name} - {label}",
                         f"{name}_{label}_ErrorVectors.png", "px", True)
    summary.append({"Model": name, "GCP_RMSE_px": scores["GCP"],
                    "ICP_RMSE_px": scores["ICP"]})
comparison = pd.DataFrame(summary)
comparison["Parameters"] = comparison["Model"].map(
    {"Conformal": 4, "Affine": 6, "Projective": 8, "Polynomial2": 12})
comparison = comparison.sort_values("ICP_RMSE_px").reset_index(drop=True)
comparison.to_csv(OUTPUT / "Model_Comparison.csv", index=False)
display(comparison)
eligible = comparison.loc[np.isfinite(comparison[["GCP_RMSE_px", "ICP_RMSE_px"]]).all(axis=1)]
if eligible.empty:
    raise ValueError("No valid model")
best_name = eligible.iloc[0].Model
best_model = models[best_name]
print("Selected model:", best_name)

# %%
if min(ncols, nrows) < ROI_SIZE:
    raise ValueError("Ground grid is smaller than requested ROI")

grid_col = (ground_g[:, 0] - xmin) / PIXEL_SIZE
grid_row = (ymax - ground_g[:, 1]) / PIXEL_SIZE
# Candidate starts: each GCP can lie near an edge or at the center.
def starts(values, size):
    raw = np.concatenate([np.floor(values), np.floor(values)-ROI_SIZE+1,
                          np.floor(values-ROI_SIZE/2)])
    return np.unique(np.clip(raw.astype(int), 0, size-ROI_SIZE))

candidates = []
for r in starts(grid_row, nrows):
    for col in starts(grid_col, ncols):
        inside = ((grid_col >= col) & (grid_col < col+ROI_SIZE) &
                  (grid_row >= r) & (grid_row < r+ROI_SIZE))
        mid = np.array([xmin+(col+ROI_SIZE/2)*PIXEL_SIZE,
                        ymax-(r+ROI_SIZE/2)*PIXEL_SIZE])
        near = np.sort(np.linalg.norm(ground_g-mid, axis=1))[:3].sum()
        candidates.append((-int(inside.sum()), near, r, col))

# Prefer candidates whose coarse sampling maps into the source image.
for neg_count, _, row0, col0 in sorted(candidates):
    test = np.linspace(0.5, ROI_SIZE-0.5, 5)
    tx, ty = np.meshgrid(xmin+(col0+test)*PIXEL_SIZE,
                         ymax-(row0+test)*PIXEL_SIZE)
    probe = best_model(np.column_stack((tx.ravel(), ty.ravel())))
    if (np.isfinite(probe).all() and
        ((probe[:,0] >= 0) & (probe[:,0] < width-1) &
         (probe[:,1] >= 0) & (probe[:,1] < height-1)).all()):
        break
else:
    raise ValueError("No suitable ROI found; inspect selected model and points")

left = xmin + col0*PIXEL_SIZE
top = ymax - row0*PIXEL_SIZE
x_centers = xmin + (col0 + np.arange(ROI_SIZE)+0.5)*PIXEL_SIZE
y_centers = ymax - (row0 + np.arange(ROI_SIZE)+0.5)*PIXEL_SIZE
GX, GY = np.meshgrid(x_centers, y_centers)
query = np.column_stack((GX.ravel(), GY.ravel()))
print(f"ROI row={row0}, col={col0}, control count={-neg_count}")
print(f"ROI left={left}, top={top}")
inside_roi = ((grid_col >= col0) & (grid_col < col0+ROI_SIZE) &
              (grid_row >= row0) & (grid_row < row0+ROI_SIZE))
roi_ids = control.loc[inside_roi, "Point_ID"].tolist()
display(pd.DataFrame([{
    "row0": row0, "col0": col0, "rows": ROI_SIZE, "columns": ROI_SIZE,
    "Xmin": left, "Xmax": left+ROI_SIZE*PIXEL_SIZE,
    "Ymin": top-ROI_SIZE*PIXEL_SIZE, "Ymax": top,
    "pixel_size_m": PIXEL_SIZE, "GCP_IDs": ", ".join(map(str, roi_ids))
}]))
pd.DataFrame([{
    "row0": row0, "col0": col0, "rows": ROI_SIZE, "columns": ROI_SIZE,
    "Xmin": left, "Xmax": left+ROI_SIZE*PIXEL_SIZE,
    "Ymin": top-ROI_SIZE*PIXEL_SIZE, "Ymax": top,
    "pixel_size_m": PIXEL_SIZE, "GCP_IDs": ", ".join(map(str, roi_ids))
}]).to_csv(OUTPUT / "ROI_Metadata.csv", index=False)
if -neg_count < 3:
    print("Warning: fewer than 3 GCP inside ROI; justify nearby control coverage.")

from matplotlib.patches import Rectangle
fig, ax = plt.subplots(figsize=(7, 7))
ax.plot(*closed.T, "--", label="Footprint")
ax.scatter(*ground_g.T, s=25, label="GCP")
ax.scatter(*ground_i.T, marker="x", label="ICP")
ax.add_patch(Rectangle((left, top-ROI_SIZE*PIXEL_SIZE),
                       ROI_SIZE*PIXEL_SIZE, ROI_SIZE*PIXEL_SIZE,
                       fill=False, edgecolor="red", linewidth=2, label="ROI"))
ax.set_aspect("equal")
ax.set(xlabel="X (m)", ylabel="Y (m)", title="Selected ground ROI")
ax.legend()
save_figure(fig, "ROI_Location.png")

# %%
def bilinear(source, positions):
    x, y = positions.T  # column, row in original image
    h, w = source.shape[:2]
    valid = (np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0) &
             (x <= w-1) & (y <= h-1))
    result = np.zeros((len(x),) + source.shape[2:], dtype=float)
    x, y = x[valid], y[valid]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0+1, w-1), np.minimum(y0+1, h-1)
    dx, dy = x-x0, y-y0
    DN00 = source[y0, x0].astype(float)
    DN10 = source[y0, x1].astype(float)
    DN01 = source[y1, x0].astype(float)
    DN11 = source[y1, x1].astype(float)
    if source.ndim == 3:
        dx, dy = dx[:, None], dy[:, None]
    result[valid] = ((1-dx)*(1-dy)*DN00 + dx*(1-dy)*DN10 +
                     (1-dx)*dy*DN01 + dx*dy*DN11)
    return result, valid

# One window-based rectification function for both ROI and full image.
def rectify_window(row_start, col_start, rows, cols, predictor,
                   keep_positions=False, progress=False):
    if not (rows > 0 and cols > 0 and
            0 <= row_start <= nrows-rows and
            0 <= col_start <= ncols-cols):
        raise ValueError("Invalid window in the ground grid")
    raster = np.zeros((rows, cols) + image.shape[2:], dtype=np.uint8)
    mask = np.zeros((rows, cols), dtype=bool)
    positions = np.empty((rows, cols, 2), dtype=float) if keep_positions else None

    # Absolute grid indices keep all windows on exactly the same 10 m grid.
    x = xmin + (col_start + np.arange(cols) + 0.5) * PIXEL_SIZE
    for start in range(0, rows, BLOCK_ROWS):
        end = min(start + BLOCK_ROWS, rows)
        y = ymax - (row_start + np.arange(start, end) + 0.5) * PIXEL_SIZE
        XX, YY = np.meshgrid(x, y)
        ground_xy = np.column_stack((XX.ravel(), YY.ravel()))

        # Map ground pixel centers to the full original source image.
        image_xy = predictor(ground_xy)
        dn, valid = bilinear(image, image_xy)
        raster[start:end] = np.clip(np.rint(dn), 0, 255).astype(np.uint8).reshape(
            (end-start, cols) + image.shape[2:])
        mask[start:end] = valid.reshape(end-start, cols)
        if keep_positions:
            positions[start:end] = image_xy.reshape(end-start, cols, 2)
        if progress and (start % (10*BLOCK_ROWS) == 0 or end == rows):
            print(f"Rows processed: {end}/{rows}")
    return raster, mask, positions

def save_georeferenced(raster, filename, row_start, col_start):
    # World file gives the center of the upper-left pixel; no CRS is assumed.
    path = OUTPUT / filename
    Image.fromarray(raster).save(path)
    world = [PIXEL_SIZE, 0, 0, -PIXEL_SIZE,
             xmin+(col_start+0.5)*PIXEL_SIZE,
             ymax-(row_start+0.5)*PIXEL_SIZE]
    path.with_suffix(".pgw").write_text("\n".join(map(str, world))+"\n")

# Baseline: geometric rectification alone, with no point-wise correction.
base_image, base_mask, base_grid = rectify_window(
    row0, col0, ROI_SIZE, ROI_SIZE, best_model, keep_positions=True)
base_positions = base_grid.reshape(-1, 2)
save_georeferenced(base_image, "Rectified_ROI_Bilinear.png", row0, col0)
Image.fromarray(base_mask.astype(np.uint8)*255).save(OUTPUT / "ROI_Bilinear_ValidMask.png")
print("Selected model:", best_name)
print("ROI shape:", base_image.shape, "| Valid pixels:", base_mask.sum())
if not base_mask.all():
    print("Warning: invalid source samples exist; consult validity mask.")

# Demonstrate one ground pixel and independently check its DN.
r = c = ROI_SIZE // 2
x, y = base_grid[r, c]
print("Ground center (X,Y):", GX[r,c], GY[r,c])
print("Forward image (column,row):", x, y)
if base_mask[r,c]:
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    x1, y1 = min(x0+1, width-1), min(y0+1, height-1)
    dx, dy = x-x0, y-y0
    neighbors = np.array([image[y0,x0], image[y0,x1], image[y1,x0], image[y1,x1]], dtype=float)
    weights = np.array([(1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy])
    expected = np.tensordot(weights, neighbors, axes=1)
    print("Four original DNs:", neighbors)
    print("Bilinear weights:", weights)
    print("Interpolated DN:", expected)
    print("Ground pixel DN:", base_image[r,c])
    np.testing.assert_array_equal(np.clip(np.rint(expected),0,255).astype(np.uint8), base_image[r,c])
else:
    print("Center pixel is outside the original image.")

# %%
gcp_residuals = pixel_g - best_model(ground_g)

def idw(query_xy, reference_xy, residuals, k=3):
    distances = np.linalg.norm(query_xy[:,None,:] - reference_xy[None,:,:], axis=2)
    indices = np.argsort(distances, axis=1)[:, :k]
    near = np.take_along_axis(distances, indices, axis=1)
    local = residuals[indices]
    weights = 1.0 / np.maximum(near, 1e-12)
    result = np.sum(local*weights[:,:,None], axis=1) / weights.sum(axis=1)[:,None]
    exact = near[:,0] == 0
    result[exact] = local[exact,0]
    return result

def corrected_predict(xy):
    return best_model(xy) + idw(xy, ground_g, gcp_residuals)


# Same target window, same sampling function; only predictor changes.
corrected_image, corrected_mask, corrected_grid = rectify_window(
    row0, col0, ROI_SIZE, ROI_SIZE, corrected_predict, keep_positions=True)
corrected_positions = corrected_grid.reshape(-1, 2)
save_georeferenced(corrected_image, "Rectified_ROI_IDW_Bilinear.png", row0, col0)
Image.fromarray(corrected_mask.astype(np.uint8)*255).save(OUTPUT / "ROI_IDW_ValidMask.png")

assert base_image.shape == corrected_image.shape
assert base_image.shape[:2] == (ROI_SIZE, ROI_SIZE)
print("Valid pixels before IDW:", base_mask.sum(), "/", ROI_SIZE**2)
print("Valid pixels after IDW:", corrected_mask.sum(), "/", ROI_SIZE**2)
if not corrected_mask.all():
    print("Warning: invalid source samples exist; consult validity mask.")

# %%
def center_outline(grid):
    # Closed perimeter of outermost pixel centers (not pixel outer edges).
    boundary = np.vstack((grid[0], grid[1:, -1],
                          grid[-1, -2::-1], grid[-2:0:-1, 0], grid[0, 0]))
    return boundary

edge_base = center_outline(base_grid)
edge_idw = center_outline(corrected_grid)
finite = np.vstack((edge_base, edge_idw))
finite = finite[np.isfinite(finite).all(axis=1)]
if not len(finite):
    raise ValueError("No finite source coordinates in ROI perimeter")

# Display-only native pixel crop; no resizing or masking.
margin = 10
x0 = max(0, int(np.floor(finite[:,0].min()))-margin)
x1 = min(width, int(np.ceil(finite[:,0].max()))+margin+1)
y0 = max(0, int(np.floor(finite[:,1].min()))-margin)
y1 = min(height, int(np.ceil(finite[:,1].max()))+margin+1)
if x1 <= x0 or y1 <= y0:
    raise ValueError("ROI has no overlap with source image")
raw_crop = image[y0:y1, x0:x1]
Image.fromarray(raw_crop).save(OUTPUT / "Original_ROI.png")

# Shared display contrast for grayscale; no geometric scaling of stored images.
style = dict(cmap="gray", vmin=0, vmax=255, interpolation="nearest",
             origin="upper")
extent = (x0-0.5, x1-0.5, y1-0.5, y0-0.5)

fig, axes = plt.subplots(1, 3, figsize=(16, 6), layout="constrained")
axes[0].imshow(raw_crop, extent=extent, **style)
axes[0].plot(*edge_base.T, color="red", lw=1.5, label="Before IDW")
axes[0].plot(*edge_idw.T, color="gold", lw=1, linestyle="--", label="After IDW")
axes[0].set(xlim=(x0-0.5,x1-0.5), ylim=(y1-0.5,y0-0.5),
            title=f"A. Original source ({x1-x0} x {y1-y0} px)",
            xlabel="Source column (px)", ylabel="Source row (px)")
axes[0].legend(loc="upper right", fontsize=7)
axes[1].imshow(base_image, **style)
axes[2].imshow(corrected_image, **style)
axes[1].set_title("B. Geometric rectification (300 x 300)")
axes[2].set_title("C. Rectification + IDW (300 x 300)")
for ax in axes[1:]:
    ax.set(xlabel="Ground grid column (10 m/px)", ylabel="Ground grid row (10 m/px)")
for ax in axes:
    ax.set_aspect("equal")

# Model-derived correspondences; not independently measured tie points.
lo, hi, mid = ROI_SIZE//6, 5*ROI_SIZE//6, ROI_SIZE//2
locations = [(lo, lo), (lo, hi), (hi, hi), (hi, lo), (mid, mid)]
records = []
for label, (r, c) in zip("ABCDE", locations):
    bx, by = base_grid[r, c]
    ix, iy = corrected_grid[r, c]
    if np.isfinite([bx, by]).all():
        axes[0].plot(bx, by, "c+", markersize=10, markeredgewidth=1.5)
        axes[0].annotate(label, (bx, by), xytext=(4, 4),
                         textcoords="offset points", color="cyan", weight="bold")
    if np.isfinite([ix, iy]).all():
        axes[0].plot(ix, iy, marker="o", markersize=5, markerfacecolor="none",
                     markeredgecolor="gold", linestyle="none")
    for ax in axes[1:]:
        ax.plot(c, r, "c+", markersize=10, markeredgewidth=1.5)
        ax.annotate(label, (c, r), xytext=(4, 4),
                    textcoords="offset points", color="cyan", weight="bold")
    records.append({"Label": label, "ROI_row": r, "ROI_col": c,
                    "X_m": GX[r,c], "Y_m": GY[r,c],
                    "Source_col_before": bx, "Source_row_before": by,
                    "Source_col_after": ix, "Source_row_after": iy})
correspondences = pd.DataFrame(records)
correspondences.to_csv(OUTPUT / "ROI_Correspondences.csv", index=False)
display(correspondences.round(4))
save_figure(fig, "ROI_Comparison.png")

# Preserve separate before/after IDW comparison and full source location.
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, raster, title in zip(axes, [base_image, corrected_image],
                             ["Before IDW", "After IDW"]):
    ax.imshow(raster, **style)
    ax.set_title(title)
    ax.axis("off")
fig.tight_layout()
save_figure(fig, "ROI_Before_After_IDW.png")

fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(image, **style)
ax.plot(*edge_base.T, color="red", lw=2, label="Ground ROI mapped to source")
ax.set(xlabel="Column (px)", ylabel="Row (px)", title="Source location of selected ROI")
ax.legend()
save_figure(fig, "ROI_on_original_SPOT.png")

# %%
accuracy = []
for label, ids, ground, pixels in [("GCP", control.Point_ID, ground_g, pixel_g),
                                    ("ICP", check.Point_ID, ground_i, pixel_i)]:
    before = residual_table(ids, pixels, best_model(ground))
    after = residual_table(ids, pixels, corrected_predict(ground))
    accuracy.append({"Set": label, "Count": len(ids),
                     "RMSE_before_px": rmse(before), "RMSE_after_px": rmse(after)})
    after.to_csv(OUTPUT / f"IDW_{label}_residuals_px.csv", index=False)
    joined = before.merge(after, on="Point_ID", suffixes=("_before", "_after"))
    joined.to_csv(OUTPUT / f"IDW_{label}_Before_After.csv", index=False)
    plot_vectors(pixels, after, f"Point-wise correction - {label}",
                 f"IDW_{label}_ErrorVectors.png", "px", True)
accuracy = pd.DataFrame(accuracy)
accuracy.to_csv(OUTPUT / "IDW_Accuracy.csv", index=False)
display(accuracy)
icp = accuracy.loc[accuracy.Set == "ICP"].iloc[0]
if icp.RMSE_before_px > 0:
    print(f"ICP RMSE change: {100*(icp.RMSE_after_px/icp.RMSE_before_px-1):+.2f}%")

# Compare an independently calculated larger window, not a resized crop.
pad = 16
test_row = max(0, row0-pad)
test_col = max(0, col0-pad)
test_end_row = min(nrows, row0+ROI_SIZE+pad)
test_end_col = min(ncols, col0+ROI_SIZE+pad)
test_img, test_mask, _ = rectify_window(
    test_row, test_col, test_end_row-test_row, test_end_col-test_col,
    corrected_predict)
rr, cc = row0-test_row, col0-test_col
test_crop = test_img[rr:rr+ROI_SIZE, cc:cc+ROI_SIZE]
test_crop_mask = test_mask[rr:rr+ROI_SIZE, cc:cc+ROI_SIZE]
np.testing.assert_array_equal(test_crop_mask, corrected_mask)
diff = np.abs(test_crop.astype(np.int16)-corrected_image.astype(np.int16))
print("ROI matches larger-window crop exactly:", np.array_equal(test_crop, corrected_image))
print("Maximum DN difference:", int(diff.max()))
print("Number of differing pixels:",
      int(np.count_nonzero(np.any(diff != 0, axis=2) if diff.ndim == 3 else diff != 0)))
if diff.max() > 0:
    print("Warning: inspect numerical rounding or any window-dependent operations.")

# %%
if RUN_FULL_IMAGE:
    rectified_full, full_mask, _ = rectify_window(
        0, 0, nrows, ncols, corrected_predict, progress=True)

    save_georeferenced(
        rectified_full, "Rectified_FullImage_Bilinear.png", 0, 0)

    Image.fromarray(full_mask.astype(np.uint8)*255).save(
        OUTPUT / "FullImage_ValidMask.png")

    print("Selected model:", best_name)
    print("Output shape:", rectified_full.shape)
    print(f"Valid pixels: {100*full_mask.mean():.2f}%")

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(rectified_full, **style)
    ax.set_title("Rectified Full Image")
    ax.axis("off")
    save_figure(fig, "Rectified_FullImage_Display.png")

    roi_from_full = rectified_full[
        row0:row0+ROI_SIZE, col0:col0+ROI_SIZE]

    mask_from_full = full_mask[
        row0:row0+ROI_SIZE, col0:col0+ROI_SIZE]

    np.testing.assert_array_equal(mask_from_full, corrected_mask)

    difference = np.abs(
        roi_from_full.astype(np.int16) -
        corrected_image.astype(np.int16))

    print("Full-image crop exactly equals direct ROI:",
          np.array_equal(roi_from_full, corrected_image))

    print("Maximum DN difference:", int(difference.max()))

else:
    print("Optional full image skipped. Set RUN_FULL_IMAGE = True in cell 1 if needed.")
