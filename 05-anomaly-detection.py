import numpy as np
import matplotlib.pyplot as plt
import spectral as spy
from sklearn.cluster import KMeans
from scipy.linalg import pinv
from joblib import Parallel, delayed
import warnings

warnings.filterwarnings("ignore")

# %%
print("Loading data...")

img = np.load("beach_hsi.npy")
mask = (np.load("beach_mask.npy") > 0).astype(int)

H, W, B = img.shape

X = img.reshape(-1, B)
mask_flat = mask.ravel()

print("Image Shape :", img.shape)
print("Flattened X :", X.shape)

# %%
def normalize_map(score_map):

    p1 = np.percentile(score_map, 1)
    p99 = np.percentile(score_map, 99)

    return np.clip(
        (score_map - p1) / (p99 - p1 + 1e-10),
        0,
        1
    )


def compute_error_ratio(scores, gt_mask, threshold):

    pred = (scores >= threshold).astype(int)

    fp = np.sum((pred == 1) & (gt_mask == 0))
    fn = np.sum((pred == 0) & (gt_mask == 1))

    Np = len(gt_mask)

    error_ratio = ((fp + fn) / Np) * 100

    return error_ratio

# %%
print("\nRunning Global RX (Scratch)...")

mu = np.mean(X, axis=0)

cov = np.cov(X, rowvar=False)

inv_cov = pinv(cov)

diff = X - mu

rx_global = np.sum(
    (diff @ inv_cov) * diff,
    axis=1
)

rx_global = rx_global.reshape(H, W)

# %%
print("Running Global RX (SPy)...")

rx_spy = spy.rx(img)

print(
    "Mean Difference between Scratch RX and SPy RX:",
    np.mean(np.abs(rx_global - rx_spy))
)

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(normalize_map(np.log1p(rx_global)), cmap="jet")
plt.title("Scratch Global RX")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(normalize_map(np.log1p(rx_spy)), cmap="jet")
plt.title("SPy Global RX")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(normalize_map(np.abs(rx_global - rx_spy)), cmap="hot")
plt.title("Absolute Difference")
plt.axis("off")

plt.tight_layout()
plt.show()

# %%
print("Running Local RX...")

def process_row(i, padded_img, image_row, w, b, win_size):

    row_scores = np.zeros(w)

    for j in range(w):

        window = padded_img[
            i:i+win_size,
            j:j+win_size,
            :
        ].reshape(-1, b)

        center_idx = (win_size * win_size) // 2

        window = np.delete(
            window,
            center_idx,
            axis=0
        )

        mu_local = np.mean(window, axis=0)

        cov_local = (
            np.cov(window, rowvar=False)
            + np.eye(b) * 1e-3
        )

        inv_cov_local = pinv(cov_local)

        d = image_row[j] - mu_local

        row_scores[j] = d @ inv_cov_local @ d

    return row_scores


def local_rx_parallel(image, win_size=11):

    h, w, b = image.shape

    pad = win_size // 2

    padded = np.pad(
        image,
        ((pad, pad),
         (pad, pad),
         (0, 0)),
        mode="symmetric"
    )

    results = Parallel(n_jobs=-1)(
        delayed(process_row)(
            i,
            padded,
            image[i],
            w,
            b,
            win_size
        )
        for i in range(h)
    )

    return np.array(results)


rx_local = local_rx_parallel(img)

# %%
print("Running KMeans + Mahalanobis...")

K = 5

labels = KMeans(
    n_clusters=K,
    random_state=42
).fit_predict(X)

cluster_stats = []

for k in range(K):

    cluster_pixels = X[labels == k]

    mu_k = np.mean(
        cluster_pixels,
        axis=0
    )

    cov_k = np.cov(
        cluster_pixels,
        rowvar=False
    )

    inv_cov_k = pinv(
        cov_k + np.eye(B) * 1e-5
    )

    cluster_stats.append(
        (mu_k, inv_cov_k)
    )

mahal_scores = np.zeros(X.shape[0])

for i in range(X.shape[0]):

    mu_k, inv_cov_k = cluster_stats[
        labels[i]
    ]

    d = X[i] - mu_k

    mahal_scores[i] = (
        d @ inv_cov_k @ d
    )

mahal_map = mahal_scores.reshape(H, W)

# %%
score_maps = {
    "Global RX": rx_global,
    "Local RX": rx_local,
    "KMeans + Mahalanobis": mahal_map
}

# -----------------------------
# Display D_RX maps
# -----------------------------
fig, axs = plt.subplots(
    3,
    1,
    figsize=(15, 7)
)

for idx, (title, score_map) in enumerate(score_maps.items()):

    display_map = np.log1p(score_map)

    vmin = np.percentile(display_map, 2)
    vmax = np.percentile(display_map, 98)

    im = axs[idx].imshow(
        display_map,
        cmap="jet",
        vmin=vmin,
        vmax=vmax,
        aspect="auto"
    )

    axs[idx].set_title(title + " $D_{RX}$ Map")
    axs[idx].axis("off")

    plt.colorbar(
        im,
        ax=axs[idx],
        fraction=0.025,
        pad=0.02
    )

plt.tight_layout()
plt.show()


# -----------------------------
# Display D_RX histograms
# -----------------------------
fig, axs = plt.subplots(
    1,
    3,
    figsize=(15, 4)
)

for idx, (title, score_map) in enumerate(score_maps.items()):

    hist_data = np.log1p(score_map.ravel())

    axs[idx].hist(
        hist_data,
        bins=100
    )

    axs[idx].set_title(title + " $D_{RX}$ Histogram")
    axs[idx].set_xlabel("log(1 + $D_{RX}$)")
    axs[idx].set_ylabel("Pixel Count")

plt.tight_layout()
plt.show()

# %%
T_percentile = 99

fig, axs = plt.subplots(
    1,
    3,
    figsize=(15, 5)
)

for idx, (title, score_map) in enumerate(score_maps.items()):

    T = np.percentile(score_map, T_percentile)

    binary = (
        score_map >= T
    ).astype(int)

    axs[idx].imshow(
        binary,
        cmap="gray"
    )

    axs[idx].set_title(
        title + f" Binary Map\nT = {T_percentile} percentile"
    )

    axs[idx].axis("off")

plt.tight_layout()
plt.show()

# %%
plt.figure(figsize=(10, 6))

for i, (title, score_map) in enumerate(score_maps.items()):

    bg_scores = np.log1p(
        score_map.ravel()[mask_flat == 0]
    )

    an_scores = np.log1p(
        score_map.ravel()[mask_flat == 1]
    )

    plt.subplot(1, 3, i + 1)

    plt.boxplot(
        [bg_scores, an_scores],
        labels=[
            "Background",
            "Anomaly"
        ],
        showfliers=False
    )

    plt.title(title)
    plt.ylabel("log(1 + $D_{RX}$)")

plt.tight_layout()
plt.show()

# %%
print("\n")
print("=" * 60)
print(f"{'Method':<25} {'Error Ratio (%)':>20}")
print("=" * 60)

for name, score_map in score_maps.items():

    scores = score_map.ravel()

    threshold = np.percentile(
        scores,
        99
    )

    error_ratio = compute_error_ratio(
        scores,
        mask_flat,
        threshold
    )

    print(
        f"{name:<25} {error_ratio:>19.4f}"
    )

print("=" * 60)
print("Done.")
