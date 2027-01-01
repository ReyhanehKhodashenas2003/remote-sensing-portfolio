import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import Isomap, TSNE
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import silhouette_score, davies_bouldin_score

from skdim.id import TwoNN

# %%
CLASS_NAMES = {
    1: 'Asphalt',
    2: 'Meadows',
    3: 'Gravel',
    4: 'Trees',
    5: 'Painted metal sheets',
    6: 'Bare Soil',
    7: 'Bitumen',
    8: 'Self-Blocking Bricks',
    9: 'Shadows'
}

# %%
data = loadmat('PaviaU.mat')
gt = loadmat('PaviaU_gt.mat')

X = data['paviaU']
y = gt['paviaU_gt']

print("=" * 60)
print("Original Dataset Information")
print("=" * 60)

print(f"Original data shape: {X.shape}")
print(f"Ground truth shape: {y.shape}")

# %%
X_reshaped = X.reshape(-1, X.shape[2])
y_reshaped = y.reshape(-1)

mask = y_reshaped > 0

X_filtered = X_reshaped[mask]
y_filtered = y_reshaped[mask]

print(f"\nNon-background samples: {X_filtered.shape[0]}")
print(f"Number of spectral bands: {X_filtered.shape[1]}")
print(f"Classes: {np.unique(y_filtered)}")

# %%
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_filtered)

# %%
max_samples = 15000

if X_scaled.shape[0] > max_samples:

    np.random.seed(42)

    indices = np.random.choice(
        X_scaled.shape[0],
        max_samples,
        replace=False
    )

    X_sample = X_scaled[indices]
    y_sample = y_filtered[indices]

else:

    X_sample = X_scaled
    y_sample = y_filtered

print(f"\nFinal samples used: {X_sample.shape[0]}")

# %%
print("\n" + "=" * 60)
print("Estimating Intrinsic Dimension")
print("=" * 60)

# برای سرعت بیشتر
subset = X_sample[:5000]

id_estimator = TwoNN()

id_estimator.fit(subset)

intrinsic_dim = int(
    np.round(id_estimator.dimension_)
)

# جلوگیری از مقدارهای غیرمنطقی
intrinsic_dim = max(2, intrinsic_dim)

print(f"Estimated Intrinsic Dimension: {intrinsic_dim}")

# %%
n_classes = len(np.unique(y_sample))

lda_components = min(
    intrinsic_dim,
    n_classes - 1
)

print(f"LDA maximum allowable dimensions: {lda_components}")

# %%
algorithms = {

    'PCA': PCA(
        n_components=intrinsic_dim,
        random_state=42
    ),

    'Kernel PCA': KernelPCA(
        n_components=intrinsic_dim,
        kernel='rbf',
        gamma=0.01,
        random_state=42
    ),

    'Isomap': Isomap(
        n_neighbors=20,
        n_components=intrinsic_dim
    ),

    # t-SNE فقط برای visualization
    't-SNE': TSNE(
        n_components=3,
        perplexity=40,
        max_iter=1500,
        learning_rate='auto',
        random_state=42
    ),

    'LDA': LinearDiscriminantAnalysis(
        n_components=lda_components
    )
}

# %%
axis_labels = {

    'PCA': ['PC1', 'PC2', 'PC3'],

    'Kernel PCA': ['KPC1', 'KPC2', 'KPC3'],

    'Isomap': ['Iso1', 'Iso2', 'Iso3'],

    't-SNE': ['tSNE1', 'tSNE2', 'tSNE3'],

    'LDA': ['LD1', 'LD2', 'LD3']
}

# %%
results = {}

print("\n" + "=" * 60)
print("Running Feature Extraction Algorithms")
print("=" * 60)

for name, model in algorithms.items():

    print(f"\n{name}")

    if name == 'LDA':

        X_reduced = model.fit_transform(
            X_sample,
            y_sample
        )

    else:

        X_reduced = model.fit_transform(X_sample)

    sil = silhouette_score(
        X_reduced,
        y_sample
    )

    db = davies_bouldin_score(
        X_reduced,
        y_sample
    )

    results[name] = {

        'data': X_reduced,
        'labels': y_sample,
        'silhouette': sil,
        'davies_bouldin': db
    }

    print(f"Reduced data shape: {X_reduced.shape}")
    print(f"Silhouette Score: {sil:.4f}")
    print(f"Davies-Bouldin Index: {db:.4f}")

# %%
best_sil = max(
    results.items(),
    key=lambda x: x[1]['silhouette']
)

best_db = min(
    results.items(),
    key=lambda x: x[1]['davies_bouldin']
)

print("\n" + "=" * 60)
print("Best Methods")
print("=" * 60)

print(f"Best by Silhouette Score: "
      f"{best_sil[0]} "
      f"({best_sil[1]['silhouette']:.4f})")

print(f"Best by Davies-Bouldin Index: "
      f"{best_db[0]} "
      f"({best_db[1]['davies_bouldin']:.4f})")

# %%
unique_classes = np.unique(y_sample)

colors = plt.cm.tab20(
    np.linspace(0, 1, len(unique_classes))
)

cls_color = {
    cls: colors[i]
    for i, cls in enumerate(unique_classes)
}

# %%
print("\n" + "=" * 60)
print("Generating 3D Scatter Plots")
print("=" * 60)

for name, res in results.items():

    fig = plt.figure(figsize=(12, 9))

    ax = fig.add_subplot(
        111,
        projection='3d'
    )

    Xp = res['data']
    yp = res['labels']

    for cls in np.unique(yp):

        m = yp == cls

        ax.scatter(
            Xp[m, 0],
            Xp[m, 1],
            Xp[m, 2] if Xp.shape[1] > 2 else np.zeros(np.sum(m)),
            c=[cls_color[cls]],
            label=CLASS_NAMES.get(cls, f'Class {cls}'),
            alpha=0.6,
            s=20
        )

    ax.set_xlabel(axis_labels[name][0])
    ax.set_ylabel(axis_labels[name][1])
    ax.set_zlabel(axis_labels[name][2])

    ax.set_title(
        f"{name}\n"
        f"Silhouette: {res['silhouette']:.4f}   "
        f"DB: {res['davies_bouldin']:.4f}"
    )

    ax.legend(
        loc='upper right',
        fontsize=8
    )

    ax.view_init(
        elev=20,
        azim=45
    )

    plt.tight_layout()

    filename = f'PaviaU_{name.replace(" ", "")}_3D.png'

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches='tight'
    )

    print(f"Saved: {filename}")

    plt.close()

# %%
fig = plt.figure(figsize=(20, 12))

for idx, (name, res) in enumerate(results.items(), 1):

    ax = fig.add_subplot(
        2,
        3,
        idx,
        projection='3d'
    )

    Xp = res['data']
    yp = res['labels']

    for cls in np.unique(yp):

        m = yp == cls

        ax.scatter(
            Xp[m, 0],
            Xp[m, 1],
            Xp[m, 2] if Xp.shape[1] > 2 else np.zeros(np.sum(m)),
            c=[cls_color[cls]],
            label=CLASS_NAMES.get(cls, f'C{cls}'),
            alpha=0.6,
            s=15
        )

    ax.set_xlabel(axis_labels[name][0])
    ax.set_ylabel(axis_labels[name][1])
    ax.set_zlabel(axis_labels[name][2])

    ax.set_title(
        f"{name}\n"
        f"Sil: {res['silhouette']:.3f}   "
        f"DB: {res['davies_bouldin']:.3f}"
    )

    if idx == 1:

        ax.legend(
            loc='upper right',
            fontsize=7
        )

    ax.view_init(
        elev=20,
        azim=45
    )

plt.suptitle(
    'Comparison of Feature Extraction Methods - PaviaU',
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    'PaviaU_Comparison_3D.png',
    dpi=300,
    bbox_inches='tight'
)

print("\nSaved: PaviaU_Comparison_3D.png")

plt.close()

# %%
print("\n" + "=" * 60)
print("پاسخ به سوالات")
print("=" * 60)

print("""
1-1) کدام روش تفکیک بهتری بین کلاس‌ها ایجاد می‌کند
    → PCA

1-2) دلیل اصلی این تفاوت چیست؟
    → با پارامترهای تست شده، Kernel PCA نتوانست نگاشت بهتری ارائه دهد؛
      داده احتمالاً تقریباً خطی است.

2-1) بهترین جداسازی در نمودار سه‌بعدی کدام است؟
    → LDA

2-2) توجیه بر اساس ساختار مشاهده‌شده داده‌ها در نمودارها:
    → LDA نظارت‌شده است و اختلاف بین کلاس‌ها را بیشینه می‌کند؛
      در نمودار خوشه‌های جدا از هم دیده می‌شوند.
""")
