# ==============================================================================
# Importing Required Libraries
# ==============================================================================
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import warnings
from skimage.filters import threshold_otsu, gaussian
from skimage.transform import resize
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    cohen_kappa_score,
    precision_score, 
    recall_score, 
    confusion_matrix
)

warnings.filterwarnings('ignore')
plt.rcParams['figure.figsize'] = (14, 5)

# %%
# ==============================================================================
# TASK 1: Data Preparation & Preprocessing (Z-score Normalization)
# ==============================================================================
print("==> Starting Task 1: Data Loading & Preprocessing...")
dataset_path = 'China_Change_Dataset.mat'
try:
    data = sio.loadmat(dataset_path)
    T1 = data['T1'].astype(np.float32)
    T2 = data['T2'].astype(np.float32)
    Binary_GT = data['Binary'].astype(bool)
    Multiple_GT = data['Multiple']
    h, w, b = T1.shape
    print(f"Data loaded successfully. Image Shape: {h}x{w}x{b}")
except Exception as e:
    print(f"Error loading data: {e}")
    exit()

# ------------------------------------------------------------------------------
# 1. False-Color Composite (for Enhanced Visualization)
# ------------------------------------------------------------------------------
# Automatically select three well-separated spectral bands
# (to avoid index errors when the dataset contains fewer bands, e.g., 30 bands instead of 50 or 80)

indices = np.linspace(0, b-1, num=3, dtype=int)
bands = indices.tolist()

rgb1 = T1[:, :, bands]
rgb1 = (rgb1 - rgb1.min(axis=(0, 1))) / (rgb1.max(axis=(0, 1)) - rgb1.min(axis=(0, 1)) + 1e-8)

rgb2 = T2[:, :, bands]
rgb2 = (rgb2 - rgb2.min(axis=(0, 1))) / (rgb2.max(axis=(0, 1)) - rgb2.min(axis=(0, 1)) + 1e-8)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(rgb1)
axes[0].set_title("T1 (False Color Composite)")
axes[0].axis("off")

axes[1].imshow(rgb2)
axes[1].set_title("T2 (False Color Composite)")
axes[1].axis("off")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------------------------
# 2. Preprocessing (Z-score Normalization)
# ------------------------------------------------------------------------------
print("Applying Z-score Normalization (Using T1 statistics)...")
# Compute the Mean and Standard Deviation for Each Band in T1
mean = T1.mean(axis=(0, 1), keepdims=True)
std = T1.std(axis=(0, 1), keepdims=True)
std[std == 0] = 1.0  # Prevent division by zero for constant bands

# Apply normalization
# T2 is normalized using the statistics of T1 to preserve meaningful changes
# Store the normalized outputs in T1_smooth and T2_smooth so the rest of the code remains unchanged
T1_smooth = (T1 - mean) / std
T2_smooth = (T2 - mean) / std

print("Preprocessing completed.\n")

# %%
print("==> Starting Task 2: Binary Change Detection...")
# Compute difference vectors and Euclidean magnitude
diff = T1_smooth.astype(np.float32) - T2_smooth.astype(np.float32)
rho_map = np.sqrt(np.sum(diff**2, axis=-1))

# Otsu automatic thresholding
threshold_val = threshold_otsu(rho_map)
binary_pred_edmag = rho_map > threshold_val

# Calculate performance metrics
gt_flat = Binary_GT.flatten()
pred_flat_edmag = binary_pred_edmag.flatten()
acc_t2 = accuracy_score(gt_flat, pred_flat_edmag)
prec_t2 = precision_score(gt_flat, pred_flat_edmag, average='binary')
rec_t2 = recall_score(gt_flat, pred_flat_edmag, average='binary')
f1_t2 = f1_score(gt_flat, pred_flat_edmag, average='binary')
kappa_t2 = cohen_kappa_score(gt_flat, pred_flat_edmag)
print(f"Otsu Threshold: {threshold_val:.2f} | OA: {acc_t2:.4f} | Precision: {prec_t2:.4f} | Recall: {rec_t2:.4f} | F1: {f1_t2:.4f} | Kappa: {kappa_t2:.4f}")
# Visualize results
band_show = 30 if b > 30 else 0
fig_t2, axs_t2 = plt.subplots(1, 4, figsize=(16, 4))
axs_t2[0].imshow(T1[:,:,band_show], cmap='gray'); axs_t2[0].set_title('T1 (Sample Band)'); axs_t2[0].axis('off')
axs_t2[1].imshow(rho_map, cmap='jet'); axs_t2[1].set_title('Change Magnitude (ED-Mag)'); axs_t2[1].axis('off')
axs_t2[2].imshow(binary_pred_edmag, cmap='gray'); axs_t2[2].set_title(f'Predicted Binary (Otsu={threshold_val:.1f})'); axs_t2[2].axis('off')
axs_t2[3].imshow(Binary_GT, cmap='gray'); axs_t2[3].set_title('Ground Truth Binary'); axs_t2[3].axis('off')
plt.suptitle("Task 2: Binary Change Detection (ED-Mag)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# TASK 3: Multiclass Change Detection (NO PCA, K-Means, SAM, EVALUATION)
# ==============================================================================
print("\n==> Starting Task 3: Multiclass Change Detection...")

#1. Extract the Ground Truth (GT) Labels from the Color-Coded Multiple_GT Image
gt_rgb_flat = Multiple_GT.reshape(-1, 3)
unique_colors, labels_gt = np.unique(gt_rgb_flat, axis=0, return_inverse=True)
num_gt_classes = len(unique_colors)

# Resolving Potential Size Mismatch
if labels_gt.size != h * w:
    labels_gt = resize(labels_gt.reshape(Multiple_GT.shape[0], Multiple_GT.shape[1]), 
                      (h, w), order=0, preserve_range=True).astype(int).flatten()

diff_vectors = diff.reshape(h*w, b)
num_clusters = 4
print(f"Applying K-Means directly on {b} difference bands...")
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
multiclass_pred_raw = kmeans.fit_predict(diff_vectors)

# Compute r and θ (SAM Formula)
r = rho_map.flatten()
T1_flat = T1_smooth.reshape(h*w, b)
T2_flat = T2_smooth.reshape(h*w, b)

numerator = np.sum(T1_flat * T2_flat, axis=1)
norm_T1 = np.sqrt(np.sum(T1_flat**2, axis=1))
norm_T2 = np.sqrt(np.sum(T2_flat**2, axis=1))
denominator = norm_T1 * norm_T2
denominator[denominator == 0] = 1e-10 
cos_theta = numerator / denominator
cos_theta = np.clip(cos_theta, -1.0, 1.0)
theta = np.arccos(cos_theta)

# ------------------------------------------------------------------------------
# Evaluation Phase (Mapping + Metrics)
# ------------------------------------------------------------------------------
from sklearn.metrics import confusion_matrix

# Function for Correcting Random K-Means Cluster Labels Based on Maximum Overlap with the Ground Truth (GT)
def map_predicted_labels(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    mapping = {}
    for i in range(cm.shape[1]): 
        max_idx = np.argmax(cm[:, i])
        mapping[i] = max_idx
    y_pred_mapped = np.array([mapping[p] for p in y_pred])
    return y_pred_mapped

print("Matching K-Means clusters to Ground Truth classes...")
multiclass_pred_mapped = map_predicted_labels(labels_gt, multiclass_pred_raw)
multiclass_pred_map = multiclass_pred_mapped.reshape(h, w)

# Metric Computation
acc_t3 = accuracy_score(labels_gt, multiclass_pred_mapped)
prec_t3 = precision_score(labels_gt, multiclass_pred_mapped, average='weighted', zero_division=0)
rec_t3 = recall_score(labels_gt, multiclass_pred_mapped, average='weighted')
f1_t3 = f1_score(labels_gt, multiclass_pred_mapped, average='weighted')
kappa_t3 = cohen_kappa_score(labels_gt, multiclass_pred_mapped)

print("\n--- Task 3: Multiclass CD Evaluation Results ---")
print(f"Overall Accuracy (OA): {acc_t3:.4f}")
print(f"Weighted Precision:    {prec_t3:.4f}")
print(f"Weighted Recall:       {rec_t3:.4f}")
print(f"Weighted F1-Score:     {f1_t3:.4f}")
print(f"Kappa Coefficient:     {kappa_t3:.4f}")
print("----------------------------------------------")

# ------------------------------------------------------------------------------
# 5. Visualization
# ------------------------------------------------------------------------------
fig_t3 = plt.figure(figsize=(14, 5))

# --- تصویر سمت چپ ---
ax1 = fig_t3.add_subplot(121)
cmap_t3 = plt.cm.get_cmap('jet', num_gt_classes)
im1 = ax1.imshow(multiclass_pred_map, cmap=cmap_t3, vmin=0, vmax=num_gt_classes-1)
ax1.set_title(f'Predicted Multi-class Map (K={num_clusters})\nOA: {acc_t3:.2f} | Kappa: {kappa_t3:.2f}')
ax1.axis('off')
cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, ticks=np.arange(num_gt_classes))
cbar1.ax.set_yticklabels([f'Class {i}' for i in range(num_gt_classes)])

# --- نمودار سمت راست (قطبی روی تمام پیکسل‌ها) ---
ax2 = fig_t3.add_subplot(122, projection='polar')

# حذف کامل نمونه‌گیری و پاس دادن مستقیم تمام آرایه‌ها
scatter = ax2.scatter(theta, r, 
                      c=multiclass_pred_mapped, 
                      cmap=cmap_t3, vmin=0, vmax=num_gt_classes-1, 
                      s=0.5, alpha=0.5) # s=0.5 برای جلوگیری از شلوغی بیش از حد

ax2.set_title("Polar Domain (θ: SAM Formula, r: Magnitude)\n(All Pixels Plotted)", pad=20)
cbar2 = plt.colorbar(scatter, ax=ax2, fraction=0.046, pad=0.1, ticks=np.arange(num_gt_classes))
cbar2.ax.set_yticklabels([f'Class {i}' for i in range(num_gt_classes)])

plt.suptitle("Task 3: Multiclass Change Detection", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# TASK 4: Direct Supervised CD (SVM, 70/30 Split, Stacked)
# ==============================================================================
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

print("\n==> Starting Task 4: Supervised CD with SVM (70/30 Split)...")

# Extract the Ground Truth Labels from the Multiple_GT Variable
gt_rgb_flat = Multiple_GT.reshape(-1, 3)
unique_colors, labels_gt = np.unique(gt_rgb_flat, axis=0, return_inverse=True)
labels_gt_map = labels_gt.reshape(Multiple_GT.shape[0], Multiple_GT.shape[1])

if labels_gt_map.shape != (h, w):
    labels_gt_map = resize(labels_gt_map, (h, w), order=0, preserve_range=True, anti_aliasing=False).astype(int)
labels_gt_flat = labels_gt_map.flatten()
num_gt_classes = len(unique_colors)
print(f"Extracted {num_gt_classes} target classes from GT.")

# Stacking the Raw T1 and T2 Images
print("Stacking T1 and T2 raw spectral features...")
stacked_features = np.concatenate((T1_smooth, T2_smooth), axis=-1)
stacked_vectors = stacked_features.reshape(h * w, -1)
print(f"Stacked feature shape: {stacked_vectors.shape}")

# Split the Data into Training (70%) and Testing (30%) Sets
X_train, X_test, y_train, y_test = train_test_split(
    stacked_vectors, labels_gt_flat, test_size=0.3, random_state=42, stratify=labels_gt_flat
)
print(f"Data split completed: Train size = {X_train.shape[0]}, Test size = {X_test.shape[0]}")

# Data Scaling (Critical for SVM)
# Fit the Scaler Only on the Training Set, Then Apply It to Both the Training and Testing Setsprint("Scaling features (Fitting only on Train data to prevent leakage)...")
scaler_t4 = StandardScaler()
X_train_scaled = scaler_t4.fit_transform(X_train)
X_test_scaled = scaler_t4.transform(X_test)

# Scale the Entire Image Using the Same Fitted Scaler for Final Change Map Generation
stacked_vectors_scaled = scaler_t4.transform(stacked_vectors)

# Train the SVM Model Using the 70% Training Data
print("Training SVM (RBF Kernel) on 70% Train data... (This may take a few seconds)")
svm_clf = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
svm_clf.fit(X_train_scaled, y_train)

# Predict on the 30% Test Data (for Performance Evaluation)
print("Evaluating on 30% unseen Test data...")
y_test_pred = svm_clf.predict(X_test_scaled)

# Compute the Five Evaluation Metrics on the 30% Test Set
acc_t4 = accuracy_score(y_test, y_test_pred)
prec_t4 = precision_score(y_test, y_test_pred, average='weighted', zero_division=0)
rec_t4 = recall_score(y_test, y_test_pred, average='weighted')
f1_t4 = f1_score(y_test, y_test_pred, average='weighted')
kappa_t4 = cohen_kappa_score(y_test, y_test_pred)

print(f"\n--- Task 4: Supervised CD Test Set Results ---")
print(f"Overall Accuracy (OA): {acc_t4:.4f}")
print(f"Weighted Precision:    {prec_t4:.4f}")
print(f"Weighted Recall:       {rec_t4:.4f}")
print(f"Weighted F1-Score:     {f1_t4:.4f}")
print(f"Kappa Coefficient:     {kappa_t4:.4f}")
print("----------------------------------------------")

# Predict the Labels for the Entire Image (to Generate the Complete Classification Map)
print("Predicting on the entire image to generate maps...")
multiclass_pred_direct = svm_clf.predict(stacked_vectors_scaled).reshape(h, w)

# Extract the Binary Map from the Prediction Output
no_change_class = 0
for c in range(num_gt_classes):
    mask_pred_c = (multiclass_pred_direct == c)
    overlap_with_no_change = np.sum(mask_pred_c & ~Binary_GT)
    if overlap_with_no_change > 0.5 * np.sum(mask_pred_c):
        no_change_class = c
        break

binary_pred_direct = (multiclass_pred_direct != no_change_class)

# Visualization
fig_t4, axs_t4 = plt.subplots(2, 2, figsize=(12, 10))

axs_t4[0, 0].imshow(stacked_features[:,:, b//2], cmap='gray')
axs_t4[0, 0].set_title('Stacked Feature Example\n(Middle band of T1+T2)')
axs_t4[0, 0].axis('off')

axs_t4[0, 1].imshow(binary_pred_direct, cmap='gray')
axs_t4[0, 1].set_title(f'Binary Change Map\n(Evaluated on 30% Test)')
axs_t4[0, 1].axis('off')

# Multi-Class Classification Map
cmap_direct = plt.cm.get_cmap('jet', num_gt_classes)
im_mc = axs_t4[1, 0].imshow(multiclass_pred_direct, cmap=cmap_direct, vmin=0, vmax=num_gt_classes-1)
axs_t4[1, 0].set_title('Direct Multi-class Map\n(Supervised SVM on Stacked Data)')
axs_t4[1, 0].axis('off')
cbar1 = plt.colorbar(im_mc, ax=axs_t4[1, 0], fraction=0.046, pad=0.04, ticks=np.arange(num_gt_classes))
cbar1.ax.set_yticklabels([f'Class {i}' for i in range(num_gt_classes)])

axs_t4[1, 1].imshow(labels_gt_map, cmap='jet')
axs_t4[1, 1].set_title('Ground Truth Multi-class\n(For Visual Reference)')
axs_t4[1, 1].axis('off')

fig_t4.suptitle(f"Task 4: Supervised CD (SVM, 70/30 Split, Stacked, No PCA)\nTest Accuracy: {acc_t4:.2f} | Test F1-Score: {f1_t4:.2f}", 
                fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# FINAL SUMMARY
# ==============================================================================
print("\n" + "="*95)
print("                                   FINAL PROJECT SUMMARY                                    ")
print("="*95)
print(f"Task 2 (ED-Mag Binary)   -> OA: {acc_t2:.4f} | Prec: {prec_t2:.4f} | Recall: {rec_t2:.4f} | F1: {f1_t2:.4f} | Kappa: {kappa_t2:.4f}")
print(f"Task 3 (Multiclass CD)   -> OA: {acc_t3:.4f} | Prec: {prec_t3:.4f} | Recall: {rec_t3:.4f} | F1: {f1_t3:.4f} | Kappa: {kappa_t3:.4f}")
print(f"Task 4 (Supervised SVM)  -> OA: {acc_t4:.4f} | Prec: {prec_t4:.4f} | Recall: {rec_t4:.4f} | F1: {f1_t4:.4f} | Kappa: {kappa_t4:.4f}")
print("-" * 95)
print("* Note: Task 2 & 3 metrics are calculated on the full image. Task 4 metrics are on 30% Test Set.")
print("="*95)
