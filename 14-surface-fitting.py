import numpy as np
import scipy.io as sio
import scipy.linalg as la
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================
# Step 1: Load Data and Construct Matrices
# =====================================================
from argparse import ArgumentParser
parser = ArgumentParser(description='Fit a quadratic surface to 3D observations.')
parser.add_argument('data', nargs='?', default='data_msc.mat', help='MAT file with X, Y, z')
args = parser.parse_args()
mat_data = sio.loadmat(args.data, variable_names=['X', 'Y', 'z'])

x = mat_data['X'].flatten()
y = mat_data['Y'].flatten()
z = mat_data['z'].flatten()

if not (x.size == y.size == z.size > 6) or not np.isfinite([x,y,z]).all():
    raise ValueError('Supply at least seven finite, matched X, Y and z values.')
n = len(z)
u = 6  # Number of unknown parameters

# Observation vector
L = z.reshape(-1, 1)

# Design matrix
A = np.column_stack((
    x,
    y,
    x**2,
    y**2,
    x*y,
    np.ones(n)
))

# Weight matrix
P = np.eye(n)

print("=" * 60)
print("Step 1: Constructing Matrices")
print("=" * 60)
print(f"Dimensions of A : {A.shape}")
print(f"Dimensions of L : {L.shape}")
print(f"Dimensions of P : {P.shape}")

# =====================================================
# Step 2: Rank of Design Matrix
# =====================================================
rank_A = np.linalg.matrix_rank(A)

print("\n" + "=" * 60)
print("Step 2: Rank of Design Matrix")
print("=" * 60)
print(f"Rank(A) = {rank_A}")

# =====================================================
# Normal Equations
# =====================================================
N = A.T @ P @ A
U = A.T @ P @ L

# =====================================================
# Step 3: Ordinary Least Squares (OLS)
# =====================================================
if rank_A < u:
    raise ValueError('Rank-deficient design matrix')
N_inv = np.linalg.solve(N, np.eye(u))

X_ls = np.linalg.lstsq(A, L, rcond=None)[0]

V_ls = L - A @ X_ls

sigma0_sq_ls = (
    (V_ls.T @ P @ V_ls) / (n - u)
).item()

Qx_ls = N_inv
Cx_ls = sigma0_sq_ls * Qx_ls

# =====================================================
# Step 4: Cholesky Decomposition (Equivalent to lscov)
# =====================================================
R = la.cholesky(N, lower=False)

y_chol = la.solve_triangular(
    R.T,
    U,
    lower=True
)

X_chol = la.solve_triangular(
    R,
    y_chol,
    lower=False
)

V_chol = L - A @ X_chol

sigma0_sq_chol = (
    (V_chol.T @ P @ V_chol) / (n - u)
).item()

Qx_chol = N_inv
Cx_chol = sigma0_sq_chol * Qx_chol

# =====================================================
# Step 5: Tikhonov Regularization (alpha = 10)
# =====================================================
alpha = 10

I = np.eye(u)

N_tikh = N + alpha * I
N_tikh_inv = np.linalg.solve(N_tikh, I)

X_tikh = np.linalg.solve(N_tikh, U)

V_tikh = L - A @ X_tikh

sigma0_sq_tikh = (
    (V_tikh.T @ P @ V_tikh) / (n - u)
).item()

Qx_tikh = N_tikh_inv @ N @ N_tikh_inv
Cx_tikh = sigma0_sq_tikh * Qx_tikh

# =====================================================
# Display Estimated Parameters
# =====================================================
param_names = ['a', 'b', 'c', 'd', 'e', 'f']

print("\n" + "=" * 60)
print("OLS Estimated Parameters")
print("=" * 60)

for name, value in zip(param_names, X_ls.flatten()):
    print(f"{name} = {value:.8f}")

# =====================================================
# Compare OLS and Cholesky Solutions
# =====================================================
print("\n" + "=" * 60)
print("OLS vs Cholesky Comparison")
print("=" * 60)

difference = np.max(np.abs(X_ls - X_chol))
print(f"Max Difference = {difference:.3e}")

# =====================================================
# Variance Factor
# =====================================================
print("\n" + "=" * 60)
print("Variance Factor")
print("=" * 60)

print(f"OLS      : {sigma0_sq_ls:.6f}")
print(f"Cholesky : {sigma0_sq_chol:.6f}")
print(f"Tikhonov : {sigma0_sq_tikh:.6f}")

# =====================================================
# Step 6: Covariance Matrix Comparison
# =====================================================
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

cov_matrices = [
    Cx_ls,
    Cx_chol,
    Cx_tikh
]

titles = [
    'OLS Covariance Matrix',
    'Cholesky Covariance Matrix',
    'Tikhonov Covariance Matrix'
]

for ax, Cx, title in zip(axes, cov_matrices, titles):

    sns.heatmap(
        Cx,
        annot=True,
        fmt=".2e",
        cmap="coolwarm",
        xticklabels=param_names,
        yticklabels=param_names,
        ax=ax
    )

    ax.set_title(title)

plt.tight_layout()
fig.savefig('14-covariance.png', dpi=110, bbox_inches='tight')
plt.close(fig)

# Show the fit and the signed residuals in the original coordinate system.
fig = plt.figure(figsize=(12, 5.5), layout='constrained')
ax = fig.add_subplot(121, projection='3d')
gx, gy = np.meshgrid(np.linspace(x.min(), x.max(), 60), np.linspace(y.min(), y.max(), 60))
a, b, c, d, e, f = X_ls.ravel()
gz = a*gx + b*gy + c*gx**2 + d*gy**2 + e*gx*gy + f
ax.plot_surface(gx, gy, gz, cmap='viridis', alpha=0.63, linewidth=0)
ax.scatter(x, y, z, color='#12243c', s=9, depthshade=False)
ax.set(xlabel='X', ylabel='Y', zlabel='Elevation', title=f'Quadratic fit to {n} points')
ax = fig.add_subplot(122)
m = np.abs(V_ls).max()
sc = ax.scatter(x, y, c=V_ls.ravel(), cmap='RdBu_r', s=32, vmin=-m, vmax=m)
ax.set(xlabel='X', ylabel='Y', title='Observed minus fitted elevation', aspect='equal')
fig.colorbar(sc, ax=ax, shrink=.76, label='Residual (input units)')
fig.savefig('14-surface.png', dpi=140, bbox_inches='tight')
plt.close(fig)
print(f'OLS residual RMSE: {np.sqrt(np.mean(V_ls**2)):.6f}')

# =====================================================
# End
# =====================================================
print("\n" + "=" * 60)
print("End of Computations")
print("=" * 60)