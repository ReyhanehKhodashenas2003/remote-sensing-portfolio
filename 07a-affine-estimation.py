import numpy as np
import math
from scipy.stats import chi2

# Load Data
# Points (Image Coordinates)
x = np.array([0.764, 5.062, 9.663, 5.35])
y = np.array([5.96, 10.541, 6.243, 1.654])

# Precision
Sigma_x = np.array([0.104, 0.096, 0.112, 0.096])
Sigma_y = np.array([0.112, 0.12, 0.088, 0.104])

# Points (Ground Coordinates)
X = np.array([-113, 0.001, 112.998, 0.001])
Y = np.array([0.003, 112.993, 0.003, -113])

# Unknown Points 5 & 6
x5 = 1.746
y5 = 9.354

x6 = 5.329
y6 = 9.463

# Weight Matrix (P) & L
Variances = []
for i in range(4):
    Variances.extend([Sigma_x[i]**2, Sigma_y[i]**2])

P = np.diag(1 / np.array(Variances))

L = np.zeros((8, 1))

for i in range(4):
    L[2 * i] = X[i]
    L[2 * i + 1] = Y[i]

# Affine Parameters Estimation
A_Affine = np.zeros((8, 6))
for i in range(4):
    A_Affine[2 * i] = [1, x[i], y[i], 0, 0, 0]
    A_Affine[2 * i + 1] = [0, 0, 0, 1, x[i], y[i]]

# Least Squares
N_Affine = A_Affine.T @ P @ A_Affine
U_Affine = A_Affine.T @ P @ L

Affine_Parameters = np.linalg.inv(N_Affine) @ U_Affine

print("Affine Parameters")
a0 = Affine_Parameters[0,0]
a1 = Affine_Parameters[1,0]
a2 = Affine_Parameters[2,0]

b0 = Affine_Parameters[3,0]
b1 = Affine_Parameters[4,0]
b2 = Affine_Parameters[5,0]

print(Affine_Parameters)

# Global Test
V_Affine = A_Affine @ Affine_Parameters - L
df_Affine = 8 - 6

Variance_Factor_2 = (V_Affine.T @ P @ V_Affine) / df_Affine
Variance_Factor_2 = Variance_Factor_2.item()

print("Global Test")
alpha = 0.05

T = (V_Affine.T @ P @ V_Affine).item()

Lower = chi2.ppf(alpha/2, df_Affine)
Upper = chi2.ppf(1-alpha/2, df_Affine)

print("Chi-Square Global Test")
print("Test Statistic = ", T)
print("Lower Bound = ", Lower)
print("Upper Bound = ", Upper)

if Lower <= T <= Upper:
    print("Accept")
else:
    print("Reject")

print(f"df : {df_Affine}")
print(f"Variance Factor 2 : {Variance_Factor_2}")

# Ground Coordinates for Points 5 & 6
X5 = Affine_Parameters[0] + Affine_Parameters[1]*x5 + Affine_Parameters[2]*y5
Y5 = Affine_Parameters[3] + Affine_Parameters[4]*x5 + Affine_Parameters[5]*y5

X6 = Affine_Parameters[0] + Affine_Parameters[1]*x6 + Affine_Parameters[2]*y6
Y6 = Affine_Parameters[3] + Affine_Parameters[4]*x6 + Affine_Parameters[5]*y6

print("Computed Coordinates")
print("The Coordinates of Point 5")
print(X5 , Y5)

print("The Coordinates of Point 6")
print(X6 , Y6)

# Compute Scale & Rotation
Scale_x = math.sqrt(a1**2 + b1**2)
Scale_y = math.sqrt(a2**2 + b2**2)

# Rotation
Rotation = math.degrees(math.atan2(b1, a1))

print(f"Scale X : {Scale_x}")
print(f"Scale Y : {Scale_y}")
print(f"Rotation : {Rotation}")

# T-Test for Significance
# Covariance matrix
Cov_X = Variance_Factor_2 * np.linalg.inv(N_Affine)

print("Covariance Matrix")
print(Cov_X)

# Standard Deviation
Standard_Deviation_X = np.sqrt(np.diag(Cov_X))

Df = 2
alpha = 0.05

t_Critical = 4.303

print("T-Test for Parameters")
Parameters = ['a0', 'a1', 'a2', 'b0', 'b1', 'b2']

for i in range(6):
    t_Observed = abs(Affine_Parameters[i, 0] / Standard_Deviation_X[i])

    if t_Observed > t_Critical:
        status = "Significant"
    else:
        status = "Not Significant"

    print(f"{Parameters[i]} : {status}")

# Baarda Test
Qv = np.linalg.inv(P) - A_Affine @ np.linalg.inv(N_Affine) @ A_Affine.T

Standardized_Residuals = []

for i in range(len(V_Affine)):

    Wi = abs(V_Affine[i,0] / np.sqrt(Variance_Factor_2 * Qv[i,i]))

    Standardized_Residuals.append(Wi)

print("Baarda Data Snooping")

for i , w in enumerate(Standardized_Residuals):

    print(f"Observation {i+1} : {w}")

    if w > 1.96:
        print(" -> Suspicious Observation")

# %%
import numpy as np
import math
from scipy.stats import chi2
from scipy.stats import t

# Load Data
# Points (Image Coordinates)
x = np.array([0.764, 5.062, 9.663, 5.35])
y = np.array([5.96, 10.541, 6.243, 1.654])

# Precision
Sigma_x = np.array([0.104, 0.096, 0.112, 0.096])
Sigma_y = np.array([0.112, 0.12, 0.088, 0.104])

# Points (Ground Coordinates)
X = np.array([-113, 0.001, 112.998, 0.001])
Y = np.array([0.003, 112.993, 0.003, -113])

# Unknown Points 5 & 6
x5 = 1.746
y5 = 9.354

x6 = 5.329
y6 = 9.463

# weight matrix
Variances = []
for i in range(4):
    Variances.extend([Sigma_x[i]**2, Sigma_y[i]**2])

P = np.diag(1 / np.array(Variances))

# L
L = np.zeros((8, 1))
L[0 : : 2, 0] = X
L[1 : : 2, 0] = Y

# Design Matrix
A_Conformal = np.zeros((8, 4))
for i in range(4):
    A_Conformal[2 * i] = [x[i], y[i], 1, 0]
    A_Conformal[2 * i + 1] = [-y[i], x[i], 0, 1]

# least Squares
N_Conformal = A_Conformal.T @ P @ A_Conformal
U_Conformal = A_Conformal.T @ P @ L
Conformal_Parameters = np.linalg.inv(N_Conformal) @ U_Conformal

print("Conformal Parameters")
print(Conformal_Parameters)

a = Conformal_Parameters[0,0]
b = Conformal_Parameters[1,0]
c = Conformal_Parameters[2,0]
d = Conformal_Parameters[3,0]

# Residuals
V_Conformal = A_Conformal @ Conformal_Parameters - L

# df
df = 8 - 4

# Varianve Factor 2
Variance_Factor_2 = (V_Conformal.T @ P @ V_Conformal) / df
Variance_Factor_2 = Variance_Factor_2.item()

print("Global test")
print("df = ", df)
print("Varianve Factor 2 = ", Variance_Factor_2)

alpha = 0.05

T = V_Conformal.T @ P @ V_Conformal

Lower = chi2.ppf(alpha/2, df)
Upper = chi2.ppf(1-alpha/2, df)

print("Chi-Square Global Test")
print("Test Statistic = ", T)
print("Lower Bound = ", Lower)
print("Upper Bound = ", Upper)

if Lower <= T <= Upper:
    print("Accept")
else:
    print("Reject")

# # Ground Coordinates for Points 5 & 6
X5 = a * x5 + b * y5 + c
Y5 = a * y5 - b * x5 + d

X6 = a * x6 + b * y6 + c
Y6 = a * y6 - b * x6 + d

print("Computed Coordinates")
print("The Coordinates of Point 5")
print(X5 , Y5)

print("The Coordinates of Point 6")
print(X6 , Y6)

# Extract Scale & Rotation
c = Conformal_Parameters[2]
d = Conformal_Parameters[3]

Scale = math.sqrt(a**2 + b**2)
Rotation = math.degrees(math.atan2(b, a))

print("Scale = ", Scale)
print("Rotation =", Rotation)

# t-test
Cov_X = Variance_Factor_2 * np.linalg.inv(N_Conformal)

print("Covariance Matrix")
print(Cov_X)

Standard_Deviation_X = np.sqrt(np.diag(Cov_X))

t_critical = t.ppf(1-alpha/2, df)

print("T-Test for Parameters")
Parameters = ['a0', 'a1', 'b0', 'b1']

for i in range(4):
    t_Observed = abs(Conformal_Parameters[i] / Standard_Deviation_X[i])

    if t_Observed > t_Critical:
        status = "Significant"
    else:
        status = "Not Significant"

    print(f"{Parameters[i]} : {status}")

Qv = np.linalg.inv(P) - A_Conformal @ np.linalg.inv(N_Conformal) @ A_Conformal.T

print("Baarda Data Snooping")

for i in range(len(V_Conformal)):

    Wi = abs(V_Conformal[i,0] / np.sqrt(Variance_Factor_2 * Qv[i,i]))

    print(f"Observation {i+1} : {Wi:.3f}")

    if Wi > 1.96:
        print(" -> Suspicious Observation")

# %%
import numpy as np
# Load Data
# Points (Image Coordinates)
x = np.array([0.764, 5.062, 9.663, 5.35])
y = np.array([5.96, 10.541, 6.243, 1.654])

# Precision
Sigma_x = np.array([0.104, 0.096, 0.112, 0.096])
Sigma_y = np.array([0.112, 0.12, 0.088, 0.104])

# Points (Ground Coordinates)
X = np.array([-113, 0.001, 112.998, 0.001])
Y = np.array([0.003, 112.993, 0.003, -113])

# Unknown Points 5 & 6
x5 = 1.746
y5 = 9.354

x6 = 5.329
y6 = 9.463

# weight matrix
Variances = []
for i in range(4):
    Variances.extend([Sigma_x[i]**2, Sigma_y[i]**2])

P = np.diag(1 / np.array(Variances))

# L
L = np.zeros((8, 1))
L[0 : : 2, 0] = X
L[1 : : 2, 0] = Y

# Design Matrix
A_Projective = np.zeros((8, 8))
for i in range(4):
    A_Projective[2 * i] = [x[i], y[i], 1, 0, 0, 0, -x[i] * X[i], -y[i] * X[i]]
    A_Projective[2 * i + 1] = [0, 0, 0, x[i], y[i], 1, -x[i] * Y[i], -y[i] * Y[i]]

# Least Square
N_Projective = A_Projective.T @ P @ A_Projective
U_Projective = A_Projective.T @ P @ L

Projective_Parameters = np.linalg.inv(N_Projective) @ U_Projective

print("Projective Parameters")
print(Projective_Parameters)

# Residuals
V_Projective = A_Projective @ Projective_Parameters - L

print("Residuals")
print(V_Projective)

# df & Global Test
df = 0
print("Projective Global test")
print("df = 0")
print("Test Can Not Be Computed")

# # Ground Coordinates for Points 5 & 6
denom5 = Projective_Parameters[6]*x5 + Projective_Parameters[7]*y5 + 1
denom6 = Projective_Parameters[6]*x6 + Projective_Parameters[7]*y6 + 1

X5 = (Projective_Parameters[0] * x5 + Projective_Parameters[1] * y5 + Projective_Parameters[2]) / denom5
Y5 = (Projective_Parameters[3] * x5 + Projective_Parameters[4] * y5 + Projective_Parameters[5]) / denom5

X6 = (Projective_Parameters[0] * x6 + Projective_Parameters[1] * y6 + Projective_Parameters[2]) / denom6
Y6 = (Projective_Parameters[3] * x6 + Projective_Parameters[4] * y6 + Projective_Parameters[5]) / denom6

print("Computed Coordinates")
print("The Coordinates of Point 5")
print(X5 , Y5)

print("The Coordinates of Point 6")
print(X6 , Y6)
