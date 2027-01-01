import numpy as np
from scipy.stats import t
import math
from scipy.stats import chi2

# Load Data
# Points (Image Coordinates)
x = np.array([-4.209, 14.094, -2.699, 12.558, -3.930, 13.805, 5.743, 4.146])
y = np.array([-6.052, 9.241, 10.728, -7.563, 2.375, 0.780, 10.462, -7.288])

# Precision
Sigma_x = np.array([0.008, 0.012, 0.009, 0.013, 0.005, 0.006, 0.008, 0.009])
Sigma_y = np.array([0.009, 0.010, 0.007, 0.009, 0.006, 0.011, 0.005, 0.003])

# Points (Ground Coordinates)
X = np.array([-106.004, 105.992, -105.967, 105.697, -112.004, 111.940, 0.066, -0.006])
Y = np.array([-105.901, 106.155, 105.939, -105.991, -0.024, -0.108, 112.087, -111.991])

x9 = 5.584
y9 = 6.493

x10 = 9.809
y10 = -8.467 

x11 = -4.987
y11 = 0.673

x12 = -0.583 
y12 = -5.809

# Affine
# X = a0 + a1*x + a2*y
# Y = b0 + b1*x + b2*y
n = len(X)

A_Affine = np.zeros((2*n, 6))
L = np.zeros((2*n, 1))

for i in range(n):
    A_Affine[2 * i] = [1, x[i], y[i], 0, 0, 0]
    A_Affine[2 * i + 1] = [0, 0, 0, 1, x[i], y[i]]

    L[2 * i] = X[i]
    L[2 * i + 1] = Y[i]

# Weighted Matrix
Weights = []
for i in range(n):
    Weights.append(1 / Sigma_x[i]**2)
    Weights.append(1 / Sigma_y[i]**2)

P = np.diag(Weights)

# Least Square
N = A_Affine.T @ P @ A_Affine
U = A_Affine.T @ P @ L

# Affine Parameters
Affine_Parameters = np.linalg.inv(N) @ U
print("Affine Parameters")
print(Affine_Parameters)

# Compute The Coordinates of Point 9 to 12
X9 = Affine_Parameters[0] + Affine_Parameters[1]*x9 + Affine_Parameters[2]*y9
Y9 = Affine_Parameters[3] + Affine_Parameters[4]*x9 + Affine_Parameters[5]*y9

X10 = Affine_Parameters[0] + Affine_Parameters[1]*x10 + Affine_Parameters[2]*y10
Y10 = Affine_Parameters[3] + Affine_Parameters[4]*x10 + Affine_Parameters[5]*y10

X11 = Affine_Parameters[0] + Affine_Parameters[1]*x11 + Affine_Parameters[2]*y11
Y11 = Affine_Parameters[3] + Affine_Parameters[4]*x11 + Affine_Parameters[5]*y11

X12 = Affine_Parameters[0] + Affine_Parameters[1]*x12 + Affine_Parameters[2]*y12
Y12 = Affine_Parameters[3] + Affine_Parameters[4]*x12 + Affine_Parameters[5]*y12

print("Computed Coordinates")
print("The Coordinates of Point 9")
print(X9 , Y9)

print("The Coordinates of Point 10")
print(X10 , Y10)

print("The Coordinates of Point 11")
print(X11 , Y11)

print("The Coordinates of Point 12")
print(X12 , Y12)

a0 = Affine_Parameters[0,0]
a1 = Affine_Parameters[1,0]
a2 = Affine_Parameters[2,0]

b0 = Affine_Parameters[3,0]
b1 = Affine_Parameters[4,0]
b2 = Affine_Parameters[5,0]

# Compute Scale & Rotation
Scale_x = math.sqrt(a1**2 + b1**2)
Scale_y = math.sqrt(a2**2 + b2**2)

# Rotation
Rotation = math.degrees(math.atan2(b1, a1))

print(f"Scale X : {Scale_x}")
print(f"Scale Y : {Scale_y}")
print(f"Rotation : {Rotation}")

# Residuals
V = A_Affine @ Affine_Parameters - L

# df
df = 2*n - 6
print(f"df = ", df)

# Variance Factor 2
Variance_Factor_2 = (V.T @ P @ V) / df
Variance_Factor_2 = Variance_Factor_2.item()

print(f"Variance_Factor_2", Variance_Factor_2)

# Covariance Matrix
Cov_X = Variance_Factor_2 * np.linalg.inv(N)

# Standard Deviation
Standard_Deviation = np.sqrt(np.diag(Cov_X)).reshape(-1,1)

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

# T-Test
t_Critical = t.ppf(1 - alpha/2 , df)

print("Critical =", t_Critical)

print("T-Test for Parameters")

Parameters = ["a0","a1","a2","b0","b1","b2"]

for i in range(6):

    t_Observed = abs(Affine_Parameters[i,0] / Standard_Deviation[i,0])

    if t_Observed > t_Critical:
        result = "Significant"
    else:
        result = "Not Significant"

    print(f"{Parameters[i]} : {result}")

# Baarda Test
Qv = np.linalg.inv(P) - A_Affine @ np.linalg.inv(N) @ A_Affine.T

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
from scipy.stats import t

# Load Data
# Points (Image Coordinates)
x = np.array([-4.209, 14.094, -2.699, 12.558, -3.930, 13.805, 5.743, 4.146])
y = np.array([-6.052, 9.241, 10.728, -7.563, 2.375, 0.780, 10.462, -7.288])

# Precision
Sigma_x = np.array([0.008, 0.012, 0.009, 0.013, 0.005, 0.006, 0.008, 0.009])
Sigma_y = np.array([0.009, 0.010, 0.007, 0.009, 0.006, 0.011, 0.005, 0.003])

# Points (Ground Coordinates)
X = np.array([-106.004, 105.992, -105.967, 105.697, -112.004, 111.940, 0.066, -0.006])
Y = np.array([-105.901, 106.155, 105.939, -105.991, -0.024, -0.108, 112.087, -111.991])

x9 = 5.584
y9 = 6.493

x10 = 9.809
y10 = -8.467 

x11 = -4.987
y11 = 0.673

x12 = -0.583 
y12 = -5.809

# Conformal
# X = ax + by + c
# Y = -bx + ay + d
n = len(X)

A = np.zeros((2*n, 4))
L = np.zeros((2*n, 1))

for i in range(n):
    A[2 * i] = [x[i], y[i], 1, 0]
    A[2 * i + 1] = [y[i], -x[i], 0, 1]
    L[2 * i] = X[i]
    L[2 * i + 1] = Y[i]

# weight matrix
Variances = []
for i in range(8):
    Variances.extend([Sigma_x[i]**2, Sigma_y[i]**2])

P = np.diag(1 / np.array(Variances))

# Least Square
N = A.T @ P @ A
U = A.T @ P @ L

Conformal_Parameters = np.linalg.inv(N) @ U

print("Conformal Parameters")
print(Conformal_Parameters)

a = Conformal_Parameters[0,0]
b = Conformal_Parameters[1,0]
c = Conformal_Parameters[2,0]
d = Conformal_Parameters[3,0]

# # Ground Coordinates for Points 5 & 6
X9 = a * x9 + b * y9 + c
Y9 = -b * x9 + a * y9 + d

X10 = a * x10 + b * y10 + c
Y10 = -b * x10 + a * y10 + d

X11 = a * x11 + b * y11 + c
Y11 = -b * x11 + a * y11 + d

X12 = a * x12 + b * y12 + c
Y12 = -b * x12 + a * y12 + d

print("Computed Coordinates")
print("The Coordinates of Point 9")
print(X9 , Y9)

print("The Coordinates of Point 10")
print(X10 , Y10)

print("The Coordinates of Point 11")
print(X11 , Y11)

print("The Coordinates of Point 12")
print(X12 , Y12)

# Residuals
V_Conformal = A @ Conformal_Parameters - L

# Define df
df = 2*n - 4
print("df = ", df)

# Varianve Factor 2
Variance_Factor_2 = (V_Conformal.T @ P @ V_Conformal) / df
print("Variance_Factor_2 = ", Variance_Factor_2)

# Covariance Matrix
Cov_X = Variance_Factor_2 * np.linalg.inv(N)
Standard_Deviation_X = np.sqrt(np.diag(Cov_X)).reshape(-1,1)

# Global Test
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

Qv = np.linalg.inv(P) - A @ np.linalg.inv(N) @ A.T

print("Baarda Data Snooping")

for i in range(len(V_Conformal)):

    Wi = abs(V_Conformal[i,0].item() / np.sqrt(Variance_Factor_2 * Qv[i,i]))

    print(f"Observation {i+1} : {Wi}")

    if Wi > 1.96:
        print(" -> Suspicious Observation")

# t-Test
t_Observed = np.abs(Conformal_Parameters / Standard_Deviation_X)
alpha = 0.05
t_Critical = t.ppf(1 - alpha/2, df)

print("t Critical = ", t_Critical)

# Scale & Rotation
Scale = np.sqrt(a**2 + b**2)
Rotation = np.degrees(np.arctan2(b, a))

print("Scale = ", Scale)
print("Rotation = ", Rotation)

Parameters = ["a", "b", "c", "d"]
for i in range(4):
    t_Observed = abs(Conformal_Parameters[i] / Standard_Deviation_X[i])

    if t_Observed > t_Critical:
        status = "Significant"
    else:
        status = "Not Significant"

    print(f"{Parameters[i]} : {status}")

# %%
import numpy as np
from scipy.stats import t
from scipy.stats import chi2

# Load Data
# Points (Image Coordinates)
x = np.array([-4.209, 14.094, -2.699, 12.558, -3.930, 13.805, 5.743, 4.146])
y = np.array([-6.052, 9.241, 10.728, -7.563, 2.375, 0.780, 10.462, -7.288])

# Precision
Sigma_x = np.array([0.008, 0.012, 0.009, 0.013, 0.005, 0.006, 0.008, 0.009])
Sigma_y = np.array([0.009, 0.010, 0.007, 0.009, 0.006, 0.011, 0.005, 0.003])

# Points (Ground Coordinates)
X = np.array([-106.004, 105.992, -105.967, 105.697, -112.004, 111.940, 0.066, -0.006])
Y = np.array([-105.901, 106.155, 105.939, -105.991, -0.024, -0.108, 112.087, -111.991])

x9 = 5.584
y9 = 6.493

x10 = 9.809
y10 = -8.467 

x11 = -4.987
y11 = 0.673

x12 = -0.583 
y12 = -5.809

# Projective
# X = (a1*x + a2*y + a3)/(c1*x + c2*y + 1)
# Y = (b1*x + b2*y + b3)/(c1*x + c2*y + 1)
n = len(X)

A_Projective = np.zeros((2*n, 8))
L = np.zeros((2*n, 1))

# Create L
for i in range(8):
    L[2*i]   = X[i]
    L[2*i+1] = Y[i]

# weight matrix
Variances = []
for i in range(8):
    Variances.extend([Sigma_x[i]**2, Sigma_y[i]**2])

P = np.diag(1 / np.array(Variances))

# Design Matrix
for i in range(n):
    A_Projective[2 * i] = [x[i], y[i], 1, 0, 0, 0, -x[i] * X[i], -y[i] * X[i]]
    A_Projective[2 * i + 1] = [0, 0, 0, x[i], y[i], 1, -x[i] * Y[i], -y[i] * Y[i]]

# Least Square
N = A_Projective.T @ P @ A_Projective
U = A_Projective.T @ P @ L

Projective_Parameters = np.linalg.inv(N) @ U

print("Projective Parameters")
print(Projective_Parameters)

# # Ground Coordinates for Points 5 & 6
denom9 = Projective_Parameters[6]*x9 + Projective_Parameters[7]*y9 + 1
denom10 = Projective_Parameters[6]*x10 + Projective_Parameters[7]*y10 + 1
denom11 = Projective_Parameters[6]*x11 + Projective_Parameters[7]*y11 + 1
denom12 = Projective_Parameters[6]*x12 + Projective_Parameters[7]*y12 + 1

X9 = (Projective_Parameters[0] * x9 + Projective_Parameters[1] * y9 + Projective_Parameters[2]) / denom9
Y9 = (Projective_Parameters[3] * x9 + Projective_Parameters[4] * y9 + Projective_Parameters[5]) / denom9

X10 = (Projective_Parameters[0] * x10 + Projective_Parameters[1] * y10 + Projective_Parameters[2]) / denom10
Y10 = (Projective_Parameters[3] * x10 + Projective_Parameters[4] * y10 + Projective_Parameters[5]) / denom10

X11 = (Projective_Parameters[0] * x11 + Projective_Parameters[1] * y11 + Projective_Parameters[2]) / denom11
Y11 = (Projective_Parameters[3] * x11 + Projective_Parameters[4] * y11 + Projective_Parameters[5]) / denom11

X12 = (Projective_Parameters[0] * x12 + Projective_Parameters[1] * y12 + Projective_Parameters[2]) / denom12
Y12 = (Projective_Parameters[3] * x12 + Projective_Parameters[4] * y12 + Projective_Parameters[5]) / denom12

print("Computed Coordinates")
print("The Coordinates of Point 9")
print(X9 , Y9)

print("The Coordinates of Point 10")
print(X10 , Y10)

print("The Coordinates of Point 11")
print(X11 , Y11)

print("The Coordinates of Point 12")
print(X12 , Y12)

# Residuals
V = A_Projective @ Projective_Parameters - L

# Define df
df = 2*n - 8
print("df = ",df)

# Variance Factor 2
Variance_Factor_2 = (V.T @ P @ V) / df
Variance_Factor_2 = Variance_Factor_2.item()

print("Variance Factor 2 = ", Variance_Factor_2)

# Covariance Matrix
Cov_X = Variance_Factor_2 * np.linalg.inv(N)
Standard_Deviation_X = np.sqrt(np.diag(Cov_X)).reshape(-1,1)

# t-Test
t_Observed = np.abs(Projective_Parameters / Standard_Deviation_X)
alpha = 0.05
t_Critical = t.ppf(1 - alpha/2, df)

print("t Critical = ", t_Critical)

Parameters = ["a0", "a1", "a2", "b0", "b1", "b2", "c1", "c2"]
for i in range(8):
    if t_Observed[i,0] > t_Critical:
        status = "Significant"
    else:
        status = "Not Significant"

    print(f"{Parameters[i]} : {status}")

# Global Test
chi2_lower = chi2.ppf(alpha/2, df) / df
chi2_upper = chi2.ppf(1 - alpha/2, df) / df

if Variance_Factor_2 < chi2_lower or Variance_Factor_2 > chi2_upper:
    print("Reject")
else:
    print("Accept")
