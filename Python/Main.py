import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from scipy.fft import fft, ifft
from scipy.linalg import pinv
from fun_get_response_layer_3d import fun_get_response_layer_3d

# Clear variables (not needed in Python, but starting fresh)

## Input

wave_type = 'SV'

# 1) Update the Disp, Velo, Acce, t and dt info
# Read CSV and filter out empty/incomplete lines
data_list = []
with open("Matlab/Northridge.csv", 'r') as f:
    for line in f:
        line = line.strip()
        if line and ',' in line:
            parts = line.split(',')
            if len(parts) == 2 and parts[0] and parts[1]:
                try:
                    data_list.append([float(parts[0]), float(parts[1])])
                except ValueError:
                    continue
Data = np.array(data_list)
t = Data[:, 0]
dt = t[1] - t[0]

Acce = Data[:, 1] * 9.81
Velo = cumulative_trapezoid(Acce, t, initial=0)
Disp = cumulative_trapezoid(Velo, t, initial=0)

# 2) Update the Layer info
# [Thickness, Density, Vs, Poisson's Ratio, Damping] from top to bottom layers
Layer_info = np.array([
    [40,  1600,  250, 0.35, 0.05],
    [40,  1800,  500, 0.30, 0.05],
    [170, 2000, 1000, 0.25, 0.02],
    [700, 2000, 1000, 0.25, 0.02]
])

# 3) Update the save results file name (.npz)
filename = 'DRM_input_data.npz'

# 4) Update the t_int
t_int = t.copy()  # Time series used for interpolation

# 5) Update the angle
angle_h = 45
angle_v = 60

# 6) Update the coords of points
coords = np.array([0, 0, 0])  # Coords of query point
Node_0 = np.array([-250, -400, -250])  # Coords of initiation point where incident wave enters the computational domain
Surface_z = 0  # Vertical coords of surface


## Calculate Soil Properties

n = len(t) * 2
f = np.linspace(0, 1, n) / dt

Disp_FFT = fft(Disp, n)
Velo_FFT = fft(Velo, n)
Acce_FFT = fft(Acce, n)

nu = Layer_info[:, 3]
G = Layer_info[:, 1] * Layer_info[:, 2]**2
E = G * 2 * (1 + nu)
L = E * nu / (1 + nu) / (1 - 2*nu)
Vs = Layer_info[:, 2]
Vp = np.sqrt(2 * (1 - nu) / (1 - 2*nu)) * Vs

Vs = Vs * (1 + 1j * Layer_info[:, 4])
Vp = Vp * (1 + 1j * Layer_info[:, 4])

G = G * (1 + 2*1j * Layer_info[:, 4])
E = E * (1 + 2*1j * Layer_info[:, 4])
L = L * (1 + 2*1j * Layer_info[:, 4])

h = Layer_info[:, 0]
n_Layer = Layer_info.shape[0]

K = np.eye(4, dtype=complex)

## Compute Q matrix

Q = [None] * n_Layer
d_unit = [None] * n_Layer
d = [None] * n_Layer
T = [None] * n_Layer
E_vec = [[None for _ in range(n)] for _ in range(n_Layer)]
u = [None] * n_Layer
w = [None] * n_Layer

alpha = np.zeros(n_Layer, dtype=complex)
beta = np.zeros(n_Layer, dtype=complex)
Kx = np.zeros(n_Layer, dtype=complex)
Kpz = np.zeros(n_Layer, dtype=complex)
Ksz = np.zeros(n_Layer, dtype=complex)

for layer_idx in range(n_Layer):
    u[layer_idx] = np.zeros((4, n), dtype=complex)
    w[layer_idx] = np.zeros((4, n), dtype=complex)

for ii in range(n):
    n_Acce = ii
    omega = 2 * np.pi * f[n_Acce]
    
    K = np.eye(4, dtype=complex)
    
    for i in range(n_Layer-1, -1, -1):
        if i == n_Layer - 1:
            if wave_type == 'SV':
                beta[i] = np.deg2rad(angle_v)
                alpha[i] = np.arcsin(Vp[i] / Vs[i] * np.sin(beta[i]))
            elif wave_type == 'P':
                alpha[i] = np.deg2rad(angle_v)
                beta[i] = np.arcsin(Vs[i] / Vp[i] * np.sin(alpha[i]))
            else:
                raise ValueError('Wave type is not correct!')
        else:
            beta[i] = np.arcsin(Vs[i] / Vs[i+1] * np.sin(beta[i+1]))
            alpha[i] = np.arcsin(Vp[i] / Vs[i] * np.sin(beta[i]))
        
        alpha[i] = np.conj(alpha[i])
        beta[i] = np.conj(beta[i])

        kx = omega * np.sin(beta[i]) / Vs[i]
        kpz = omega * np.cos(alpha[i]) / Vp[i]
        ksz = omega * np.cos(beta[i]) / Vs[i]

        P = -L[i] * kx**2 - (L[i] + 2*G[i]) * kpz**2
        eta = G[i] * (ksz**2 - kx**2)

        Q[i] = np.array([
            [-1j*kx*1j*omega,         -1j*kx*1j*omega,        -1j*ksz*1j*omega,         1j*ksz*1j*omega],
            [ 1j*kpz*1j*omega,        -1j*kpz*1j*omega,        -1j*kx*1j*omega,         -1j*kx*1j*omega],
            [           P,                      P,           2*G[i]*ksz*kx,      -2*G[i]*ksz*kx],
            [2*G[i]*kpz*kx,          -2*G[i]*kpz*kx,                 eta,                 eta]
        ], dtype=complex)

        if d_unit[i] is None:
            d_unit[i] = np.zeros((4, n), dtype=complex)
        d_unit[i][:, ii] = np.array([np.exp(1j*kpz), np.exp(-1j*kpz), np.exp(1j*ksz), np.exp(-1j*ksz)])

        if i != n_Layer - 1:
            d[i] = np.diag([np.exp(1j*kpz*h[i]), np.exp(-1j*kpz*h[i]), np.exp(1j*ksz*h[i]), np.exp(-1j*ksz*h[i])])
            
            if omega == 0:
                T[i] = np.eye(4, dtype=complex)
            else:
                T[i] = pinv(Q[i+1]) @ Q[i] @ d[i]
            K = K @ T[i]
        else:
            if wave_type == 'SV':
                if omega == 0:
                    Es_n1 = 0
                else:
                    Es_n1 = (Velo_FFT[n_Acce]) * np.cos(np.deg2rad(angle_v)) / ksz / omega
                Ep_n1 = 0
            
            if wave_type == 'P':
                if omega == 0:
                    Ep_n1 = 0
                else:
                    Ep_n1 = (Velo_FFT[n_Acce]) * np.cos(np.deg2rad(angle_v)) / kpz / omega
                Es_n1 = 0

        if i == 0:
            P1 = P
            kx1 = kx
            kpz1 = kpz
            ksz1 = ksz
        
        Kx[i] = kx
        Kpz[i] = kpz
        Ksz[i] = ksz

    K1 = np.array([
        [            P1,                     P1,          2*G[0]*ksz1*kx1,     -2*G[0]*ksz1*kx1],
        [2*G[0]*kpz1*kx1,        -2*G[0]*kpz1*kx1,  G[0]*(ksz1**2-kx1**2), G[0]*(ksz1**2-kx1**2)]
    ], dtype=complex)

    K2 = np.array([
        [1, 0, 0, 0],
        [0, 0, 1, 0]
    ], dtype=complex)

    if omega == 0:
        E_1_n1 = np.zeros(8, dtype=complex)
    else:
        top_block = np.hstack([K, np.diag([-1, -1, -1, -1])])
        mid_block = np.hstack([K1, np.zeros((2, 4), dtype=complex)])
        bot_block = np.hstack([np.zeros((2, 4), dtype=complex), K2])
        combined = np.vstack([top_block, mid_block, bot_block])
        rhs = np.hstack([np.zeros(4), np.zeros(2), [Ep_n1, Es_n1]])
        E_1_n1 = pinv(combined) @ rhs

    E1 = E_1_n1[0:4]
    En1 = E_1_n1[4:8].copy()
    En1[0] = Ep_n1
    En1[2] = Es_n1
    E_vec[0][ii] = E1
    E_vec[n_Layer-1][ii] = En1
    
    u[n_Layer-1][:, ii] = np.array([
        Q[n_Layer-1][0, 0] * En1[0],
        Q[n_Layer-1][0, 1] * En1[1],
        Q[n_Layer-1][0, 2] * En1[2],
        Q[n_Layer-1][0, 3] * En1[3]
    ])
    w[n_Layer-1][:, ii] = np.array([
        Q[n_Layer-1][1, 0] * En1[0],
        Q[n_Layer-1][1, 1] * En1[1],
        Q[n_Layer-1][1, 2] * En1[2],
        Q[n_Layer-1][1, 3] * En1[3]
    ])

    for i in range(n_Layer - 1):
        if i >= 1:
            E_vec[i][ii] = T[i-1] @ E_vec[i-1][ii]

        u[i][:, ii] = np.array([
            Q[i][0, 0] * E_vec[i][ii][0],
            Q[i][0, 1] * E_vec[i][ii][1],
            Q[i][0, 2] * E_vec[i][ii][2],
            Q[i][0, 3] * E_vec[i][ii][3]
        ])
        w[i][:, ii] = np.array([
            Q[i][1, 0] * E_vec[i][ii][0],
            Q[i][1, 1] * E_vec[i][ii][1],
            Q[i][1, 2] * E_vec[i][ii][2],
            Q[i][1, 3] * E_vec[i][ii][3]
        ])

# IFFT to get time domain results
ut = [None] * n_Layer
wt = [None] * n_Layer

for i in range(n_Layer-1, -1, -1):
    ut[i] = np.real(ifft(u[i], n, axis=1))
    wt[i] = np.real(ifft(w[i], n, axis=1))

## Save results
np.savez(filename, ut=ut, wt=wt, u=u, w=w, d_unit=d_unit, t=t, dt=dt,
         Layer_info=Layer_info, angle_v=angle_v, angle_h=angle_h, wave_type=wave_type)

## Plot Results
U, V, W = fun_get_response_layer_3d(t, t_int, coords, angle_h, angle_v, Node_0,
                                     Surface_z, Layer_info, ut, wt, d_unit, u, w, wave_type)

fig, axes = plt.subplots(3, 3, figsize=(15, 12))

# Row 1 - Displacement
axes[0, 0].plot(t_int, U[0, :])
axes[0, 0].set_ylabel('Ux (m)', fontsize=22)
axes[0, 0].tick_params(labelsize=22)

axes[0, 1].plot(t_int, V[0, :])
axes[0, 1].set_ylabel('Uy (m)', fontsize=22)
axes[0, 1].tick_params(labelsize=22)

axes[0, 2].plot(t_int, W[0, :])
axes[0, 2].set_ylabel('Uz (m)', fontsize=22)
axes[0, 2].tick_params(labelsize=22)

# Row 2 - Velocity
axes[1, 0].plot(t_int, U[1, :])
axes[1, 0].set_ylabel('Vx (m/s)', fontsize=22)
axes[1, 0].tick_params(labelsize=22)

axes[1, 1].plot(t_int, V[1, :])
axes[1, 1].set_ylabel('Vy (m/s)', fontsize=22)
axes[1, 1].tick_params(labelsize=22)

axes[1, 2].plot(t_int, W[1, :])
axes[1, 2].set_ylabel('Vz (m/s)', fontsize=22)
axes[1, 2].tick_params(labelsize=22)

# Row 3 - Acceleration
axes[2, 0].plot(t_int, U[2, :])
axes[2, 0].set_xlabel('Time (s)', fontsize=22)
axes[2, 0].set_ylabel('Ax (m/s²)', fontsize=22)
axes[2, 0].tick_params(labelsize=22)

axes[2, 1].plot(t_int, V[2, :])
axes[2, 1].set_xlabel('Time (s)', fontsize=22)
axes[2, 1].set_ylabel('Ay (m/s²)', fontsize=22)
axes[2, 1].tick_params(labelsize=22)

axes[2, 2].plot(t_int, W[2, :])
axes[2, 2].set_xlabel('Time (s)', fontsize=22)
axes[2, 2].set_ylabel('Az (m/s²)', fontsize=22)
axes[2, 2].tick_params(labelsize=22)

plt.tight_layout()
plt.show()
