import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d
from scipy.fft import ifft


def fun_get_response_layer_3d(t, t_int, coords, angle_h, angle_v, Node_0, Surface_z, 
                               Layer_info, Velo_info_X, Velo_info_Y, d, u, w, wave_type):
    """
    Get response in 3D layered medium
    
    Parameters:
    -----------
    t : array
        Time vector
    t_int : array
        Time vector for interpolation
    coords : array
        Coordinates of query point [x, y, z]
    angle_h : float
        Horizontal angle (degrees)
    angle_v : float
        Vertical angle (degrees)
    Node_0 : array
        Coordinates of initiation point [x, y, z]
    Surface_z : float
        Vertical coordinate of surface
    Layer_info : array
        Layer information matrix
    Velo_info_X : list
        Velocity information in X direction for each layer
    Velo_info_Y : list
        Velocity information in Y direction for each layer
    d : list
        Phase shift matrices
    u : list
        Horizontal displacement frequency response
    w : list
        Vertical displacement frequency response
    wave_type : str
        Type of wave ('SV' or 'P')
    
    Returns:
    --------
    U : array
        Response in U direction [displacement, velocity, acceleration]
    V : array
        Response in V direction [displacement, velocity, acceleration]
    W : array
        Response in W direction [displacement, velocity, acceleration]
    """
    
    # Rotation matrix
    angle_h_rad = np.deg2rad(angle_h)
    T = np.array([
        [ np.cos(angle_h_rad),  np.sin(angle_h_rad), 0],
        [-np.sin(angle_h_rad),  np.cos(angle_h_rad), 0],
        [                   0,                    0, 1]
    ])
    
    Node_0_rot = T @ Node_0
    Node_0 = np.array([Node_0_rot[0], Node_0_rot[2]])
    
    coords_rot = T @ coords
    coords = np.array([coords_rot[0], coords_rot[2]])
    
    # Compute soil properties
    nu = Layer_info[:, 3]
    G = Layer_info[:, 1] * Layer_info[:, 2]**2
    E = G * 2 * (1 + nu)
    L = E * nu / (1 + nu) / (1 - 2*nu)
    Vs = Layer_info[:, 2]
    Vp = np.sqrt(2 * (1 - nu) / (1 - 2*nu)) * Vs
    h = Layer_info[:, 0]
    n_Layer = Layer_info.shape[0]
    
    if wave_type == 'SV':
        t0 = (Surface_z - np.sum(h[0:-1]) - Node_0[1]) * np.cos(np.deg2rad(angle_v)) / Vs[-1]
        
        Vs_star = Vs * (1 + 1j * Layer_info[:, 4])
        Vp_star = Vp * (1 + 1j * Layer_info[:, 4])
        
        # Compute layer vertical coordinates
        Layer_vertical_coord = np.zeros(n_Layer)
        for i in range(n_Layer):
            if i == 0:
                Layer_vertical_coord[i] = Surface_z
            else:
                Layer_vertical_coord[i] = Layer_vertical_coord[i-1] - h[i-1]
        
        # Find layer ID
        Layer_ID = 0
        for i in range(n_Layer-1, -1, -1):
            if coords[1] <= Layer_vertical_coord[i]:
                Layer_ID = i
                break
        
        Beta = np.arcsin(Vs_star[Layer_ID] / Vs_star[-1] * np.sin(np.deg2rad(angle_v)))
        Alpha = np.arcsin(Vp_star[Layer_ID] / Vs_star[Layer_ID] * np.sin(Beta))
    
    elif wave_type == 'P':
        t0 = (Surface_z - np.sum(h[0:-1]) - Node_0[1]) * np.cos(np.deg2rad(angle_v)) / Vp[-1]
        
        Vs_star = Vs * (1 + 1j * Layer_info[:, 4])
        Vp_star = Vp * (1 + 1j * Layer_info[:, 4])
        
        # Compute layer vertical coordinates
        Layer_vertical_coord = np.zeros(n_Layer)
        for i in range(n_Layer):
            if i == 0:
                Layer_vertical_coord[i] = Surface_z
            else:
                Layer_vertical_coord[i] = Layer_vertical_coord[i-1] - h[i-1]
        
        # Find layer ID
        Layer_ID = 0
        for i in range(n_Layer-1, -1, -1):
            if coords[1] <= Layer_vertical_coord[i]:
                Layer_ID = i
                break
        
        Beta = np.arcsin(Vs_star[Layer_ID] / Vp_star[-1] * np.sin(np.deg2rad(angle_v)))
        Alpha = np.arcsin(Vp_star[Layer_ID] / Vs_star[Layer_ID] * np.sin(Beta))
    else:
        raise ValueError('Wave type is not correct!')
    
    x0 = coords[0] - Node_0[0]
    y0 = Layer_vertical_coord[Layer_ID] - coords[1]
    
    if np.imag(Alpha) == 0:
        Velo_info_X_layer = Velo_info_X[Layer_ID]
        Velo_info_Y_layer = Velo_info_Y[Layer_ID]
    else:
        ufreq = u[Layer_ID] * (d[Layer_ID] ** y0)
        wfreq = w[Layer_ID] * (d[Layer_ID] ** y0)
        
        if n_Layer == 1:
            ufreq[0, :] = 0
            wfreq[0, :] = 0
        
        Velo_info_X_layer = np.real(ifft(ufreq, len(ufreq[0]), axis=1))
        Velo_info_Y_layer = np.real(ifft(wfreq, len(wfreq[0]), axis=1))
        
        y0 = 0
    
    dt = t[1] - t[0]
    
    # Compute time shifts for different wave components
    t1 = -x0 / Vp[Layer_ID] * np.real(np.sin(Alpha)) + y0 / Vp[Layer_ID] * np.real(np.cos(Alpha)) + t_int - t0
    t2 = -x0 / Vp[Layer_ID] * np.real(np.sin(Alpha)) - y0 / Vp[Layer_ID] * np.real(np.cos(Alpha)) + t_int - t0
    t3 = -x0 / Vs[Layer_ID] * np.real(np.sin(Beta)) + y0 / Vs[Layer_ID] * np.real(np.cos(Beta)) + t_int - t0
    t4 = -x0 / Vs[Layer_ID] * np.real(np.sin(Beta)) - y0 / Vs[Layer_ID] * np.real(np.cos(Beta)) + t_int - t0
    
    # Interpolate velocities
    t_len = len(t)
    
    # Create interpolation functions with extrapolation set to 0
    interp_x1 = interp1d(t, Velo_info_X_layer[0, :t_len], kind='cubic', fill_value=0, bounds_error=False)
    interp_x2 = interp1d(t, Velo_info_X_layer[1, :t_len], kind='cubic', fill_value=0, bounds_error=False)
    interp_x3 = interp1d(t, Velo_info_X_layer[2, :t_len], kind='cubic', fill_value=0, bounds_error=False)
    interp_x4 = interp1d(t, Velo_info_X_layer[3, :t_len], kind='cubic', fill_value=0, bounds_error=False)
    
    interp_y1 = interp1d(t, Velo_info_Y_layer[0, :t_len], kind='cubic', fill_value=0, bounds_error=False)
    interp_y2 = interp1d(t, Velo_info_Y_layer[1, :t_len], kind='cubic', fill_value=0, bounds_error=False)
    interp_y3 = interp1d(t, Velo_info_Y_layer[2, :t_len], kind='cubic', fill_value=0, bounds_error=False)
    interp_y4 = interp1d(t, Velo_info_Y_layer[3, :t_len], kind='cubic', fill_value=0, bounds_error=False)
    
    VeloX = (interp_x1(t1) + interp_x2(t2) + interp_x3(t3) + interp_x4(t4))
    VeloY = (interp_y1(t1) + interp_y2(t2) + interp_y3(t3) + interp_y4(t4))
    
    # Compute displacement, velocity, and acceleration
    U = np.zeros((3, len(t_int)))
    V = np.zeros((3, len(t_int)))
    W = np.zeros((3, len(t_int)))
    
    U[0, :] = cumulative_trapezoid(VeloX, t_int, initial=0)
    U[1, :] = VeloX
    U[2, :] = np.concatenate(([0], np.diff(VeloX) / dt))
    
    V[0, :] = -cumulative_trapezoid(VeloY, t_int, initial=0)
    V[1, :] = -VeloY
    V[2, :] = -np.concatenate(([0], np.diff(VeloY) / dt))
    
    W = V.copy()
    V = U * np.sin(np.deg2rad(angle_h))
    U = U * np.cos(np.deg2rad(angle_h))
    
    return U, V, W
