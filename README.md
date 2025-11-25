# Inclined Plane Wave Analysis

Python and MATLAB implementations for analyzing seismic wave propagation through layered soil media subjected to the inclined inclident plane waves. This tool computes the free-field response (displacement, velocity, and acceleration) at any point in a stratified soil deposit subjected to obliquely incident seismic plane waves (i.e., P and SV).

## Features

- **Wave Types**: Supports both P-waves and SV-waves
- **Layered Medium**: Handles multi-layered soil profiles with different properties
- **3D Analysis**: Computes response in three-dimensional space with arbitrary incidence angles
- **Material Damping**: Incorporates hysteretic damping for each soil layer
- **Flexible Input**: Uses acceleration time history data (e.g., earthquake records)
- **Visualization**: Generates comprehensive plots of displacement, velocity, and acceleration responses

## Theory

The code implements the theory of wave propagation in layered elastic half-spaces, accounting for:
- Oblique incidence angles (horizontal and vertical)
- P-wave and S-wave coupling at layer interfaces
- Complex wave velocities with material damping
- Reflection and refraction at layer boundaries
- Phase shifts due to wave travel through layers

## Installation

### Requirements

- Python 3.7+
- NumPy
- SciPy
- Matplotlib

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/Inclined-Plane-Wave.git
cd Inclined-Plane-Wave

# Install required packages
pip install numpy scipy matplotlib
```

Or using conda:

```bash
conda install numpy scipy matplotlib
```

## Usage

### Basic Example

```python
python Main.py
```

### Input Parameters

Edit `Main.py` to configure your analysis:

1. **Wave Type**
   ```python
   wave_type = 'SV'  # Options: 'SV' or 'P'
   ```

2. **Layer Information** (Thickness, Density, Vs, Poisson's Ratio, Damping)
   ```python
   Layer_info = np.array([
       [40,  1600,  250, 0.35, 0.05],  # Layer 1
       [40,  1800,  500, 0.30, 0.05],  # Layer 2
       [170, 2000, 1000, 0.25, 0.02],  # Layer 3
       [700, 2000, 1000, 0.25, 0.02]   # Bedrock
   ])
   ```

3. **Incidence Angles**
   ```python
   angle_h = 45  # Horizontal angle (degrees)
   angle_v = 60  # Vertical angle from horizontal (degrees)
   ```

4. **Query Points**
   ```python
   coords = np.array([0, 0, 0])  # [x, y, z] coordinates
   Node_0 = np.array([-250, -400, -250])  # Wave initiation point
   Surface_z = 0  # Surface elevation
   ```

### Input Data Format

The acceleration time history should be in CSV format with two columns:
- Column 1: Time (seconds)
- Column 2: Acceleration (in units of g)

Example (`Northridge.csv`):
```
0.000,0.003490947
0.005,0.003492999
0.010,0.003494834
...
```

## Output

### Data Files

- `DRM_input_data.npz`: Contains all computed response data including:
  - `ut`, `wt`: Time-domain displacement responses
  - `u`, `w`: Frequency-domain responses
  - `d_unit`: Phase shift matrices
  - Layer and angle information

### Plots

The code generates a 3×3 subplot figure showing:
- **Row 1**: Displacement components (Ux, Uy, Uz)
- **Row 2**: Velocity components (Vx, Vy, Vz)
- **Row 3**: Acceleration components (Ax, Ay, Az)

**Note**: x and y are the two horizontal components, while z is the vertical component.

## Code Structure

```
Inclined-Plane-Wave/
├── Python/                          # Python implementation
│   ├── Main.py                      # Main analysis script
│   ├── fun_get_response_layer_3d.py # 3D response computation function
│   └── Northridge.csv               # Example seismic data
├── Matlab/                          # MATLAB implementation
│   ├── Main.m
│   ├── fun_GetResponse_layer_3D.m
│   └── Northridge.csv               # Example seismic data
├── README.md
└── LICENSE
```

## Functions

### `Main.py`
Main script that:
1. Loads seismic acceleration data
2. Computes soil properties (shear modulus, wave velocities)
3. Performs frequency-domain analysis
4. Solves for wave amplitudes in each layer
5. Transforms results back to time domain
6. Visualizes the response

### `fun_get_response_layer_3d.py`
Computes the 3D seismic response at specified coordinates considering:
- Coordinate transformation based on horizontal angle
- Layer identification based on depth
- Wave arrival times for different ray paths
- Interpolation of time-shifted responses

## Applications

This tool is useful for:
- Domain Reduction Method (DRM) in seismic analysis
- Site response analysis with oblique incidence
- Seismic wave scattering problems
- Soil-structure interaction studies
- Earthquake engineering research

## References

If you use this code in your research, please cite our publication:
- Wenyang Zhang, Yufeng Dong, Efficient modeling and simulation of 3D time-domain seismic plane P and SV waves in multilayered half-space with arbitrary incident angles, Soil Dynamics and Earthquake Engineering, Volume 201, 2026, 109969, ISSN 0267-7261, https://doi.org/10.1016/j.soildyn.2025.109969.


## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions or issues, please open an issue on GitHub or contact wzhang@tacc.utexas.edu.

