# Math Notes

## 1) Strapdown INS (Quaternion Form)

State (practical MVP form):

- position: $\mathbf{p} = [x, y, z]^T$
- velocity: $\mathbf{v} = [v_x, v_y, v_z]^T$
- orientation quaternion (body to nav): $\mathbf{q}_{nb}$

### Quaternion propagation from gyro

Given body angular rate $\boldsymbol{\omega}_b$ and step $\Delta t$:

$$
\theta = \|\boldsymbol{\omega}_b\|\Delta t,
\quad
\mathbf{u} = \frac{\boldsymbol{\omega}_b}{\|\boldsymbol{\omega}_b\|}
$$

Increment quaternion:

$$
\delta\mathbf{q} =
\begin{bmatrix}
\cos(\theta/2) \\
\mathbf{u}\sin(\theta/2)
\end{bmatrix}
$$

Update:

$$
\mathbf{q}_{k+1} = \operatorname{norm}(\mathbf{q}_k \otimes \delta\mathbf{q})
$$

### Specific force to navigation acceleration

Accelerometer provides specific force $\mathbf{f}_b$.
Rotate to navigation frame and add gravity:

$$
\mathbf{a}_n = \mathbf{R}(\mathbf{q}_{nb})\mathbf{f}_b + \mathbf{g}_n
$$

For ENU:

$$
\mathbf{g}_n = [0, 0, -g]^T
$$

### Velocity and position integration

$$
\mathbf{v}_{k+1} = \mathbf{v}_k + \mathbf{a}_n\Delta t
$$

$$
\mathbf{p}_{k+1} = \mathbf{p}_k + \mathbf{v}_{k+1}\Delta t
$$

## 2) Stationary Detection and ZUPT

A sample is considered static when:

$$
\left|\|\mathbf{f}_b\| - g\right| < \tau_a
\quad \land \quad
\|\boldsymbol{\omega}_b\| < \tau_\omega
$$

with minimum segment duration constraint.

During static segments:

- ZUPT suppresses velocity drift (hard or soft gain)
- optional ZARU adapts gyro bias estimate toward measured gyro

## 3) Vertical EKF With Barometer Updates

Vertical filter state:

$$
\mathbf{x} = [z, v_z, b_{a_z}]^T
$$

### Prediction

Using vertical nav acceleration $a_z$ and step $\Delta t$:

$$
a_z^{corr} = a_z - b_{a_z}
$$

$$
z_{k+1} = z_k + v_{z,k}\Delta t + \tfrac{1}{2}a_z^{corr}\Delta t^2
$$

$$
v_{z,k+1} = v_{z,k} + a_z^{corr}\Delta t
$$

$$
b_{a_z, k+1} = b_{a_z,k}
$$

Linearized transition:

$$
\mathbf{F} =
\begin{bmatrix}
1 & \Delta t & -\tfrac{1}{2}\Delta t^2 \\
0 & 1 & -\Delta t \\
0 & 0 & 1
\end{bmatrix}
$$

Covariance prediction:

$$
\mathbf{P}_{k+1}^{-} = \mathbf{F}\mathbf{P}_k\mathbf{F}^T + \mathbf{Q}
$$

### Measurement update (baro altitude)

Measurement model:

$$
z_{baro} = [1\;0\;0]\mathbf{x} + v
$$

with variance $R$ from fused barometer confidence.

Standard Kalman update:

$$
\mathbf{K} = \mathbf{P}^{-}\mathbf{H}^T(\mathbf{H}\mathbf{P}^{-}\mathbf{H}^T + R)^{-1}
$$

$$
\mathbf{x}^{+} = \mathbf{x}^{-} + \mathbf{K}(z_{baro} - \mathbf{H}\mathbf{x}^{-})
$$

$$
\mathbf{P}^{+} = (\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}^{-}
$$

The corrected $z$ and $v_z$ are written back into the 3D INS state each step.

## 4) Multi-IMU Fusion

Each IMU stream is interpolated onto a common timeline with max-gap validity constraints.

Weighted mean mode (per axis):

$$
\hat{s}(t) = \frac{\sum_i w_i s_i(t)}{\sum_i w_i}
$$

Median mode (per axis):

$$
\hat{s}(t) = \operatorname{median}_i\{s_i(t)\}
$$

Diagnostics include residual RMS per IMU, drop rate, and disagreement statistics.

## 5) BARO Fusion

Barometric altitude can come from direct altitude channel or pressure conversion:

$$
h = 44330\left(1 - \left(\frac{p}{p_0}\right)^{0.190263}\right)
$$

Two streams are fused by weighted mean or median, then smoothed.
The fused variance/confidence informs vertical EKF measurement noise.

## 6) Metrics (Evaluation-Only)

After estimation is complete:

- Endpoint error: Euclidean final-point distance.
- RMS crosstrack error: RMS distance from estimate points to nearest segment of reference track.

GPS never feeds back into estimator states.
