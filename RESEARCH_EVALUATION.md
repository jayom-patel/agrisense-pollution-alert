# RESEARCH_EVALUATION.md — Mathematical Formulation & Experimental Reference

This document summarizes the exact mathematical formulations implemented in **AgriGuard-VS / AgriSense** Modules A, B, and C for direct inclusion in IEEE / Springer research papers and Indian Patent Section 3(k) technical-effect specifications.

---

## 1. Module A: Wind-Driven 2D Lagrangian/Gaussian Plume Pre-Arrival Model
**Implementation:** `src/models/plume_forecaster.py` (`forecast_plume_intersection`)

### 1.1 Local Tangent Projection & Wind Advection
Given parcel centroid $(\phi_0, \lambda_0)$ and an upwind emission source $(\phi_s, \lambda_s)$ within buffer radius $R = 40\text{ km}$, geographic coordinates are mapped to local Cartesian meters $(x_0, y_0)$:
$$x_0 = (\lambda_s - \lambda_0) \cdot 111320 \cos(\phi_0), \qquad y_0 = (\phi_s - \phi_0) \cdot 111320$$

For hourly meteorological wind speed $u_h$ ($\text{m/s}$) and meteorological "FROM" direction $\theta_h$ (degrees clockwise from North), the advection velocity vector $(v_{x,h}, v_{y,h})$ is:
$$v_{x,h} = -u_h \sin(\theta_h), \qquad v_{y,h} = -u_h \cos(\theta_h)$$

Over discrete hourly steps $h = 1, \dots, H$ ($H \in [6, 48]$, $\Delta t = 3600\text{ s}$), the puff center $(p_{x,h}, p_{y,h})$ and cumulative path length $L_h$ evolve as:
$$p_{x,h} = p_{x,h-1} + v_{x,h}\Delta t, \qquad p_{y,h} = p_{y,h-1} + v_{y,h}\Delta t, \qquad L_h = L_{h-1} + \Delta t\sqrt{v_{x,h}^2 + v_{y,h}^2}$$

### 1.2 Parcel Box Miss Distance & Gaussian Plume Dispersion
For parcel half-extents $(W_x, W_y)$ clamped to $\ge 500\text{ m}$, the Euclidean miss distance $d_{\text{box},h}$ to the geofenced rectangle is:
$$d_{\text{box},h} = \sqrt{\max\!\left(0, |p_{x,h}| - W_x\right)^2 + \max\!\left(0, |p_{y,h}| - W_y\right)^2}$$

Lateral rural-suburban Pasquill-Gifford dispersion width $\sigma_y(L_h)$, planetary boundary layer height ($\text{PBLH}_h$) confinement factor $\gamma_h$, and first-order chemical/deposition decay $\eta_h$ yield the dimensionless source impact $I_{s,h}$:
$$\sigma_y(L_h) = \max\!\left(450,\; \frac{0.22\, L_h}{\sqrt{1 + 0.0004\, L_h}}\right), \qquad \gamma_h = \text{clip}\!\left(\frac{800}{\max(\text{PBLH}_h, 160)},\; 0.55,\; 2.2\right)$$
$$I_{s,h} = Q_s \cdot \gamma_h \cdot \exp\!\left(-\frac{L_h}{65000}\right) \cdot \exp\!\left(-\frac{d_{\text{box},h}^2}{2\sigma_y(L_h)^2}\right)$$
where $Q_s$ is the source emission intensity prior (`PUNE_EMISSION_PRIORS` / FIRMS FRP).

### 1.3 Intersection Probability & Source Attribution
Let $D_{\text{peak}} = \max_h \sum_s I_{s,h}$. The parcel intersection probability $P_{\text{hit}} \in [0, 0.99]$ is mapped via:
$$P_{\text{hit}} = \begin{cases} 2\,D_{\text{peak}}, & D_{\text{peak}} < 0.03 \\ \text{clip}\!\left(\dfrac{1}{1 + \exp(-4.2\,(D_{\text{peak}} - 0.35))},\; 0,\; 0.99\right), & \text{otherwise} \end{cases}$$
Hours satisfying $\sum_s I_{s,h} \ge 0.25$ define the pre-arrival window $[h_{\min}, h_{\max}]$, and cumulative source mass across `{Industrial/Urban Drift, Biomass/Stubble Burning, Local Dust/Aerosol}` determines the dominant source attribution tag and confidence score.

---

## 2. Module B: Crop-Specific Virtual Stomatal Uptake & Risk Score (VSURS)
**Implementation:** `src/models/stomatal_risk_engine.py` (`compute_vpd_kpa`, `compute_stomatal_conductance_proxy`, `compute_vsurs`)

### 2.1 Vapor Pressure Deficit (Tetens Formula)
Given air temperature $T$ (°C) and relative humidity $RH \in [0, 100]$ (%):
$$e_s(T) = 0.6108 \exp\!\left(\frac{17.27\, T}{T + 237.3}\right)\; [\text{kPa}], \qquad \text{VPD} = \max\!\left(0,\; e_s(T)\left(1 - \frac{RH}{100}\right)\right)$$

### 2.2 Dimensionless Stomatal Conductance Proxy ($g_s \in [0, 1]$)
Modeled multiplicatively from diurnal photosynthetic light ($f_{\text{light}}$), crop thermal suitability ($f_{\text{temp}}$), and VPD-driven stomatal closure ($f_{\text{VPD}}$):
$$f_{\text{light}}(t_{\text{IST}}) = \begin{cases} 0.08 + 0.92 \sin\!\left(\dfrac{\pi\,(t_{\text{IST}} - 6)}{12}\right), & 6 \le t_{\text{IST}} \le 18 \\ 0.08, & \text{otherwise} \end{cases}$$
$$f_{\text{temp}}(T) = \begin{cases} 0.05, & T \le T_{\min} \text{ or } T \ge T_{\max} \\ 0.15 + 0.85 \dfrac{T - T_{\min}}{\max(1, T_{\text{opt}} - T_{\min})}, & T_{\min} < T \le T_{\text{opt}} \\ 0.15 + 0.85 \dfrac{T_{\max} - T}{\max(1, T_{\max} - T_{\text{opt}})}, & T_{\text{opt}} < T < T_{\max} \end{cases}$$
$$f_{\text{VPD}}(\text{VPD}) = \begin{cases} 1, & \text{VPD} \le \text{VPD}_{\text{opt}} \\ \dfrac{1}{1 + \left(\dfrac{\text{VPD} - \text{VPD}_{\text{opt}}}{\max(0.3, \text{VPD}_{\text{crit}} - \text{VPD}_{\text{opt}})}\right)^2}, & \text{VPD} > \text{VPD}_{\text{opt}} \end{cases}$$
$$g_s = \text{clip}\!\left(f_{\text{light}} \cdot f_{\text{temp}} \cdot f_{\text{VPD}},\; 0,\; 1\right)$$

### 2.3 Multi-Pollutant Biological Uptake Fusion (VSURS)
Each Sentinel-5P band $k \in \{\text{NO}_2, \text{SO}_2, \text{O}_3, \text{AER\_AI}\}$ is normalized between regional background $b_k$ and severe anchor $s_k$:
$$\tilde{C}_k = \text{clip}\!\left(\frac{C_k - b_k}{\max(10^{-9},\, s_k - b_k)},\; 0,\; 1.4\right), \qquad A_{\text{amb}} = \sum_{k} \alpha_{c,k}\, \tilde{C}_k$$
where $\alpha_{c,k}$ are crop-specific pollutant weights ($\sum_k \alpha_{c,k} = 1$). Coupling $A_{\text{amb}}$ with stomatal conductance $g_s$ (retaining a 20% non-stomatal surface deposition floor) and phenological stage weight $W_{\text{crop},\text{stage}}$ yields:
$$\text{VSURS} = \text{clip}\!\left(100 \cdot A_{\text{amb}} \cdot (0.20 + 0.80\, g_s) \cdot W_{\text{crop},\text{stage}},\; 0,\; 100\right)$$
Risk tiers: **Low** ($<25$), **Moderate** ($25\text{–}50$), **High** ($50\text{–}75$), **Severe** ($\ge 75$).

---

## 3. Module C: Time-Lagged NDRE vs. NDMI Stress Disentangler
**Implementation:** `src/models/stress_disentangler.py` (`disentangle_crop_stress`)

### 3.1 Spectral Indices & Healthy Quartile Residuals
From cloud-masked (`SCL` classes 4–7) Sentinel-2 SR imagery (`B4`, `B5`, `B8`, `B11`):
$$\text{NDVI} = \frac{B8 - B4}{B8 + B4}, \qquad \text{NDRE} = \frac{B8 - B5}{B8 + B5}, \qquad \text{NDMI} = \frac{B8 - B11}{B8 + B11}$$

Using the 75th percentile $Q_{0.75}(\cdot)$ as a robust healthy canopy baseline, daily spectral anomalies and losses are:
$$\Delta_I(t) = I(t) - Q_{0.75}(I), \qquad L_I(t) = -\Delta_I(t), \qquad I \in \{\text{NDVI}, \text{NDRE}, \text{NDMI}\}$$

### 3.2 Lagged Cross-Correlation Scan ($\tau \in [3, 14]\text{ days}$)
For each lag $\tau \in \{3, 4, \dots, 14\}$ days against daily pollution/VSURS load $P(t)$:
$$r_{\text{NDRE}}(\tau) = \text{Pearson}\!\left(P(t - \tau),\; L_{\text{NDRE}}(t)\right), \qquad r_{\text{NDMI}}(\tau) = \text{Pearson}\!\left(P(t - \tau),\; L_{\text{NDMI}}(t)\right)$$
$$\tau^* = \arg\max_{\tau \in [3,14]} r_{\text{NDRE}}(\tau), \qquad r^* = r_{\text{NDRE}}(\tau^*)$$

### 3.3 Differential Attribution Decision Logic
Let recent 7-day drops be $D_{\text{NDRE}} = \max(0, -\min_{t \in \text{last } 7} \Delta_{\text{NDRE}}(t))$ and $D_{\text{NDMI}} = \max(0, -\min_{t \in \text{last } 7} \Delta_{\text{NDMI}}(t))$, and let $t_{\text{onset},I} = \min\{t : \Delta_I(t) \le -0.04\}$:
1. **Water/Moisture Stress:** Triggered when $D_{\text{NDMI}} \ge 0.045$ and either $t_{\text{onset,NDMI}} < t_{\text{onset,NDRE}}$ or $r^* < 0.35$ (preventing false pollution alarms during drought).
2. **High-Probability Pollution-Induced Phytotoxicity:** Triggered when $D_{\text{NDRE}} \ge 0.035$, $r^* \ge 0.40$, and $D_{\text{NDMI}} < 0.04$.
3. **Compound Stress (Pollution + Moisture Deficit):** Triggered when both $D_{\text{NDRE}}$ and $D_{\text{NDMI}}$ show significant decline ($D_{\text{NDMI}} \ge 0.045$ with $D_{\text{NDRE}} \ge 0.05, r^* \ge 0.45$, or concurrent $\ge 0.045$ drops).
4. **Healthy / Baseline Variability:** Otherwise.

---

## 4. Verification Summary (Observed Run)
- Automated suite (`pytest --cov=src --cov=agrisense`): **31 passed** (`83%` overall coverage across `src` + `agrisense`; `92%–99%` across `plume_forecaster.py`, `stomatal_risk_engine.py`, `paow.py`, `pw_cpsi.py`, `downscaler.py`, and `evidence_ledger.py`).
- Reproducible paper outputs (`scripts/reproduce_paper_figures.py`): saved in `data/paper_reproduction_summary.json`.
