# Note 01: From Classical CUSUM to Nonparametric E-Detectors

**Track:** Sequential Statistics & Change-Point Detection  
**Date:** December 2026  

---

### 1. Problem Formulation
Consider a sequential stream of observations $X_1, X_2, \dots$ arriving in discrete time. Under normal operating conditions (pre-change regime $\mathcal{H}_0$), observations are drawn from a baseline distribution $P_0$. At an unknown change-point $\tau \ge 1$, the data-generating mechanism shifts to an anomalous regime $P_1$ ($\mathcal{H}_1$).

Following **Lorden's minimax criterion**, our objective is to construct a stopping time $T$ that minimizes the worst-case conditional expected detection delay:

$$\mathcal{J}(T) = \sup_{\tau \ge 1} \mathrm{ess\,sup} \ \mathbb{E}_\tau\left[(T - \tau + 1)^+ \mid \mathcal{F}_{\tau - 1}\right]$$

subject to a strict lower bound on the Average Run Length to false alarm, $`\mathrm{ARL}_0 = \mathbb{E}_{P_0}[T] \ge \gamma`$.

---

### 2. Classical Parametric Approach: Page's CUSUM
When both $P_0$ and $P_1$ have known densities $f_0$ and $f_1$, the log-likelihood ratio at step $t$ is:

$$z_t = \log \frac{f_1(X_t)}{f_0(X_t)}$$

Page's Cumulative Sum (CUSUM) statistic accumulates positive evidence against $\mathcal{H}_0$:

$$W_t = \max(0, W_{t-1} + z_t), \quad W_0 = 0$$

An alarm is triggered at $T_{\mathrm{CUSUM}} = \inf \\{t \ge 1 : W_t \ge h\\}$. Lorden (1971) proved asymptotic minimax optimality as $\gamma \to \infty$, and Moustakides (1986) established exact non-asymptotic optimality.  
**Limitation:** Exact optimality relies on knowing $f_0$ and $f_1$. Under heavy-tailed noise or model misspecification, threshold approximations (such as Siegmund's approximation) break down and outliers induce premature false alarms.

---

### 3. Modern Paradigm: E-Processes & e-CUSUM
To obtain **non-asymptotic guarantees across broad nonparametric classes**, we replace likelihood ratios with **e-variables** ($`E_t \ge 0`$ such that $`\mathbb{E}_{P_0}[E_t \mid \mathcal{F}_{t-1}] \le 1`$).

A non-restarted product $M_t = \prod_{i=1}^t E_i$ ($M_0 = 1$) forms a non-negative **test supermartingale**, which by **Ville's Inequality** controls uniform type-I error over infinite horizons: $\mathbb{P}_{P_0}(\exists t \ge 1 : M_t \ge 1/\alpha) \le \alpha$.

To prevent power loss after long pre-change runs, we use the **e-CUSUM** recursion (Shin, Ramdas & Rinaldo, 2024), restarting the wealth process whenever it drops below unity:

$$S_t = \max(1, S_{t-1}) \cdot E_t, \quad S_0 = 1$$

Alarm is triggered at $T_e = \inf \\{t \ge 1 : S_t \ge 1/\alpha\\}$. Because $S_t = \max_{1 \le k \le t} \prod_{i=k}^t E_i \le \sum_{k=1}^t \prod_{i=k}^t E_i$, $S_t$ satisfies the **e-detector** property $`\mathbb{E}_{P_0}[S_\sigma] \le \mathbb{E}_{P_0}[\sigma]`$ for any stopping time $\sigma$, guaranteeing $\mathrm{ARL}_0 \ge 1/\alpha$ by optional stopping.

---

### 4. Simulation & Empirical Comparison
The script `simulate.py` evaluates three sequential detectors across **2,000 Monte Carlo trials** ($\tau = 150$, target $\mathrm{ARL}_0 \ge 100$ corresponding to $\alpha = 0.01$):

1. **Gaussian CUSUM:** Standard parametric log-likelihood ratio detector calibrated via Monte Carlo to match empirical $\mathrm{ARL}_0 = 100$ under $\mathcal{N}(0, 1)$ ($h \approx 2.82$).
2. **Huber-Clipped CUSUM:** Classical robust M-estimator baseline clipping extreme innovations at $c = 1.5$ before accumulation, similarly calibrated to $\mathrm{ARL}_0 = 100$ under $\mathcal{N}(0, 1)$.
3. **Bounded e-CUSUM:** Nonparametric supermartingale detector using the odd, bounded e-variable:

$$E_t = 1 + \lambda \tanh(X_t), \quad \lambda \in (0, 1]$$

Because $\tanh(\cdot)$ is odd and bounded in $(-1, 1)$, $E_t$ is valid across the **nonparametric class of all distributions symmetric around zero** ($`\mathbb{E}_{P_0}[\tanh(X_t)] = 0`$, giving $`\mathbb{E}_{P_0}[E_t] = 1`$, with $E_t \ge 0$ for $|\lambda| \le 1$; here $\lambda = 0.5$) using the theoretical threshold $\log(1/\alpha) \approx 4.61$.

#### Key Empirical Takeaways (2,000 Monte Carlo Runs)
* **Nominal Gaussian Shift ($`\mathcal{N}(0, 1) \to \mathcal{N}(1, 1)`$):** Parametric Gaussian CUSUM achieves the lowest Expected Detection Delay (EDD) due to exact likelihood optimality; Huber CUSUM and bounded e-CUSUM incur modest efficiency trade-offs (with e-CUSUM additionally operating at a more conservative empirical $\mathrm{ARL}_0 > 100$).
* **Heavy-Tailed Student-*t* Noise ($\nu = 2.5$):** Misspecified Gaussian CUSUM suffers severe $\mathrm{ARL}_0$ collapse due to outlier-induced false alarms prior to $\tau = 150$, whereas both Huber-clipped CUSUM and bounded e-CUSUM preserve high pre-change run lengths.
* **Known Limitation (Pure Scale Shift):** Because $E_t = 1 + \lambda \tanh(X_t)$ is odd in $X_t$, $\mathbb{E}[E_t] = 1$ continues to hold under a pure variance inflation ($\sigma_0 = 1 \to \sigma_1 = 3$ with zero mean shift), illustrating why location-targeted e-variables require even/variance-sensitive betting functions to detect scale changes.

*Note on visualization vs. Monte Carlo horizon:* Each column below displays a single representative sample path over T = 300 steps (τ = 150), whereas the empirical `ARL_0` and `EDD` metrics in the legends are averaged across 2,000 independent runs up to a censoring horizon of `t_max = 1,500` steps.


![CUSUM vs Huber vs E-Process Simulation](./figures/cusum_vs_eprocess.png)


---

Reference C++20 zero-allocation implementation: [seq-change-conformal](Borod-Research/seq-change-conformal).

### References
1. Page, E. S. (1954). *Continuous inspection schemes*. Biometrika, 41(1/2), 100–115.
2. Lorden, G. (1971). *Procedures for reacting to a change in distribution*. Annals of Mathematical Statistics, 42(6), 1897–1908.
3. Moustakides, G. V. (1986). *Optimal stopping times for detecting changes in distributions*. Annals of Statistics, 14(4), 1379–1387.
4. Shin, J., Ramdas, A., & Rinaldo, A. (2024). *E-detectors: A nonparametric framework for sequential change-point detection*. New England Journal of Statistics and Data Science, 2(1), 1–28.
