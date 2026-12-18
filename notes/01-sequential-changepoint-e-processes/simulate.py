import os
import numpy as np
import matplotlib.pyplot as plt


def calibrate_threshold(detector_type: str, mu_shift: float, target_arl: float = 100.0, c_huber: float = 1.5, n_trials: int = 2000, seed: int = 123) -> float:
    """Calibrates threshold h via Monte Carlo to match target ARL_0 under N(0, 1)."""
    rng = np.random.default_rng(seed)
    k = mu_shift / 2.0
    low, high = 0.5, 10.0

    for _ in range(20):
        mid = 0.5 * (low + high)
        run_lengths = np.empty(n_trials, dtype=np.int32)
        for i in range(n_trials):
            w = 0.0
            t = 0
            while w < mid and t < 2000:
                t += 1
                x = rng.normal(0.0, 1.0)
                if detector_type == "huber":
                    x = np.clip(x, -c_huber, c_huber)
                w = max(0.0, w + mu_shift * (x - k))
            run_lengths[i] = t
        if np.mean(run_lengths) < target_arl:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def compute_trajectories(x: np.ndarray, mu_shift: float, lam: float = 0.5, c_huber: float = 1.5):
    """Computes trajectories for Gaussian CUSUM, Huber CUSUM, and Bounded e-CUSUM."""
    n = len(x)
    k = mu_shift / 2.0

    w_gauss = np.zeros(n)
    w_huber = np.zeros(n)
    s_eproc = np.ones(n)

    for t in range(1, n):
        # 1. Parametric Gaussian CUSUM
        w_gauss[t] = max(0.0, w_gauss[t - 1] + mu_shift * (x[t] - k))

        # 2. Huber-Clipped CUSUM
        x_clip = np.clip(x[t], -c_huber, c_huber)
        w_huber[t] = max(0.0, w_huber[t - 1] + mu_shift * (x_clip - k))

        # 3. Bounded Nonparametric e-CUSUM
        e_t = 1.0 + lam * np.tanh(x[t])
        s_eproc[t] = max(1.0, s_eproc[t - 1]) * e_t

    return w_gauss, w_huber, np.log(s_eproc)


def evaluate_monte_carlo(scenario: str, h_gauss: float, h_huber: float, h_eproc: float, mu_shift: float = 1.0, lam: float = 0.5, c_huber: float = 1.5, n_trials: int = 2000, seed: int = 999):
    """Evaluates empirical ARL_0 (under H_0) and Expected Detection Delay (post-change)."""
    rng = np.random.default_rng(seed)
    k = mu_shift / 2.0
    max_steps = 1500

    # --- Part 1: Empirical ARL_0 under H_0 ---
    arl_g, arl_h, arl_e = [], [], []
    for _ in range(n_trials):
        if scenario == "gauss":
            stream = rng.normal(0.0, 1.0, size=max_steps)
        elif scenario == "student":
            stream = rng.standard_t(df=2.5, size=max_steps)
        else:  # scale shift H_0 is still N(0, 1)
            stream = rng.normal(0.0, 1.0, size=max_steps)

        wg = wh = 0.0
        se = 1.0
        tg = th = te = max_steps

        for t in range(max_steps):
            xt = stream[t]
            if tg == max_steps:
                wg = max(0.0, wg + mu_shift * (xt - k))
                if wg >= h_gauss:
                    tg = t + 1
            if th == max_steps:
                wh = max(0.0, wh + mu_shift * (np.clip(xt, -c_huber, c_huber) - k))
                if wh >= h_huber:
                    th = t + 1
            if te == max_steps:
                se = max(1.0, se) * (1.0 + lam * np.tanh(xt))
                if np.log(se) >= h_eproc:
                    te = t + 1
            if tg < max_steps and th < max_steps and te < max_steps:
                break

        arl_g.append(tg)
        arl_h.append(th)
        arl_e.append(te)

    # --- Part 2: Expected Detection Delay (EDD) under H_1 (change at t=0) ---
    edd_g, edd_h, edd_e = [], [], []
    for _ in range(n_trials):
        if scenario == "gauss":
            stream = rng.normal(mu_shift, 1.0, size=max_steps)
        elif scenario == "student":
            stream = rng.standard_t(df=2.5, size=max_steps) + mu_shift
        else:  # Pure scale shift: sigma 1 -> 3, zero mean shift
            stream = rng.normal(0.0, 3.0, size=max_steps)

        wg = wh = 0.0
        se = 1.0
        tg = th = te = max_steps

        for t in range(max_steps):
            xt = stream[t]
            if tg == max_steps:
                wg = max(0.0, wg + mu_shift * (xt - k))
                if wg >= h_gauss:
                    tg = t + 1
            if th == max_steps:
                wh = max(0.0, wh + mu_shift * (np.clip(xt, -c_huber, c_huber) - k))
                if wh >= h_huber:
                    th = t + 1
            if te == max_steps:
                se = max(1.0, se) * (1.0 + lam * np.tanh(xt))
                if np.log(se) >= h_eproc:
                    te = t + 1
            if tg < max_steps and th < max_steps and te < max_steps:
                break

        edd_g.append(tg)
        edd_h.append(th)
        edd_e.append(te)

    return {
        "arl": (np.mean(arl_g), np.mean(arl_h), np.mean(arl_e)),
        "edd": (np.mean(edd_g), np.mean(edd_h), np.mean(edd_e)),
    }


def run_simulation(seed: int = 7):
    n_steps = 300
    tau = 150
    mu_shift = 1.0
    alpha = 0.01  # Target ARL_0 >= 100
    lam = 0.5
    c_huber = 1.5

    print("Calibrating thresholds via Monte Carlo...")
    h_gauss = calibrate_threshold("gauss", mu_shift, target_arl=1.0 / alpha)
    h_huber = calibrate_threshold("huber", mu_shift, target_arl=1.0 / alpha, c_huber=c_huber)
    h_eproc = np.log(1.0 / alpha)

    print(f"Calibrated Thresholds -> Gaussian CUSUM: {h_gauss:.2f} | Huber CUSUM: {h_huber:.2f} | e-CUSUM Bound: {h_eproc:.2f}\n")

    # Run 2,000-trial Monte Carlo evaluation
    mc_gauss = evaluate_monte_carlo("gauss", h_gauss, h_huber, h_eproc, mu_shift, lam, c_huber)
    mc_student = evaluate_monte_carlo("student", h_gauss, h_huber, h_eproc, mu_shift, lam, c_huber)
    mc_scale = evaluate_monte_carlo("scale", h_gauss, h_huber, h_eproc, mu_shift, lam, c_huber)

    print("=== Monte Carlo Summary (2,000 Runs, Target ARL_0 >= 100) ===")
    for name, res in [("1. Gaussian Shift N(0,1)->N(1,1)", mc_gauss),
                      ("2. Heavy-Tailed Student-t (df=2.5)", mc_student),
                      ("3. Pure Scale Shift (sigma: 1->3)", mc_scale)]:
        print(f"{name}:")
        print(f"   Empirical ARL_0 -> Gauss: {res['arl'][0]:6.1f} | Huber: {res['arl'][1]:6.1f} | e-CUSUM: {res['arl'][2]:6.1f}")
        print(f"   Expected Delay  -> Gauss: {res['edd'][0]:6.1f} | Huber: {res['edd'][1]:6.1f} | e-CUSUM: {res['edd'][2]:6.1f}")

    # Generate representative trajectories for plotting
    rng = np.random.default_rng(seed)

    x_gauss = rng.normal(0.0, 1.0, size=n_steps)
    x_gauss[tau:] += mu_shift

    x_student = rng.standard_t(df=2.5, size=n_steps)
    x_student[tau:] += mu_shift

    x_scale = rng.normal(0.0, 1.0, size=n_steps)
    x_scale[tau:] = rng.normal(0.0, 3.0, size=n_steps - tau)

    scenarios = [
        ("A: Nominal Gaussian Shift\n$\\mathcal{N}(0,1) \\to \\mathcal{N}(1,1)$", x_gauss, mc_gauss),
        ("B: Heavy-Tailed Student-$t$\n($\\nu=2.5$, Location Shift $\\mu=1$)", x_student, mc_student),
        ("C: Pure Scale Shift (Limitation)\n($\\sigma: 1 \\to 3$, Zero Mean Shift)", x_scale, mc_scale),
    ]

    os.makedirs("figures", exist_ok=True)
    plt.style.use("dark_background")
    fig, axes = plt.subplots(4, 3, figsize=(16, 10.5), sharex=True)

    for col, (title, x, mc) in enumerate(scenarios):
        wg, wh, log_se = compute_trajectories(x, mu_shift, lam, c_huber)

        # Row 0: Raw Stream
        axes[0, col].plot(x, color="#888888", lw=0.85, label="Stream $X_t$")
        axes[0, col].axvline(tau, color="#ff5555", ls="--", lw=1.1, label=f"$\\tau={tau}$")
        axes[0, col].set_title(title, fontsize=10.5, pad=8)
        axes[0, col].legend(loc="upper left", frameon=False, fontsize=8)

        # Row 1: Gaussian CUSUM
        axes[1, col].plot(wg, color="#4ea8de", lw=1.4, label=f"Gauss CUSUM (ARL$_0$={mc['arl'][0]:.0f}, EDD={mc['edd'][0]:.1f})")
        axes[1, col].axhline(h_gauss, color="#f4a261", ls=":", lw=1.1, label=f"$h={h_gauss:.2f}$")
        axes[1, col].axvline(tau, color="#ff5555", ls="--", lw=1.1)
        axes[1, col].legend(loc="upper left", frameon=False, fontsize=8)

        # Row 2: Huber-Clipped CUSUM
        axes[2, col].plot(wh, color="#c77dff", lw=1.4, label=f"Huber CUSUM (ARL$_0$={mc['arl'][1]:.0f}, EDD={mc['edd'][1]:.1f})")
        axes[2, col].axhline(h_huber, color="#f4a261", ls=":", lw=1.1, label=f"$h={h_huber:.2f}$")
        axes[2, col].axvline(tau, color="#ff5555", ls="--", lw=1.1)
        axes[2, col].legend(loc="upper left", frameon=False, fontsize=8)

        # Row 3: Bounded e-CUSUM
        axes[3, col].plot(log_se, color="#52b788", lw=1.4, label=f"Bounded e-CUSUM (ARL$_0$={mc['arl'][2]:.0f}, EDD={mc['edd'][2]:.1f})")
        axes[3, col].axhline(h_eproc, color="#f4a261", ls=":", lw=1.1, label=f"$\\log(1/\\alpha)={h_eproc:.2f}$")
        axes[3, col].axvline(tau, color="#ff5555", ls="--", lw=1.1)
        axes[3, col].set_xlabel("Time Step $t$", fontsize=9)
        axes[3, col].legend(loc="upper left", frameon=False, fontsize=8)

    axes[0, 0].set_ylabel("$X_t$")
    axes[1, 0].set_ylabel("Gauss $W_t$")
    axes[2, 0].set_ylabel("Huber $W_t$")
    axes[3, 0].set_ylabel("Log e-CUSUM")

    for ax in axes.flat:
        ax.grid(True, alpha=0.15)

    plt.tight_layout()
    plt.savefig("figures/cusum_vs_eprocess.png", dpi=200)
    print("\nSaved 2,000-run Monte Carlo comparison figure to figures/cusum_vs_eprocess.png")


if __name__ == "__main__":
    run_simulation()
