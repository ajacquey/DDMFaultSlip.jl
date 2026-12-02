import numpy as np
import matplotlib.pyplot as plt
plt.style.use('../../publication.mplstyle')

def plot_figure():

    # Read continuation
    t_cont, delta_cont, ar_cont = np.loadtxt("outputs/slip_weakening_friction_2D_cont_f_0.6_p_0.5_tau_0.55.csv", delimiter=",", skiprows=1, usecols=[0,1,2], unpack=True)
    t_cont = np.insert(t_cont, 0, 0.0, axis=0)
    delta_cont = np.insert(delta_cont, 0, 0.0, axis=0)
    ar_cont = np.insert(ar_cont, 0, 0.0, axis=0)

    # Read simulation
    data = np.genfromtxt("outputs/slip_weakening_friction_2D_f_0.6_p_0.5_tau_0.55.csv", delimiter=",", names=True)
    t, delta, ar = data["time"], data["delta"], data["R_r"]

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5), constrained_layout=True)

    # Plots
    axes[0].plot(t_cont, ar_cont, ls="--", color="xkcd:gray")
    axes[1].plot(t_cont, delta_cont, ls="--", color="xkcd:gray", label="Numerical continuation")
    axes[0].plot(np.sqrt(t), ar, color="k")
    axes[1].plot(np.sqrt(t), delta, color="k", label="DDM results")

    # Legend
    axes[1].legend(loc="upper left")
    # Limits
    axes[0].set_xlim(left=0, right=15)
    axes[1].set_xlim(left=0, right=15)
    axes[0].set_ylim(bottom=0, top=15)
    axes[1].set_ylim(bottom=0, top=2.5)
    
    # Labels 
    axes[0].set_xlabel(r"Normalized time, $\sqrt{\alpha^{\prime} t} / a_{w}$")
    axes[1].set_xlabel(r"Normalized time, $\sqrt{\alpha^{\prime} t} / a_{w}$")
    axes[0].set_ylabel(r"Crack length, $a\left(t\right) / a_{w}$")
    axes[1].set_ylabel(r"Peak slip, $\delta\left(x=0\right) / \delta_{w}$")

    # Annotations
    axes[0].text(0.05*15, 0.9*15, r"$f_{r}/f_{p} = 0.6$", horizontalalignment="left", verticalalignment="center")
    axes[0].text(0.05*15, 0.8*15, r"$\Delta p/\sigma^{\prime}_{0} = 0.5$", horizontalalignment="left", verticalalignment="center")
    axes[0].text(0.05*15, 0.7*15, r"$\tau_{0}/\tau_{p} = 0.55$", horizontalalignment="left", verticalalignment="center")
    
    fig.savefig("slip-weakening-friction-2D.png", format="PNG", bbox_inches="tight", dpi=300)

if __name__ == '__main__':
    plot_figure()