import matplotlib.pyplot as plt
import torch
from qnmnet.torch_util import device
import numpy as np

def plot_samples(design, frequency, S_true, S_pred=None):

    n_samples = design.shape[0]
    fig, axs = plt.subplots(n_samples, 2, figsize=(5.9, 0.25*5.9*n_samples+0.5), gridspec_kw={"width_ratios": (1, 3)})
    for i in range(n_samples):

        thickness, polygon = physical_design(design[i])

        ax = axs[i][0]
        ax.plot(polygon[:,0], polygon[:,1], "k-", linewidth=1)
        ax.set_facecolor("#e6e6e6")
        ax.text(-650, 520, f"${thickness:.0f}\,$nm", fontsize=10)
        ax.fill(polygon[:,0], polygon[:,1], "w", alpha=1.0)
        ax.set_xlim(-700, 700)
        ax.set_ylim(-700, 700)
        ax.set_xticks([])
        ax.axes.set_yticks([])
        ax.set_aspect("equal")

        func = lambda x: np.abs(x)**2

        ax = axs[i][1]
        if S_pred is None: alpha=1.0
        else: alpha = 0.5
        ax.plot(frequency[i], func(S_true[i,:,0,0]), "C0-", label="Simulated Re$(S_{11})$", alpha=alpha, linewidth=2)
        ax.plot(frequency[i], func(S_true[i,:,1,0]), "C1-", label="Simulated Re$(S_{21})$", alpha=alpha, linewidth=2)

        if not S_pred is None:
            ax.plot(frequency[i], func(S_pred[i,:,0,0]), "C0--", label="Predicted Re$(S_{11})$", linewidth=1.5)
            ax.plot(frequency[i], func(S_pred[i,:,1,0]), "C1--", label="Predicted Re$(S_{21})$", linewidth=1.5)
        
        ax.set_ylim([-0.1, 1.1])
        ax.set_ylabel("Amplitude")
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        if (i==n_samples-1): ax.set_xlabel("Frequency / THz")
        else: ax.axes.xaxis.set_ticklabels([])
        if (i==0): 
            ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5,1.85))

    fig.tight_layout()


def physical_design(scaled_parameters):
    """
        Takes a vector of design parameters between -1 and 1 and
        returns design parameters in nm.
    """
    thickness   = 125 + 75 * scaled_parameters[0] # 50-200 nm

    r_min = 0.2 * 1400 / 2 # Inner circle radius
    a_max = 0.8 * 1400 / 2 # Half sidelength of outer square
    r_max = a_max / np.cos(np.array([0, np.pi/8, np.pi/4, np.pi/8]))
    
    r_mid   = (r_max + r_min) / 2
    r_range = (r_max - r_min) / 2 
    radii   = r_mid + r_range * scaled_parameters[1:]

    polygon = smooth_polygon_from_radii(radii, n_fold=4, n_interp=4, simplification_tol=2)

    return thickness, polygon


def smooth_polygon_from_radii(radii, n_fold=4, n_interp=5, simplification_tol=0):
    """
        Returns a closed polygon with C_{n_fold} symmetry parametrized
        by its radius equally spaced angles given by radii.
        
        Result is interpolated by first doing a linear radius interpolation,
        then applying smoothing with a gaussian kernel with standard deviation 
        equal to the angle between given radii. The final number of points in 
        the polygon is len(radii) * n_fold * n_interp + 1 where the
        first and last point of polygon are the same.

        The returned polygon will not pass through the given radii unless
        n_interp = 1, but the result will be reasonably smooth.

        If simplification_tol is speficied, the final polygon will be simplified
        by removing some points and shifting others. The simplified polygon
        will match the oridional polygon within a tolerance set by this value.
        In this case, the number of points may be less than stated above.
    """

    n_point = len(radii) # Number of points used to generate polygon

    # Linear interpolation    
    theta         = np.linspace(0, 2 * np.pi, n_point * n_fold + 1)                 # before interpolation, with last point
    theta_interp  = np.linspace(0, 2 * np.pi, n_point * n_fold * n_interp + 1)[:-1] # after interpolation, without last point

    r_interp = np.tile(radii, reps=n_fold)              # Repeat around circle
    r_interp = np.concatenate([r_interp, r_interp[:1]]) # Close polygon
    r_interp = np.interp(theta_interp, theta, r_interp) # Interpolate

    # Apply smoothing
    r_repeat = np.tile(r_interp, reps=3) # Periodic padding
    kernel_x = np.linspace(-2, 2, 2*n_interp-1)
    kernel_y = np.exp(-0.5 * kernel_x**2)
    kernel_y /= np.sum(kernel_y)
    r_repeat = np.convolve(r_repeat, kernel_y, mode='same') # Smooth
    r_interp = r_repeat[len(r_interp):2*len(r_interp)]      # Remove padding

    # Close polygon
    r_interp     = np.concatenate([r_interp, r_interp[:1]])
    theta_interp = np.concatenate([theta_interp, theta_interp[:1]])

    # Create numpy array representing polygon
    polygon = np.zeros(shape=(len(theta_interp), 2))
    polygon[:,0] = r_interp * np.cos(theta_interp)
    polygon[:,1] = r_interp * np.sin(theta_interp)

    # Simplyfi polygon by removing points
    if not simplification_tol == 0:
        import skimage as ski
        polygon = ski.measure.approximate_polygon(polygon, simplification_tol)

    return polygon
