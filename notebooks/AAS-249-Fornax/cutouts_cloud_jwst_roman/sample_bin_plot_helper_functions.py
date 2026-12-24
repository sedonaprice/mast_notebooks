"""
Helper funtions to obtained a random sample from a property binning,
and to plot RGB images from cutouts
"""

import copy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from astropy.visualization import make_lupton_rgb, ManualInterval


def get_binned_random_sample_x_y(
    cat,  # Catalog as a Table
    key_x=None,  # x axis catalog column name
    key_y=None,  # y axis catalog column name
    x_bin_limits=[18, 26],  # x bin limits
    x_n_bins=9,  # Number of x bins
    y_bin_limits=[0.05, 1],  # y bin limits, in arcsec
    y_n_bins=9,  # Number of y bins
    y_bin_log=True,  # Use log for y bins
    random_seed=42,  # Random number generator seed for reproducibility
):
    """
    Function to bin & random sample over magnitude, size
    """
    # Define mag, size bin boundaries:
    x_bins = np.linspace(*x_bin_limits, num=x_n_bins + 1)
    if y_bin_log:
        y_bins = np.logspace(
            *[np.log10(lim) for lim in y_bin_limits], num=y_n_bins + 1
        )
    else:
        y_bins = np.linspace(*y_bin_limits, num=y_n_bins + 1)

    # Digitize catalog to assign each object to a bin:
    x_indices = np.digitize(cat[key_x], x_bins)
    y_indices = np.digitize(cat[key_y], y_bins)

    # Create array of original index numbers for easy lookup
    orig_inds = np.arange(len(cat))

    sample_inds = []
    # Get indices of random sample, in order of the bins:
    # To work with plotting, give index order in terms of
    # largest size, brightest mag -> largest size, dimmest mag,
    # then decreasing in size.
    rng = np.random.default_rng(random_seed)
    for i in range(y_n_bins):  # y axis bins
        for j in range(x_n_bins):  # x axis bins
            sel = (x_indices == (j + 1)) & (y_indices == (i + 1))

            # Get subset of entry indices
            inds_subset = orig_inds[sel]
            if len(inds_subset) > 0:
                # Draw a random index from the original set of indices:
                sample_inds.append(
                    int(rng.choice(orig_inds[sel]))
                )  # Convert from np.int64

            else:
                sample_inds.append(None)

    def get_index_partition_data_nodata(sample_inds):
        """
        Helper function to get array of indices
        within the original list with, without actual catalog entries
        """
        # sample_inds can contain none.
        # Get lookup list of indices in original list sample_inds
        # that have values or are None:
        sample_inds_trim = [ind for ind in sample_inds if ind is not None]
        inds_nodata = [i for i, ind in enumerate(sample_inds) if ind is None]

        return sample_inds_trim, inds_nodata

    sample_inds, inds_nodata = get_index_partition_data_nodata(sample_inds)

    # Return indices of random sample with data, indices x bin boundaries,
    # y bin boundaries, and indices of where there was no data in
    # the original bin list
    return sample_inds, x_bins, y_bins, inds_nodata


def reconstruct_with_data_nodata(cutouts, inds_nodata, labels=None):
    """Function to reconstruct cutouts list with missing indices"""
    # Add back in no-position (None) entries:
    if len(inds_nodata) == 0:
        return cutouts

    cutouts_reconstr = copy.deepcopy(cutouts)
    for ind in inds_nodata:
        cutouts_reconstr.insert(ind, None)

    if labels is None:
        return cutouts_reconstr

    return cutouts_reconstr, reconstruct_with_data_nodata(
        list(labels), inds_nodata  # ensure a list,
    )


def plot_rgbs(
    cutouts_list,
    nrows=3,
    ncols=4,
    labels=None,
    title=None,
    xbin_bounds=None,
    ybin_bounds=None,
    grid_xlabel=None,
    grid_ylabel=None,
    Q=3,  # pylint: disable=C0103
    stretch=0.8,  # make_lupton_rgb values tuned for these examples
    l_pctl=1,  # Lower visualization scaling limit percentile
    u_pctl=99,  # Lower visualization scaling limit percentile
    ylog=True,  # Set y axis as log
):
    """
    Function to plot a grid of RGB color images,
    displaying the property bin boundaries on an outer axis
    """
    # Create figure & axes
    scale = 1.5  # Inches scaling
    f = plt.figure(figsize=(scale * ncols, scale * nrows))
    if title is not None:
        f.suptitle(title, y=0.91)

    gs = GridSpec(nrows, ncols, hspace=0.01, wspace=0.01)

    # Outer axis for property grid:
    outer_ax = f.add_subplot(gs[:, :])
    outer_ax.set_xlabel(grid_xlabel)
    outer_ax.set_ylabel(grid_ylabel)

    # Inner axes for cutouts:
    axes = []
    for i in range(nrows):
        for j in range(ncols):
            axes.append(f.add_subplot(gs[i, j]))

    # Helper functions to get images,
    # scaling limit intervals from the 3 bands:
    def get_imgs_list(cutouts):
        # List of Cutout2D objects
        # Image stored in Cutout2D.data
        if cutouts is not None:
            return [getattr(cutout, "data", None) for cutout in cutouts]
        else:
            # No position:
            return None

    def get_intervals(imgs, l_pctl, u_pctl):
        intervals = []
        for img in imgs:
            intervals.append(
                ManualInterval(
                    vmin=np.nanpercentile(img, l_pctl),
                    vmax=np.nanpercentile(img, u_pctl),
                )
            )
        return intervals

    # Iterate over cutouts:
    for i in range(
        len(ybin_bounds) - 1
    ):  # y axis bins -- boundary is 1 longer than bins
        for j in range(
            len(xbin_bounds) - 1
        ):  # x axis bins -- boundary is 1 longer than bins
            # invert i for axis to match gridspec axis order
            # Inverted i index * number of x bins + j
            k_axis = (len(ybin_bounds) - 2 - i) * (len(xbin_bounds) - 1) + j
            k = i * (len(xbin_bounds) - 1) + j

            if k < len(cutouts_list):
                # Get multiband cutouts, plot intervals for one object
                imgs = get_imgs_list(cutouts_list[k])
                if (imgs is not None) and np.all(imgs):
                    intervals = get_intervals(imgs, l_pctl, u_pctl)

                    # Make and display an RGB image from the 3 bands
                    axes[k_axis].imshow(
                        make_lupton_rgb(
                            *imgs, Q=Q, stretch=stretch, interval=intervals
                        ),
                        origin="lower",
                    )
                    if labels is not None:
                        # Add an object label annotation
                        axes[k_axis].annotate(
                            labels[k],
                            (0.95, 0.95),
                            xycoords="axes fraction",
                            color="white",
                            fontsize=6,
                            ha="right",
                            va="top",
                        )
            # Turn off axis ticks, labels
            axes[k_axis].set_axis_off()

    # Set outer axis boundaries & tickss
    if xbin_bounds is not None:
        outer_ax.set_xticks(xbin_bounds)
        outer_ax.set_xlim([xbin_bounds[0], xbin_bounds[-1]])
    if ybin_bounds is not None:
        if ylog:
            outer_ax.set_ylim(
                [np.log10(ybin_bounds[0]), np.log10(ybin_bounds[-1])]
            )
            outer_ax.set_yticks(
                np.log10(ybin_bounds),
                labels=[f"{val:0.2f}" for val in ybin_bounds],
            )
        else:
            outer_ax.set_ylim([ybin_bounds[0], ybin_bounds[-1]])
            outer_ax.set_yticks(ybin_bounds)

    return f, axes, outer_ax
