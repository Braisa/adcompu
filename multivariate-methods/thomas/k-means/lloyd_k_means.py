import numpy as np
from matplotlib.pyplot import subplots, subplot_mosaic
from cmasher import get_sub_cmap
from corner import corner

data = np.genfromtxt("multivariate-methods/thomas/datasets/iris_corrected.dat",
                     delimiter=",", dtype=None, usecols=(0,1,2,3))

sepal_lenghts, sepal_widths, petal_lengths, petal_widths = data.T

Fig, axs = subplot_mosaic([["swsl", "pwpl"], ["pwsl", "swpl"]], figsize=(10, 10))

xaxn, yaxn = ("sl", "pl"), ("sw", "pw")
for xax, xdat, xlab in zip(xaxn, (sepal_lenghts, petal_lengths), ("Sepal", "Petal")):
    for yax, ydat, ylab in zip(yaxn, (sepal_widths, petal_widths), ("Sepal", "Petal")):

        axs[yax+xax].plot(xdat, ydat, ".", color="tab:purple", alpha=.2)

        axs[yax+xax].set_xlabel(f"{xlab} lengths")
        axs[yax+xax].set_ylabel(f"{ylab} widths")

Fig.savefig("multivariate-methods/thomas/k-means/iris_scatter.pdf", bbox_inches="tight")

fig = corner(
    data,
    labels=[
        "Sepal length", "Sepal width", "Petal length", "Petal width"
    ],
    plot_contours=False
)

fig.savefig("multivariate-methods/thomas/k-means/iris_corner.pdf", bbox_inches="tight")

for m in range(len(data.T)):
    data.T[m] = (data.T[m] - np.mean(data.T[m])) / np.var(data.T[m])

def cluster_assignation(data, cluster_centers):
    """
    Arranges points from a given dataset into a partition. Each point is assigned to the cluster
    that is closest, calculating the distance with respect to each cluster center.
    Input
    ---
    data : The dataset to be arranged into a partition, with N datapoints
    cluster_centers : The M cluster centers to which distance is computed
    Output
    ---
    partition : A partition of shape (M, n_m <= N)
    """

    cluster_distances = np.linalg.norm(data[:, np.newaxis] - cluster_centers, axis=2)
    minimum_distances = np.min(cluster_distances.T, axis=0)
    assigned_indexes = np.where(cluster_distances == minimum_distances[:, np.newaxis])[1]
    cluster_indexes = np.argsort(assigned_indexes)
    cluster_splits = np.where(np.diff(assigned_indexes[cluster_indexes]) == 1)[0]
    partition = np.split(data[cluster_indexes], cluster_splits)
    return partition

cluster_number = 3
max_iterations = 100_000
cluster_centers = np.random.randn(cluster_number, data.shape[-1])

for iteration in range(max_iterations):
    partition = cluster_assignation(data, cluster_centers)
    centroids = []
    for cluster in partition:
        centroids.append(np.mean(cluster.T, axis=1))
    if not np.allclose(centroids, cluster_centers):
        cluster_centers = centroids
    else:
        break

Fig, axs = subplot_mosaic([["swsl", "pwpl"], ["pwsl", "swpl"]], figsize=(10, 10))

cols = get_sub_cmap("plasma", .2, .8, N=len(partition)).colors
for cluster, col in zip(partition, cols):
    sepal_lenghts, sepal_widths, petal_lengths, petal_widths = cluster.T

    xaxn, yaxn = ("sl", "pl"), ("sw", "pw")
    for xax, xdat, xlab in zip(xaxn, (sepal_lenghts, petal_lengths), ("Sepal", "Petal")):
        for yax, ydat, ylab in zip(yaxn, (sepal_widths, petal_widths), ("Sepal", "Petal")):

            axs[yax+xax].plot(xdat, ydat, ".", color=col, alpha=.4)

            axs[yax+xax].set_xlabel(f"{xlab} lengths")
            axs[yax+xax].set_ylabel(f"{ylab} widths")

Fig.savefig("multivariate-methods/thomas/k-means/iris_scatter_clustered.pdf", bbox_inches="tight")

fig = corner(
    partition[0],
    labels=[
            "Sepal length", "Sepal width", "Petal length", "Petal width"
    ],
    plot_contours=False,
    color=cols[0],
    weights=np.ones(len(partition[0]))/len(partition[0])
)
for cluster, col in zip(partition[1:], cols[1:]):
    corner(
        cluster,
        labels=[
                "Sepal length", "Sepal width", "Petal length", "Petal width"
        ],
        plot_contours=False,
        color=col,
        weights=np.ones(len(cluster))/len(cluster),
        fig=fig
    )

fig.savefig("multivariate-methods/thomas/k-means/iris_corner_clustered.pdf", bbox_inches="tight")
