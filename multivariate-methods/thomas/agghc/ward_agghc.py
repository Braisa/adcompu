import numpy as np
from matplotlib.pyplot import subplot_mosaic
from scipy.cluster.hierarchy import dendrogram

data = np.genfromtxt("multivariate-methods/thomas/datasets/iris_corrected.dat",
                     delimiter=",", dtype=None, usecols=(0,1,2,3))

for m in range(len(data.T)):
    data.T[m] = (data.T[m] - np.mean(data.T[m])) / np.var(data.T[m])

centroid_linkage_ab = lambda a, b : (len(a) * np.mean(a) + len(b) * np.mean(b)) / (len(a) + len(b))

def ward_linkage(partition):
    """
    For a partition with N total points, returns a NxN matrix where the i,j element corresponds to the
    Ward linkage distance between groups i and j.
    Ward linkage distance is defined as: n_i * n_j / (n_i + n_j) * norm(centroid_i - centroid_j)
    """
    centroids = np.array([np.mean(group.T, axis=1) for group in partition])
    numbers = np.array([len(group) for group in partition])
    centroid_distances = np.linalg.norm(centroids[:, np.newaxis] - centroids[np.newaxis, :], axis=2)
    ward_factor = (numbers[:, np.newaxis] * numbers[np.newaxis, :]) / (numbers[:, np.newaxis] + numbers[np.newaxis, :])
    linkages = centroid_distances * ward_factor
    return linkages

def centroid_linkage(partition):
    """
    For a partition with N total points, returns a NxN matrix where the i,j element corresponds to the
    centroid linkage distance between groups i and j.
    Centroid linkage distance is defined as: norm(centroid_i - centroid_j)
    """
    centroids = np.array([np.mean(group.T, axis=1) for group in partition])
    linkages = np.linalg.norm(centroids[:, np.newaxis] - centroids[np.newaxis, :], axis=2)
    return linkages

def unweighted_average_linkage(partition):
    """
    For a partition with N total points, returns a NxN matrix where the i,j element corresponds to the
    unweighted average linkage distance between groups i and j.
    Unweighted average linkage distance is defined as: 1 / (n_i * n_j) * sum_(a,b) dist(a, b)
    """
    P = np.array(partition)
    numbers = np.array([len(group) for group in partition])
    distance_sums = np.sum(np.triu(np.linalg.norm(
        P[np.newaxis, :, np.newaxis] - P[np.newaxis, np.newaxis, :], axis=-1
    )), axis=0)
    factor = 1 / (numbers[:, np.newaxis] * numbers[np.newaxis, :])
    linkages = distance_sums * factor
    return linkages

def agglomeration(partition, linkage_matrix, true_indexes, linkage_function=ward_linkage, grouping=True):
    """
    Performs an iteration of Ward's agglomerative hierarchical clustering on a given partition.
    
    The linkage matrix should have shape (N-1, 4), and each column contains different information;
    columns 0 and 1 contain the groups from which the row has been formed, while column 2 contains
    the linkage distance between these, and column 3 records the number of points in the new group.

    Input
    ---
    partition: Partition of data on which to perform Ward's algorithm.
    linkage_matrix : Linkage matrix before agglomeration has been performed.
    true_indexes : Contains the actual indexes of each group, unaffected by removal of the previous groups.
    linkage_function (optional) : Function that calculates linkage from a partition. Defaults to Ward linkage.
    grouping (optional) : If True, new groups are formed by joining the previous two. If False, new groups
                        are formed by replacing the previous two with a single new value. Defaults to True.

    Output
    ---
    new_partition : Partition of data after Ward's algorithm has been performed.
    new_linkage_matrix : Linkage matrix after agglomeration has been performed.
    new_true_indexes : True indexes after agglomeration.
    """

    linkages = linkage_function(partition)
    linkages[np.where(linkages == 0.)] = np.inf
    closest_linkage = np.unravel_index(np.argmin(linkages, axis=None), linkages.shape)

    if grouping:
        new_group = np.array(list(partition[closest_linkage[0]]) + list(partition[closest_linkage[1]]))
    else:
        new_group = [.5 * (partition[closest_linkage[0]][0] + partition[closest_linkage[0]][0])]

    new_partition = partition.copy()
    new_partition.pop(closest_linkage[0])
    new_partition.pop(closest_linkage[1] - 1)
    new_partition.append(new_group)

    new_true_indexes = true_indexes.copy()
    new_true_indexes.append(true_indexes[-1] + 1)
    new_true_indexes.pop(closest_linkage[0])
    new_true_indexes.pop(closest_linkage[1] - 1)

    new_linkage_row = [
        true_indexes[closest_linkage[0]],
        true_indexes[closest_linkage[1]],
        linkages[closest_linkage],
        len(new_group)
    ]
    new_linkage_matrix = np.vstack((linkage_matrix, new_linkage_row))

    return new_partition, new_linkage_matrix, new_true_indexes

fig, axs = subplot_mosaic([["ward", "centroid"]], figsize=(60, 6))
linkage_funcs = (ward_linkage, centroid_linkage)
titles = ("Ward linkage", "Centroid linkage")

for linkage_func, axn, title in zip(linkage_funcs, axs, titles):

    partition = np.split(data, len(data))
    linkage_matrix = np.zeros(4)
    true_indexes = list(range(len(partition)))

    max_iterations = 100_000
    for iteration in range(max_iterations):
        partition, linkage_matrix, true_indexes = agglomeration(partition, linkage_matrix, true_indexes, linkage_function=linkage_func)
        if len(partition) == 1:
            break
    linkage_matrix = linkage_matrix[1:]

    dendrogram(linkage_matrix, ax=axs[axn])
    axs[axn].set_title(title)

fig.savefig("multivariate-methods/thomas/agghc/iris_dendrogram_comparison.pdf", bbox_inches="tight")
