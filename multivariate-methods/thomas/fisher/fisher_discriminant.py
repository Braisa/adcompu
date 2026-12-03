import numpy as np
from matplotlib.pyplot import subplots
from cmasher import get_sub_cmap

train_A = np.genfromtxt("multivariate-methods/thomas/datasets/train_fisher_A.dat",
                        usecols=(1,2,3,4,5))

train_B = np.genfromtxt("multivariate-methods/thomas/datasets/train_fisher_B.dat",
                        usecols=(1,2,3,4,5))

test_A = np.genfromtxt("multivariate-methods/thomas/datasets/test_fisher_A.dat",
                        usecols=(1,2,3,4,5))

test_B = np.genfromtxt("multivariate-methods/thomas/datasets/test_fisher_B.dat",
                        usecols=(1,2,3,4,5))

def get_projection_vector(dataset_A, dataset_B):
    """
    Returns the projection vector w for two given datasets A and B.
    """
    w_vector = (np.mean(dataset_A, axis=0) - np.mean(dataset_B, axis=0)) / (np.var(dataset_A, axis=0) + np.var(dataset_B, axis=0))
    return w_vector

def fisher_discriminant(dataset, projection_vector):
    """
    Calculates the Fisher discriminant for each point in a dataset, based on a given projection vector.
    """
    discriminants = np.array([np.dot(projection_vector, point) for point in dataset])
    return discriminants

def fisher(dataset_A, dataset_B, projection_vector=None):
    """
    Calculates the Fisher discriminant for two datasets. If no projection vector is given, training will
    be performed by calculating it from the two datasets. If it is given, testing will be performed using
    that projection vector.
    """
    if projection_vector is None:
        projection_vector = get_projection_vector(dataset_A, dataset_B)
    discriminants_A = fisher_discriminant(dataset_A, projection_vector)
    discriminants_B = fisher_discriminant(dataset_B, projection_vector)
    return discriminants_A, discriminants_B, projection_vector

def get_confusion_matrix(positive_discriminants, negative_discriminants, threshold, normalize=True):
    """
    Calculates the confusion matrix for two sets of discriminants with a given threshold.
    """
    confusion_matrix = np.array(
        [[np.sum(negative_discriminants < threshold), np.sum(positive_discriminants < threshold)],
         [np.sum(negative_discriminants > threshold), np.sum(positive_discriminants > threshold)]]
    )
    if normalize:
        confusion_matrix = confusion_matrix.astype(float)
        confusion_matrix /= np.array(
            [[len(negative_discriminants), len(positive_discriminants)],
             [len(negative_discriminants), len(positive_discriminants)]],
        )
    return confusion_matrix
    
discriminants_train_A, discriminants_train_B, projection_vector = fisher(train_A, train_B)
discriminants_test_A, discriminants_test_B, _ = fisher(test_A, test_B, projection_vector=projection_vector)

train_discriminants = (discriminants_train_A, discriminants_train_B)
test_discriminants = (discriminants_test_A, discriminants_test_B)
titles = ("Train sets", "Test sets")

fig, axs = subplots(1, 2, figsize=(10, 6))

for ax, discs, title in zip(axs, [train_discriminants, test_discriminants], titles):

    ax.hist(discs[0], density=True, color="tab:orange", alpha=.4, label="Class A")
    ax.hist(discs[1], density=True, color="tab:purple", alpha=.4, label="Class B")

    ax.set_xlabel("Fisher discriminant")
    
    ax.set_title(title)
    
    ax.legend(loc="best")

fig.savefig("multivariate-methods/thomas/fisher/fisher_discriminants.pdf", bbox_inches="tight")

thresholds = (20., 22.5, 25.)
fig, axs = subplots(2, 3, figsize=(15, 11))

for axt, axb, threshold in zip(axs[0], axs[1], thresholds):
    confusion_matrix = get_confusion_matrix(discriminants_test_A, discriminants_test_B, threshold=threshold)

    axt.matshow(confusion_matrix, cmap=get_sub_cmap("plasma", .2, .8))
    for s in range(2):
        for r in range(2):
            axt.text(s, r, f"{100*confusion_matrix[r, s]}%", va="center", ha="center")

    axt.set_xticks([0, 1])
    axt.set_xticklabels(["Positive label", "Negative label"])
    axt.set_yticks([0, 1])
    axt.set_yticklabels(["Positive class", "Negative class"])
    axt.tick_params("y", rotation=90, rotation_mode="ytick")

    axt.set_title(f"Threshold = {threshold}")

    axb.hist(discriminants_test_A, density=True, color="tab:orange", alpha=.4, label="Class A")
    axb.hist(discriminants_test_B, density=True, color="tab:purple", alpha=.4, label="Class B")
    axb.axvline(threshold, ls="solid", color="tab:gray", label="Threshold")

    axb.set_xlabel("Fisher discriminant")

    axb.legend(loc="best")

fig.savefig("multivariate-methods/thomas/fisher/fisher_confusions.pdf", bbox_inches="tight") 
