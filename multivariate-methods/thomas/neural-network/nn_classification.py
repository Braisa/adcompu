import numpy as np
from matplotlib.pyplot import subplots
from cmasher import get_sub_cmap
from sklearn.neural_network import MLPClassifier

train_A = np.genfromtxt("multivariate-methods/thomas/datasets/train_fisher_A.dat",
                        usecols=(1,2,3,4,5))

train_B = np.genfromtxt("multivariate-methods/thomas/datasets/train_fisher_B.dat",
                        usecols=(1,2,3,4,5))

test_A = np.genfromtxt("multivariate-methods/thomas/datasets/test_fisher_A.dat",
                        usecols=(1,2,3,4,5))

test_B = np.genfromtxt("multivariate-methods/thomas/datasets/test_fisher_B.dat",
                        usecols=(1,2,3,4,5))

X_train, X_test = np.vstack((train_A, train_B)), np.vstack((test_A, test_B))
y_train = np.hstack((np.zeros(len(train_A)), np.ones(len(train_B))))
y_test = np.hstack((np.zeros(len(test_A)), np.ones(len(test_B))))

def get_classifier_confusion_matrix(clf, dataset_A, dataset_B, normalize=True):
        probas_A, probas_B = clf.predict_proba(dataset_A), clf.predict_proba(dataset_B)
        confusion_matrix = np.array(
            [[np.sum(probas_A[:,0] > probas_A[:,1]), np.sum(probas_A[:,1] > probas_A[:,0])],
            [np.sum(probas_B[:,0] > probas_B[:,1]), np.sum(probas_B[:,1] > probas_B[:,0])]]
        )
        if normalize:
            confusion_matrix = confusion_matrix.astype(float)
            confusion_matrix /= np.array(
                [[len(probas_A), len(probas_A)],
                [len(probas_B), len(probas_B)]],
            )
        return confusion_matrix

hidden_layer_shape = (100, 100)

activation_functions = ("relu", "tanh")
fig, Axs = subplots(2, 3, figsize=(15, 11))

for activation_function, axs in zip(activation_functions, (Axs[0], Axs[1])):
    clf = MLPClassifier(
        activation=activation_function,
        hidden_layer_sizes=hidden_layer_shape,
        random_state=2664,
        max_iter=1000,
        verbose=True
    ).fit(X_train, y_train)

    for ax, test_data, title in zip(axs[1:], (test_A, test_B), ("A", "B")):
        probas = clf.predict_proba(test_data)

        ax.hist(probas[:,0], density=True, color="tab:orange", alpha=.4, label="Predicts A")
        ax.hist(probas[:,1], density=True, color="tab:purple", alpha=.4, label="Predicts B")

        ax.set_xlabel("Confidence")

        ax.set_xlim(left=0, right=1)

        ax.legend(loc="best")

        ax.set_title(f"Test data for Class {title}")

    confusion_matrix = get_classifier_confusion_matrix(clf, test_A, test_B)

    axs[0].matshow(confusion_matrix, cmap=get_sub_cmap("plasma", .2, .8))
    for s in range(2):
        for r in range(2):
            axs[0].text(s, r, f"{100*confusion_matrix[r, s]:.1f}%", va="center", ha="center")

    axs[0].set_xticks([0, 1])
    axs[0].set_xticklabels(["Label A", "Label B"])
    axs[0].set_yticks([0, 1])
    axs[0].set_yticklabels(["Class A", "Class B"])
    axs[0].tick_params("y", rotation=90, rotation_mode="ytick")

    axs[0].set_title(f"{activation_function} activation")

fig.savefig("multivariate-methods/thomas/neural-network/nn_classification.pdf", bbox_inches="tight")
