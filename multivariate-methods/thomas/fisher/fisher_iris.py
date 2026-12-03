import numpy as np
from matplotlib.pyplot import subplots
from cmasher import get_sub_cmap
from fisher_discriminant import fisher, get_confusion_matrix

data = np.genfromtxt("multivariate-methods/thomas/datasets/iris_corrected.dat",
                     delimiter=",", usecols=(0,1,2,3))

setosa_data = data[:50]
versicolor_data = data[50:100]
virginica_data = data[100:]

setosa = {
    "name" : "Setosa",
    "data" : setosa_data,
    "color" : "tab:orange"
}

versicolor = {
    "name" : "Versicolor",
    "data" : versicolor_data,
    "color" : "tab:purple"
}

virginica = {
    "name" : "Virginica",
    "data" : virginica_data,
    "color" : "tab:blue"
}

flower_sets = (
    {
        "positive" : setosa,
        "negative" : versicolor,
        "threshold" : -50
    },
    {
        "positive" : versicolor,
        "negative" : virginica,
        "threshold" : -32
    },
    {
        "positive" : virginica,
        "negative" : setosa,
        "threshold" : 70
    }
)

fig, axs = subplots(2, 3, figsize=(15, 11))

for axt, axb, flower_set in zip(axs[0], axs[1], flower_sets):
    positive_flower, negative_flower = flower_set["positive"], flower_set["negative"]

    positive_discriminants, negative_discriminants, projection_vector = fisher(positive_flower["data"], negative_flower["data"])
    confusion_matrix = get_confusion_matrix(positive_discriminants, negative_discriminants, threshold=flower_set["threshold"])

    axt.matshow(confusion_matrix, cmap=get_sub_cmap("viridis", .2, .8))
    for s in range(2):
        for r in range(2):
            axt.text(s, r, f"{100*confusion_matrix[r, s]}%", va="center", ha="center")

    axt.set_xticks([0, 1])
    axt.set_xticklabels(["Positive label", "Negative label"])
    axt.set_yticks([0, 1])
    axt.set_yticklabels(["Positive class", "Negative class"])
    axt.tick_params("y", rotation=90, rotation_mode="ytick")
    
    axt.set_title(f"{negative_flower["name"]} / {positive_flower["name"]}")

    axb.hist(positive_discriminants, density=True, color=positive_flower["color"], alpha=.4, label=positive_flower["name"])
    axb.hist(negative_discriminants, density=True, color=negative_flower["color"], alpha=.4, label=negative_flower["name"])
    axb.axvline(flower_set["threshold"], ls="solid", color="tab:gray", label="Threshold")

    axb.set_xlabel("Fisher discriminant")

    axb.legend(loc="best")

fig.savefig("multivariate-methods/thomas/fisher/fisher_iris.pdf", bbox_inches="tight")
