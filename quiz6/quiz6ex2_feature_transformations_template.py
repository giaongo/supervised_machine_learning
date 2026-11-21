import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import Perceptron
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

"""
More info about the attributes in the dataset:
https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-wisconsin-diagnostic-dataset
"""

# the data is the breast cancer wisconsin dataset
X_original = np.load("quiz6data/ex2_X.npy")
y_original = np.load("quiz6data/ex2_y.npy")
tr = np.load("quiz6data/ex2_tr.npy")
tst = np.load("quiz6data/ex2_tst.npy")


# ---------------------------------------------------------------------
# colors and line styles used in plots
# (not mandatory to use these ones!)
import matplotlib.cm
cmap = matplotlib.cm.get_cmap('viridis')
colors = []
for val in np.arange(0, 1, 0.23):
    colors.append(cmap(val))

linestyles = ["-", "--", ":", "--", "-"]
# ---------------------------------------------------------------------

# The following code was used to produce the plots
plt.figure(figsize=(5, 5))
ax1 = plt.subplot(111)
for ii in range(5):  # a loop to go through all five feature transformation cases

    X = np.copy(X_original)
    y = np.copy(y_original)

    """
    Here you need to insert the solution to the exercise, that produces the accuracies to be plotted
    """




    ax1.plot(np.arange(1, X_original.shape[1] + 1), accuracies,
             label="line " + str(ii + 1), c=colors[ii], linestyle=linestyles[ii], linewidth=2)

ax1.legend(loc='lower right', fontsize=16)
ax1.set_xlabel("#feats", fontsize=18)
ax1.set_ylabel("accuracy", fontsize=18)
ax1.tick_params(axis='both', which='major', labelsize=14)
plt.tight_layout()

plt.show()


