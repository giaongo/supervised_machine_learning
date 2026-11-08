"""
This code is based on the Sklearn example:
https://scikit-learn.org/stable/auto_examples/neural_networks/plot_mlp_alpha.html#sphx-glr-auto-examples-neural-networks-plot-mlp-alpha-py
"""
## #######################################################
import sys
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
# score
from sklearn.metrics import f1_score
# dataset
from sklearn.datasets import make_circles, make_moons
# learners
from sklearn.neural_network import MLPClassifier

## #######################################################
# for demonstration
import matplotlib
import matplotlib.pyplot as plt

## ###################################################
## ###################################################


def main(iworkmode):

    igraph = 1  # =1 draW GRAPH, =0 not

    rng = np.random.seed(1234)

    # datasets
    data_names = ["Circles", "Moons"]
    datasets = [
        make_circles(n_samples=500, noise=0.3, factor=0.5, random_state=0),
        make_moons(n_samples=500, noise=0.3, random_state=0)
    ]
    ndataset = len(datasets)


    # Setting the learners parameters
    # number of layers in the MLPs
    lnlayers = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15] 
    # number of MLP learners
    nlearner = len(lnlayers)
    # total number of nodes: nlayer * nlayersize = C
    nnodes = 120  
    # number of nodes per layer in the learners
    lhyperparams = [(i+1, int(nnodes/(i+1))) for i in lnlayers]

    # Hyperparameters of solvers
    # maximum number of iterations
    iteration = 1000
    lsolvers = ['lbfgs', 'sgd', 'adam']
    nsolver = len(lsolvers)
    nfold = 5
    
    # refrence list of learners
    lclassifiers = []
    for (nlayer, nnode) in lhyperparams:
        lmlpsolvers = []
        for ssolver in lsolvers:
            lmlpsolvers.append(
                make_pipeline(
                    StandardScaler(),
                    MLPClassifier(
                        solver=ssolver,
                        alpha=0.0001,
                        random_state=0,
                        max_iter=iteration,
                        early_stopping=False,
                        hidden_layer_sizes=[nnode for _ in range(nlayer)])
                )
            )
        lclassifiers.append(lmlpsolvers)

    
    # collector of the results
    xf1score = np.zeros((ndataset, nlearner, nsolver, nfold))

    # iterate over datasets
    for idata, ds in enumerate(datasets):
        # preprocess dataset, split into training and test part
        X, y = ds
        # change y values from (0,1) to (-1,+1)
        y = 2*y - 1
        # scale the data
        m = X.shape[0]
        X /= np.outer(np.ones(m), np.max(np.abs(X), 0))

        for ilearner in range(nlearner):
            for isolver in range(nsolver):
                # set up the learners

                # select training and test
                cselection = KFold(n_splits=nfold, random_state=None,
                                   shuffle=False)

                ifold = 0
                for index_train, index_test in cselection.split(X):
                    # split the data into test and trainig
                    # fit
                    # predict
                    # compute scores

                    ifold += 1

    # average on folds

    return


## ####################################################
## ###################################################
if __name__ == "__main__":
    if len(sys.argv) == 1:
        iworkmode = 0
    elif len(sys.argv) >= 2:
        iworkmode = eval(sys.argv[1])
    main(iworkmode)
