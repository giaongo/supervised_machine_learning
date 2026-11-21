import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris


"""
X, y = load_iris(return_X_y=True) 
np.random.seed(42)
order = np.random.permutation(len(y))
X = X[order, :]
y = y[order]

np.save("quiz6data/ex3noisy_X.npy", X)
np.save("quiz6data/ex3noisy_y.npy", y)
"""
X = np.load("quiz6data/ex3noisy_X.npy")
y = np.load("quiz6data/ex3noisy_y.npy")


n = 5  # number of outer loops in nested cross-validation
k = 2  # number of inner loops in nested cross-validation


# order lr params from largest to smallest so that if ties occur CV will select the one with more sparsity
params_lr = [100, 10, 1, 1e-1, 1e-2]  # regularisation parameters for both of the logistic regression models
params_rbf = [1e-3, 1e-2, 1e-1, 1, 10, 100]  # parameter for rbf kernel, "gamma" in sklearn's SVC
params_svm = [1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]  # regularisation parameter for SVM - "C" in SVC. smaller C: more regularisation

n_tot_noisy_feats = 30

"""
np.random.seed(42)
N = np.random.randn(X.shape[0], n_tot_noisy_feats*2)*5
from sklearn.feature_selection import  r_regression
correlations_to_labels = r_regression(N, y)
lowest = np.argsort(np.abs(correlations_to_labels))[:n_tot_noisy_feats]
X_noise = N[:, lowest]
np.save("quiz6data/ex3noisy_X_noise.npy", X_noise)
"""
X_noise = np.load("quiz6data/ex3noisy_X_noise.npy")


"""
# to perform nested cv, you should consider a structure something like this (pseudocode):

for number_of_noisy_features in all_amounts_of_noisy_features_to_consider:
    # build the data with this amount of noise

    for outer loops:
        # get the training and test data split 
        
        for inner loops:
            # get the training and validation split from training data in outer loop  
            # train and test on those  
            
        # get the best parameters based on the inner loop results 
        # train and test on data split in the outer loop 
        
    # get average performance of the model averaged over the test sets
        
"""


