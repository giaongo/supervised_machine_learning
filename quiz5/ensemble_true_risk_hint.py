## ###################################################
import sys
import numpy as np
from scipy.stats import binom

## ###################################################
# for demonstration
import matplotlib
import matplotlib.pyplot as plt

## ###################################################
## ###################################################


def ensemble_truerisk(nlearner=20, eps=0.2):
    """ compute the ensemble true risk

    Args:
        nlearner (int): number of weak learners
        eps (float): true risk of weak learners

    Returns:
        Rh (float): true risk of the ensemble
    """
    
    # Find the majority threshold
    k_half = nlearner // 2

    # Get the probablity that more than k_half learners are wrong
    Rh = binom.sf(k_half, nlearner, eps)


    return (Rh)

## ##############################################################
## ##############################################################


def main(iworkmode):

    igraph = 1  # =1 show graph, =0 not
    # neps = 5, nensemble = 4: there are 4 ensembles, and each one gets tested at 5 different error rates for its weak learners.
    neps = 5  # number of true risks of weak learners in the ensemble
    nensemble = 4  # number of the ensembles
    # number of weak learners in each ensembles
    llearnerensembles = [(i+1) * 10 for i in range(nensemble)]
    
    # values of the different true risk of weak learners
    # assigned to each ensemble
    xeps = np.zeros((nensemble, neps))
    for i in range(nensemble):
        xeps[i] = np.linspace(0.05*(i+1), 0.2 + 0.05*(i+1), num=neps)

    xtruerisk = np.zeros((nensemble, neps))

    for i in range(nensemble):
        for ieps in range(neps):
            xtruerisk[i, ieps] = ensemble_truerisk(
                nlearner=llearnerensembles[i], eps=xeps[i, ieps])

    if igraph == 1:
        for i in range(nensemble):
            plt.plot(xeps[i], xtruerisk[i], marker='o',
                     label=f'{llearnerensembles[i]} learners')
        plt.xlabel('weak learner true risk ε')
        plt.ylabel('ensemble true risk')
        plt.legend()
        plt.grid(True)
        plt.show()


## ####################################################
## ###################################################
if __name__ == "__main__":
    if len(sys.argv) == 1:
        iworkmode = 0
    elif len(sys.argv) >= 2:
        iworkmode = eval(sys.argv[1])
    main(iworkmode)
