"""Fixed-pattern graph Laplacian assembly for repeated implicit steps."""
import numpy as np
from scipy.sparse import coo_matrix


class GraphLaplacian:
    def __init__(self, size, first, second):
        self.first, self.second, self.size = first, second, size
        rows = np.r_[first, second, np.arange(size)]
        cols = np.r_[second, first, np.arange(size)]
        self.matrix = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(size, size)).tocsr()
        keys = np.repeat(np.arange(size, dtype=np.int64), np.diff(self.matrix.indptr))*size+self.matrix.indices
        self.forward = np.searchsorted(keys, first.astype(np.int64)*size+second)
        self.backward = np.searchsorted(keys, second.astype(np.int64)*size+first)
        self.diagonal = np.searchsorted(keys, np.arange(size, dtype=np.int64)*(size+1))

    def update(self, conductance, diagonal=None):
        data = self.matrix.data
        data[self.forward] = -conductance
        data[self.backward] = -conductance
        diag = (np.bincount(self.first, conductance, minlength=self.size)
                +np.bincount(self.second, conductance, minlength=self.size))
        if diagonal is not None:
            diag += diagonal
        data[self.diagonal] = diag
        return self.matrix
