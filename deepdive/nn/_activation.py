import numpy as np

class ReLU:
    def _relu(self,x):
        return max(0,x)

    def __call__(self,x):
        return self._relu(x)

class Sigmoid:
    def _sigmoid(self,x):
        return (1+ np.exp(-x))**-1
