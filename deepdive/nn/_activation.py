import numpy as np
from ._module import Module

class ReLU(Module):
    def __init__(self):
        super().__init__(self)

    def forward(self,x):
        return max(x,0)

class Sigmoid(Module):
    def __init__(self):
        super().__init__(self)

    def forward(self,x):
        return (1+ np.exp(-x))**-1

class LeakyReLU(Module):
    def __init__(self):
        super().__init__(self)
    
    def forward(self,x,alpha:float=0.01):
        return max(-alpha*x,x)

class Tanh(Module):
    def __init__(self):
        super().__init__(self)
    
    def forward(self,x):
        return (np.exp(x)-np.exp(-x))/(np.exp(x)+np.exp(-x))
    
class Softmax:pass