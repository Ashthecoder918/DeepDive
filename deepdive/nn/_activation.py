import numpy as np
from ._module import Module

class ReLU(Module):
    def __init__(self):
        super().__init__()

    def forward(self,x):
        return x.relu()

class Sigmoid(Module):
    def __init__(self):
        super().__init__()

    def forward(self,x):
        return x.sigmoid()

class LeakyReLU(Module):
    def __init__(self):
        super().__init__()
    
    def forward(self,x,alpha:float=0.01):
        return x.leakyrelu(alpha)#max(-alpha*x,x)

class Tanh(Module):
    def __init__(self):
        super().__init__()
    
    def forward(self,x):
        return x.tanh()#(np.exp(x)-np.exp(-x))/(np.exp(x)+np.exp(-x))
    
class Softmax:pass