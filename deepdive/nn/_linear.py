# Neural Network module providing linear layers with activation functions 
import numpy as np
from deepdive.tensor import Parameter
from ._module import Module

class Linear(Module):

    ''' Creates fully connected hidden layers with parameters as weight and bias '''

    def __init__(self,in_features:int,out_features:int,initialization:str='he'):
        super().__init__()

        self._init= np.sqrt(2.0/(in_features+out_features)) if initialization=='xavier'else np.sqrt(2.0/(in_features))
        self._weights=self._init_weights(in_features,out_features)
        self._bias=self._init_bias(out_features)

    def _init_weights(self,in_feat:int,out_feat:int)->np.ndarray:
        # return Parameter(np.random.normal(0.0,self._init,(in_feat,out_feat)).astype(np.float32))
        return np.random.normal(0.0,self._init,(in_feat,out_feat)).astype(np.float32)
      
    def _init_bias(self,out_feat:int)->np.ndarray:
        # return Parameter(np.zeros(out_feat,dtype=np.float32))
        return np.zeros(out_feat,dtype=np.float32)

    def forward(self,data:float)->np.ndarray:
        return data@self._weights+self._bias




