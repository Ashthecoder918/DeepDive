# Neural Network module providing linear layers with activation functions 
import numpy as np

class Linear:

    ''' Creates fully connected hidden layers with parameters as weight and bias '''

    def __init__(self,in_features:int,out_features:int,init:str='he'):
        self._init= np.sqrt(2.0/(in_features+out_features)) if init=='xavier'else np.sqrt(2.0/(in_features))
        self._weights=self._init_weights(in_features,out_features)
        self._bias=self._init_bias(out_features)

    def _init_weights(self,in_feat:int,out_feat:int)->np.ndarray:
        return np.random.normal(0.0,self._init,(in_feat,out_feat))

    def _init_bias(self,out_feat:int)->np.ndarray:
        return np.random.normal(0.0,self._init,(out_feat))

    def _transform(self,data:float)->np.ndarray:
        return data@self._weights+self._bias

    def __call__(self,data:float):
        return self._transform(data)





