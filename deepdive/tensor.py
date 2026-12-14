import numpy as np
from typing import List,Tuple


class Tensor:
    def __init__(self,data,*,dtype=np.float32,requires_grad=False,_children=(),_op=''):
        pass

class Parameter(Tensor):
    def __init__(self,data,requires_grad=True):
        super().__init__(data)
        

# helper function
def tensor(data:int|float|Tuple|List|np.ndarray,*,dtype:int|float=np.float16,requires_grad:bool=False)->np.ndarray:
    return np.array(data,dtype)
