import numpy as np
from typing import List,Tuple


class Tensor:
    def __init__(self,data,*,dtype=np.float32,requires_grad=False,_children=(),_op=''):
        self.data = np.array(data,dtype,copy=True)
        self.dtype = dtype
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(data,dtype=dtype) if requires_grad else None
        self._prev = set(child for child in _children if child.requires_grad)
        self._op = _op
        self._backward = lambda:None

    @property
    def shape(self)->Tuple:
        return self.data.shape

    def __add__(self,other):
        other = other if isinstance(other,Tensor) else Tensor(other)
        out = Tensor(self.data+other.data,requires_grad=(self.requires_grad or other.requires_grad),_children=(self,other),_op='add')

        def backward():
            if self.requires_grad:
                self.grad += _unbroadcast(1.0*out.grad,self.data.shape)

            if other.requires_grad:
                other.grad += _unbroadcast(1.0*out.grad,other.data.shape)

        out._backward = backward
        return out

    def __neg__(self):
        out = Tensor(-self.data,requires_grad=self.requires_grad,_children=(self,),_op="neg")

        def backward():
            if self.requires_grad:
                self.grad += (-out.grad)

        out._backward = backward
        return out

    def __sub__(self,other):
        other = other if isinstance(other,Tensor) else Tensor(other)
        out = Tensor(self.data-other.data,requires_grad=(self.requires_grad or other.requires_grad),_children=(self,other),_op='sub')

        def backward():
            if self.requires_grad:
                self.grad += _unbroadcast(1.0*out.grad,self.data.shape)
                
            if other.requires_grad:
                other.grad += _unbroadcast(-1.0*out.grad,other.data.shape)
                
        out._backward = backward
        return out 
    
    def __mul__(self,other):
        other = other if isinstance(other,Tensor) else Tensor(other)
        out = Tensor(self.data*other.data,requires_grad=(self.requires_grad or other.requires_grad),_children=(self,other),_op='mul')

        def backward():
            if self.requires_grad:
                self.grad += _unbroadcast(other.data*out.grad,self.data.shape)

            if other.requires_grad:
                other.grad += _unbroadcast(self.data*out.grad,other.data.shape)

        out._backward = backward
        return out

    def __matmul__(self,other):
        out = Tensor(self.data@other.data,requires_grad=(self.requires_grad or other.requires_grad),_children=(self,other),_op='matmul')

        def backward():
            if self.requires_grad:
                self.grad += out.grad@other.data.T

            if other.requires_grad:
                other.grad += self.data.T@out.grad

        out._backward = backward
        return out

    def exp(self):
        out = Tensor(np.exp(self.data),requires_grad=self.requires_grad,_children=(self,),_op='exp') 

        def backward():
            if self.requires_grad:
                self.grad += out.data*out.grad

        out._backward = backward
        return out

    def log(self):
        out = Tensor(np.log(self.data),requires_grad=self.requires_grad,_children=(self,),_op="log") 
    
        def backward():
            if self.requires_grad:
                self.grad += 1/self.data*out.grad
    
        out._backward = backward
        return out

    def __pow__(self,other):
        other = other if isinstance(other,Tensor) else Tensor(other)
        out = Tensor(self.data**other.data,requires_grad=self.requires_grad or other.requires_grad,_children=(self,other),_op="pow")

        def backward():
            if self.requires_grad:
                self.grad += _unbroadcast(other.data*self.data**(other.data-1)*out.grad,self.data.shape)

            if other.requires_grad:
                other.grad += _unbroadcast(out.data*np.log(self.data)*out.grad,other.data.shape)

        out._backward = backward
        return out

    def __truediv__(self,other):
        return self*other**-1

    def relu(self):
        out = Tensor(np.maximum(0,self.data),requires_grad=self.requires_grad,_children=(self,),_op="relu")

        def backward():
            if self.requires_grad:
                self.grad += (self.data>0)*out.grad

        out._backward = backward
        return out

    def sigmoid(self):
        out = Tensor(np.pow((1+np.exp(-self.data)),-1),requires_grad=self.requires_grad,_children=(self,),_op="sigmoid")

        def backward():
            if self.requires_grad:
                self.grad += (-out.data*np.exp(-self.data))*out.grad

        out._backward = backward
        return out

    # def tanh(self):
    #     out = Tensor()

    def backward(self):
        self.grad = np.ones_like(self.data,dtype=np.float32)

        topo=[]
        visited=set()

        def traverse(node):
            if node not in visited:
                visited.add(node)
                for parent in node._prev:
                    traverse(parent)
                topo.append(node)

        traverse(self)

        for child in reversed(topo):
            child._backward()

    def __radd__(self,other):
        return self.__add__(other)

    def __rsub__(self,other):
        other = other if isinstance(other,Tensor) else Tensor(other)
        return other.__sub__(self)

    def __rmul__(self,other):
        return self.__mul__(other)
    
    def __rmatmul__(self,other):
        other = other if isinstance(other,Tensor) else Tensor(other)
        return other.__matmul__(self)

    def __rpow__(self,other):
        other = other if isinstance(other,Tensor) else Tensor(other)
        return other.__pow__(self)

    def __repr__(self):
        return f"Tensor(\n {self.data} ), requires_grad: {self.requires_grad}"
    

class Parameter(Tensor):
    def __init__(self,data,dtype=np.float32):
        data = np.array(data,dtype,copy=True)

        super().__init__(data,dtype=dtype,requires_grad=True)

def _unbroadcast(grad,target_shape):  
    while grad.ndim > len(target_shape): # case of broadcasting a vector ,len(tuple)
        grad = grad.sum(axis=0)

    for axis,value in enumerate(target_shape):
        if value==1 and grad.shape[axis]!=1:
            grad = grad.sum(axis=axis,keepdims=True)

    return grad.reshape(target_shape)

# Helper function
def tensor(data:np.ndarray,*,dtype:np.float32=np.float32,requires_grad:bool=False)->Tensor:
    data = np.array(data,dtype,copy=True)

    return Tensor(data,dtype=dtype,requires_grad=requires_grad)

def main():

    # Test 1: Addition and backward
    a = tensor(4.5, requires_grad=True)
    b = tensor(2.3, requires_grad=True)

    c = a + b

    c._backward()

    print("Addition:")
    print("c:", c.data)
    print("a.grad:", a.grad)
    print("b.grad:", b.grad)

if __name__ == "__main__":
    main()