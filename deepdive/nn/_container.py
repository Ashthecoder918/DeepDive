from ._module import Module

class Sequential(Module):
    def __init__(self,*args):
        super().__init__()
        for idx,arg in enumerate(args):
            setattr(self,f"layer[{idx}]",arg)
        
    def forward(self,x):
        for module in self.__dict__.get('_modules').values():
            x=module(x)
        return x


