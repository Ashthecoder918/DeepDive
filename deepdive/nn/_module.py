from deepdive.tensor import Parameter,Tensor

class Module:
    def __init__(self):
        object.__setattr__(self,'_parameters',{})
        object.__setattr__(self,'_modules',{})
        object.__setattr__(self,'_buffers',{})
        object.__setattr__(self,'training',True)

    def __setattr__(self,name,value):
        params = self.__dict__.get('_parameters')
        modules = self.__dict__.get('_modules')
        buffers=self.__dict__.get('_buffers')

        if params is None: raise AttributeError('Cannot assign attributes before module initialization ')
        params.pop(name,None)
        modules.pop(name,None)
        buffers.pop(name,None)

        if isinstance(value,Parameter):
            params[name]=value
        elif isinstance(value,Module):
            modules[name]=value
        elif isinstance(value,Tensor):
            buffers[name]=value

        object.__setattr__(self,name,value)  # for actual attribute assignment ,including plain attributes

    def __delattr__(self,name):
        self._parameters.pop(name,None)
        self._modules.pop(name,None)
        self._buffers.pop(name,None)

        object.__delattr__(self,name)

    def parameters(self,uniq_para=None):
        if uniq_para is None:
            uniq_para=set()
        for param in self._parameters.values():
            if param not in uniq_para:
                uniq_para.add(param)
                yield param

        for module in self._modules.values():
            yield from module.parameters(uniq_para)

    def forward(self,*args,**kwargs):
        raise NotImplementedError("Sub-class must build forward method")

    def __call__(self,*args,**kwargs):
        return self.forward(*args,**kwargs)



        
