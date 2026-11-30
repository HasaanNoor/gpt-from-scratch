# to be placed in the parent folder

from from_scratch import from_scratch

@from_scratch('numpy.shape')
def my_shape(a):
    return ()

@from_scratch('numpy.ndim')
def my_ndim(a):
    from numpy import shape
    return len(shape(a))
