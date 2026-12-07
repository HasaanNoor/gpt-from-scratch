import textwrap
def check_numpy_reshape():
    docstring = textwrap.dedent("""\
    >>> a = np.arange(12)
    >>> np.reshape(a, (6, 2))
    >>> np.reshape(a, (4, 3))
    >>> np.reshape(a, (2, 3, 2))
    """)
    dependent_members = ()
    return docstring, dependent_members

def check_numpy_ravel():
    docstring = textwrap.dedent("""\
    >>> a = np.random.randn(12)
    >>> np.ravel(a.reshape((6, 2)))
    >>> a = np.random.randn(12)
    >>> np.ravel(a.reshape((4, 3)))
    >>> a = np.random.randn(12)
    >>> np.ravel(a.reshape((2, 3, 2)))
    """)
    dependent_members = ()
    return docstring, dependent_members
