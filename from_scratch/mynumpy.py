import math
import random
from from_scratch import from_scratch

@from_scratch('numpy.shape')
def shape(a):
    result = []

    while isinstance(a, list):
        result.append(len(a))

        if len(a) == 0:
            break

        a = a[0]

    return tuple(result)

@from_scratch("numpy.sqrt")
def sqrt(x):

    def contains_complex(value):
        if isinstance(value, list):
            return any(contains_complex(item) for item in value)
        
        return isinstance(value, complex)

    use_complex = contains_complex(x)

    def calculate(value):
        if isinstance(value, list):
            return [calculate(item) for item in value]

        if use_complex:
            return complex(value) ** 0.5

        if value < 0:
            return float("nan")

        return math.sqrt(value)

    return calculate(x)

@from_scratch("numpy.maximum")
def maximum(x1, x2):
    x1, x2 = broadcast_arrays(x1, x2)

    def maximum_element(a, b):
        if a != a:
            return a

        if b != b:
            return b

        return a if a >= b else b

    return elementwise_binary(x1, x2, maximum_element)

@from_scratch('numpy.random.rand')
def rand(*shape):

    if not shape:
        return random.random()

    return [rand(*shape[1:]) for _ in range(shape[0])]


def matrix_2d(a, b):
    rows_a = len(a)
    cols_a = len(a[0])
    rows_b = len(b)
    cols_b = len(b[0])

    if cols_a != rows_b:
        raise ValueError("Matrices cannot be multiplied")

    result = []

    for i in range(rows_a):
        row = []

        for j in range(cols_b):
            total = 0

            for k in range(cols_a):
                total += a[i][k] * b[k][j]
            row.append(total)

        result.append(row)
    return result


def batch_matmul(a, b):
    if len(shape(a)) == 2:
        return matrix_2d(a, b)

    result = []

    for sub_a, sub_b in zip(a, b):
        result.append(batch_matmul(sub_a, sub_b))

    return result

@from_scratch('numpy.matmul')
def matmul(a, b):
    shape_a = shape(a)
    shape_b = shape(b)

    if len(shape_a) == 0 or len(shape_b) == 0:
        raise ValueError("Matrix multiplication does not support scalar operands")

    a_vector = len(shape_a) == 1
    b_vector = len(shape_b) == 1

    # Convert vectors into 2D matrices
    if a_vector:
        a = [a]

    if b_vector:
        b = [[x] for x in b]

    shape_a = shape(a)
    shape_b = shape(b)

    # Check matrix multiplication compatibility
    if shape_a[-1] != shape_b[-2]:
        raise ValueError("Matrices cannot be multiplied")

    # Determine common batch shape
    batch_a = shape_a[:-2]
    batch_b = shape_b[:-2]

    common_batch = broadcast_shapes(batch_a, batch_b)

    # Broadcast batch dimensions, preserving matrix dimensions
    a = broadcast_to(a, common_batch + shape_a[-2:])
    b = broadcast_to(b, common_batch + shape_b[-2:])

    # Perform multiplication
    result = batch_matmul(a, b)

    # Remove temporary dimensions introduced for vectors
    if a_vector:
        if b_vector:
            return result[0][0]

        def remove_first_matrix_dim(x, depth):
            if depth == 0:
                return x[0]
            return [remove_first_matrix_dim(item, depth - 1) for item in x]

        result = remove_first_matrix_dim(result, len(common_batch))

    if b_vector:
        def remove_last_matrix_dim(x, depth):
            if depth == 0:
                return [row[0] for row in x]
            return [remove_last_matrix_dim(item, depth - 1) for item in x]

        result = remove_last_matrix_dim(result, len(common_batch))

    return result


@from_scratch('numpy.broadcast_shapes')
def broadcast_shapes(*shapes):
    reversed_shapes = [shape[::-1] for shape in shapes]
    ndims = [len(shape) for shape in reversed_shapes]
    max_dims = max(ndims)

    result = []

    for i in range(max_dims):
        dims = []
        for shape in reversed_shapes:
            if i < len(shape):
                dims.append(shape[i])

        non_ones = []
        for dim in dims:
            if dim != 1:
                non_ones.append(dim)

        if len(non_ones) > 0:
            first_dim = non_ones[0]

            for dim in non_ones:
                if dim != first_dim:
                    raise ValueError("Shapes cannot be broadcast together")

            result.append(first_dim)

        else:
            result.append(1)

    result.reverse()
    return tuple(result)

@from_scratch('numpy.broadcast_to')
def broadcast_to(array, target_shape):

    array_shape = shape(array)

    if len(array_shape) > len(target_shape):
        raise ValueError("Array cannot be broadcast to the target shape")

    num_missing_dims = len(target_shape) - len(array_shape)
    padded_shape = (1,) * num_missing_dims + array_shape

    for original_dim, target_dim in zip(padded_shape, target_shape):
        if original_dim != target_dim and original_dim != 1:
            raise ValueError("Array cannot be broadcast to the target shape")

    padded_array = array

    for _ in range(num_missing_dims):
        padded_array = [padded_array]

    def broadcast(padded_array, current_shape, target_shape):
        if len(target_shape) == 0:
            return padded_array
        
        current_dim = current_shape[0]
        target_dim = target_shape[0]

        if current_dim == target_dim:
            return [broadcast(padded_array[i], current_shape[1:], target_shape[1:]) for i in range(target_dim)]
        
        return [broadcast(padded_array[0], current_shape[1:], target_shape[1:]) for _ in range(target_dim)]
    
    return broadcast(padded_array, padded_shape, target_shape)

@from_scratch('numpy.broadcast_arrays')
def broadcast_arrays(*arrays):

    shapes = []

    for array in arrays:
        shapes.append(shape(array))

    common_shape = broadcast_shapes(*shapes)
    result = []

    for array in arrays:
        result.append(broadcast_to(array, common_shape))

    return tuple(result)

# element-wise unary functions
@from_scratch('numpy.negative')
def negative(a):
    if isinstance(a, list):
        return [negative(ai) for ai in a]

    return -a

@from_scratch('numpy.exp')
def exp(a):
    if isinstance(a, list):
        return [exp(ai) for ai in a]

    if isinstance(a, complex):
        real = math.exp(a.real)
        return real * complex(math.cos(a.imag), math.sin(a.imag))

    return math.exp(a)

@from_scratch('numpy.log')
def log(a):
    if isinstance(a, list):
        return [log(ai) for ai in a]

    elif a == 0:
        return float('-inf')

    elif a < 0:
        return float('nan')

    return math.log(a)

# element-wise binary functions
def elementwise_binary(a, b, operation):
    if isinstance(a, list):
        return [elementwise_binary(ai, bi, operation) for ai, bi in zip(a, b)]

    return operation(a, b)

@from_scratch('numpy.power')
def power(x1, x2, dtype = None):
    x1, x2 = broadcast_arrays(x1, x2)
    def power_element(x, y):
        result = x ** y

        if isinstance(result, complex) and dtype is None:
            return float("nan")

        return result

    result = elementwise_binary(x1, x2, power_element)

    if dtype is not None:
        result = conv_dtype(result, dtype)

    return result

@from_scratch('numpy.pow')
def pow(x1, x2, dtype = None):
    x1, x2 = broadcast_arrays(x1, x2)
    def power_element(x, y):
        result = x ** y

        if isinstance(result, complex) and dtype is None:
            return float("nan")

        return result

    result = elementwise_binary(x1, x2, power_element)

    if dtype is not None:
        result = conv_dtype(result, dtype)

    return result

@from_scratch('numpy.add')
def add(a, b):
    a, b = broadcast_arrays(a, b)
    return elementwise_binary(a, b, lambda x, y: x + y)

@from_scratch('numpy.subtract')
def subtract(a, b):
    a, b = broadcast_arrays(a, b)
    return elementwise_binary(a, b, lambda x, y: x - y)

@from_scratch('numpy.multiply')
def multiply(a, b):
    a, b = broadcast_arrays(a, b)
    return elementwise_binary(a, b, lambda x, y: x * y)

@from_scratch('numpy.true_divide')
def true_divide(a, b):

    a, b = broadcast_arrays(a, b)

    def divide(x, y):
        if y == 0:
            if x == 0:
                return float('nan')
            
            elif x > 0:
                return float('inf')
            
            else:
                return float('-inf')
            
        return x / y

    return elementwise_binary(a, b, divide)

@from_scratch("numpy.divide")
def divide(a, b):
    return true_divide(a, b)

@from_scratch('numpy.greater')
def greater(a, b):
    a, b = broadcast_arrays(a, b)
    return elementwise_binary(a, b, lambda x, y: x > y)

@from_scratch('numpy.less')
def less(a, b):
    a, b = broadcast_arrays(a, b)
    return elementwise_binary(a, b, lambda x, y: x < y)

def conv_dtype(a, dtype):
    if isinstance(a, list):
        return [conv_dtype(ai, dtype) for ai in a]

    return dtype(a)

@from_scratch('numpy.sum')
def sum(a, axis=None, dtype=None, where=None, initial=None):
    if dtype is not None:
        a = conv_dtype(a, dtype)

    if where is not None:
        if axis == 1:
            result = []

            for row in a:
                selected = []
                for x, keep in zip(row, where):
                    if keep:
                        selected.append(x)

                result.append(sum(selected))
            return result
    
    if axis is None:
        if not isinstance(a, list):
            return a

        total = 0 if initial is None else initial

        for ai in a:
            total += sum(ai)

        return total

    elif axis == 0:
        return [sum([row[i] for row in a], initial = initial) for i in range(len(a[0]))]

    elif axis == 1:
        return [sum(row, initial = initial) for row in a]

def multiply_scalar(scalar, a):
    if not isinstance(a, list):
        return scalar * a

    return [multiply_scalar(scalar, ai) for ai in a]


def vector_dot(a, b):
    if len(a) != len(b):
        raise ValueError("Vectors must be of the same length!")

    total = 0
    for ai, bi in zip(a, b):
        total += ai * bi

    return total


def vector_matrix_dot(a, b):
    if len(a) != len(b):
        raise ValueError("Vector and matrix cannot be multiplied, incompatible dimensions!")

    result = []

    for j in range(len(b[0])):
        column = [row[j] for row in b]
        result.append(vector_dot(a, column))

    return result

@from_scratch('numpy.dot')
def dot(a, b):
    shape_a = shape(a)
    shape_b = shape(b)

    ndim_a = len(shape_a)
    ndim_b = len(shape_b)
 
    # Scalar involved
    if ndim_a == 0:
        return multiply_scalar(a, b)

    elif ndim_b == 0:
        return multiply_scalar(b, a)

    # 1D x 1D
    elif ndim_a == 1 and ndim_b == 1:
        return vector_dot(a, b)

    # strip away layers of a until it becomes 1D
    elif ndim_a > 1:
        return [dot(sub_list, b) for sub_list in a]

    # strip away layers of b until it becomes 2D
    elif ndim_b > 2:
        return [dot(a, sub_list) for sub_list in b]

    # 1D x 2D
    else:
        return vector_matrix_dot(a, b)

@from_scratch('numpy.transpose')
def transpose(a, axes=None):
    a_shape = shape(a)
    ndims = len(a_shape)
    if axes is None:
        axes = tuple(range(ndims))[::-1]
    else:
        if len(axes) != ndims:
            raise ValueError("Invalid axes")

        if any(axis < -ndims or axis >= ndims for axis in axes):
            raise ValueError("Invalid axes")

        axes = tuple(axis % ndims for axis in axes)

    if sorted(axes) != list(range(ndims)):
        raise ValueError("Invalid axes")
    
    if ndims <= 1:
        return a

    elif ndims == 2:
        rows, cols = a_shape

        if axes == (0, 1):
            return a

        return [[a[i][j] for i in range(rows)] for j in range(cols)]

    else:
        new_shape = tuple(a_shape[i] for i in axes)
        def build(indices):
            if len(indices) == ndims:
                original_indices = tuple(indices[axes.index(i)] for i in range(ndims))

                value = a

                for i in original_indices:
                    value = value[i]

                return value

            return [build(indices + (i,)) for i in range(new_shape[len(indices)])]
        return build(())

@from_scratch("numpy.permute_dims")
def permute_dims(a, axes):
    return transpose(a, axes=axes)

class MyModule:
    model_eval = False

    def register_buffer(self, name, data):
        setattr(self, name, data)

    def eval(self):
        MyModule.model_eval = True
        return self

    def forward(self, *args, **kwargs):
        raise NotImplementedError(f'Module [Module] is missing the required "forward" function')

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def backward(self, d_out):
        raise NotImplementedError()

    def parameters(self):
        return []

    def reset_parameters(self):
        return

    def zero_grad(self, set_to_none=True):
        for param in self.parameters():
            param.zero_grad(set_to_none=set_to_none)

    def get_parameter(self, name):
        return getattr(self, name)

    def __repr__(self):
        return self.__target_path__.split('.')[-1] + "()"

@from_scratch('torch.nn.Parameter')
class MyParameter:
    def __init__(self, data, requires_grad=True):
        self.data = data
        self.grad = None
        self.requires_grad = requires_grad
    def __getattr__(self, name):
        if name == 'grad':
            return self.grad
        if name == 'T':
            pass
        return self.data.__getattr__(name)

    def __getitem__(self, item):
        return self.data.__getitem__(item)

    def __setitem__(self, key, value):
        self.data[key] = value

    def __repr__(self):
        s = 'Parameter containing:\n'
        s += repr(self.data)
        return s

    def zero_grad(self, set_to_none=True):
        if self.requires_grad:
            if set_to_none:
                self.grad = None
            elif self.grad is not None:
                self.grad[:] = 0

    def backward(self, d_out):
        if self.grad is None:
            self.grad = d_out
        else:
            self.grad[:] = d_out

@from_scratch('torch.nn.Sigmoid')
class MySigmoid(MyModule):

    def forward(self, x):
        from numpy import exp, true_divide
        self.output = true_divide(1, 1 + exp(-x))
        return self.output

    def backward(self, d_out):
        return d_out * self.output * (1 - self.output)

@from_scratch('torch.nn.Linear')
class MyLinear(MyModule):

    def __init__(self, in_features, out_features, bias=True):
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias

        self.weight = None
        self.bias = None

        self.reset_parameters()

    def __repr__(self):
        return (f"Linear(in_features={self.in_features}, out_features={self.out_features}, bias={self.use_bias})")

    def reset_parameters(self):
        from numpy.random import rand

        bound = 1 / (self.in_features ** 0.5)
        weights = (2 * rand(self.out_features, self.in_features) - 1) * bound
        self.weight = MyParameter(weights)
        if self.use_bias:
            biases = (2 * rand(self.out_features) - 1) * bound
            self.bias = MyParameter(biases)
        else:
            self.bias = None

    def parameters(self):
        if self.bias is not None:
            return [self.weight, self.bias]

        return [self.weight]

    def forward(self, x):
        from numpy import matmul, transpose, add

        self.input = x
        output = matmul(x, transpose(self.weight.data))

        if self.bias is not None:
            output = add(output, self.bias.data)
        
        return output

    
    def backward(self, d_out):
            from numpy import matmul, reshape, shape, transpose
    
            d_input = matmul(d_out, self.weight.data)
    
            out_features, in_features = shape(self.weight.data)
            num_rows = 1
            for dim in shape(d_out)[:-1]:
                num_rows *= dim
    
            input_rows = reshape(self.input, (num_rows, in_features))
            output_grad_rows = reshape(d_out, (num_rows, out_features))
    
            d_weight = matmul(transpose(output_grad_rows), input_rows)
            self.weight.backward(d_weight)
    
            if self.bias is not None:
                d_bias = matmul([[1] * num_rows], output_grad_rows)[0]
                self.bias.backward(d_bias)
    
            return d_input


@from_scratch('torch.nn.Sequential')
class MySequential(MyModule):

    def __init__(self, *modules):
        self.modules = modules

    def __repr__(self):
        if not self.modules:
            return "Sequential()"

        result = "Sequential(\n"

        for i, module in enumerate(self.modules):
            result += f"  ({i}): {repr(module)}\n"

        result += ")"
        return result

    def forward(self, x):
        for module in self.modules:
            x = module(x)

        return x

    def backward(self, d_out):
        for module in reversed(self.modules):
            d_out = module.backward(d_out)

        return d_out

    def parameters(self):
        params = []

        for module in self.modules:
            params.extend(module.parameters())

        return params

class MyLoss:
    def __init__(self):
        self.value = None
        self.d_in = None
        self.model = None
    def set_model(self, model):
        self.model = model

    def item(self):
        return self.value
    
    def forward(self, yhat, y):
        raise NotImplementedError()
    
    def backward(self):
        d_in = self.d_in
        if self.model is not None:
            d_in = self.model.backward(d_in)
        return d_in
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

@from_scratch('torch.nn.BCELoss')
class MyBCELoss(MyLoss):
    def forward(self, yhat, y):
        from numpy import log, sum

        n = 1
        for dim in yhat.shape:
            n *= dim

        self.value = -sum(y * log(yhat) + (1 - y) * log(1 - yhat)) / n
        self.d_in = ((yhat - y) / (yhat * (1 - yhat) * n))

        return self

@from_scratch('torch.optim.Optimizer')
class MyOptimizer:
    def __init__(self, params, defaults=None):
        if defaults is None:
            defaults = {}
        self.defaults = defaults
        self.params = params

    def zero_grad(self, set_to_none=True):
        for param in self.params:
            param.zero_grad(set_to_none=set_to_none)

    def step(self):
        raise NotImplementedError()

    def __repr__(self):
        s = f'{self.__target_path__.split('.')[-1]} (\n'
        s += 'Parameter Group 0\n'
        for k in sorted(self.defaults.keys()):
            s += f'    {k}: {self.defaults[k]}\n'
        s += ')'
        return s

@from_scratch('torch.optim.SGD')
class MySGD(MyOptimizer):
    def __init__(self, params, lr = 0.001, momentum = 0, dampening = 0, weight_decay = 0, nesterov = False, maximize = False, foreach = None, differentiable = False, fused = None):
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "dampening": dampening,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
            "maximize": maximize,
            "foreach": foreach,
            "differentiable": differentiable,
            "fused": fused
        }

        super().__init__(params, defaults)

        self.lr = lr
        self.momentum = momentum
        self.dampening = dampening
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.maximize = maximize
        self.momentum_buffers = [None for _ in params]

    def step(self):
        for i, param in enumerate(self.params):
            if param.grad is None:
                continue

            grad = param.grad

            if self.maximize:
                grad = -grad

            if self.weight_decay != 0:
                grad = (grad + self.weight_decay * param.data)

            if self.momentum != 0:
                buffer = self.momentum_buffers[i]

                if buffer is None:
                    buffer = grad * 1
                else:
                    buffer = (self.momentum * buffer + (1 - self.dampening) * grad)

                self.momentum_buffers[i] = buffer

            if self.nesterov:
                grad = grad + self.momentum * buffer
            else:
                grad = buffer

            param.data = (param.data - self.lr * grad)


@from_scratch('raschka.gpt.LogisticRegression')
class MyLogisticRegression(MyModule):
    def __init__(self, num_features):
        self.linear = MyLinear(num_features, 1)
        self.sigmoid = MySigmoid()

    def forward(self, x):
        z = self.linear(x)
        return self.sigmoid(z)

    def backward(self, d_out):
        d_out = self.sigmoid.backward(d_out)
        return self.linear.backward(d_out)

    def parameters(self):
        return self.linear.parameters()

@from_scratch("torch.nn.Softmax")
class MySoftmax(MyModule):
    def __init__(self, dim=None):
        self.dim = dim
        self.output = None

    def __repr__(self):
        return f"Softmax(dim={self.dim})"

    def _sum_keepdims(self, x):
        from numpy import matmul, reshape, shape

        dims = shape(x)

        if self.dim is None:
            width = 1
            for size in dims:
                width *= size

            matrix_shape = (width, 1)
            result_shape = (1,) * len(dims)
        else:
            axis = self.dim % len(dims)
            width = dims[axis]

            trailing_size = 1
            for size in dims[axis + 1:]:
                trailing_size *= size

            matrix_shape = (*dims[:axis], width, trailing_size)
            result_shape = (*dims[:axis], 1, *dims[axis + 1:])

        matrix = reshape(x, matrix_shape)
        total = matmul([[1] * width], matrix)
        return reshape(total, result_shape)

    def forward(self, x):
        from numpy import divide, exp

        exponentials = exp(x)
        denominator = self._sum_keepdims(exponentials)
        self.output = divide(exponentials, denominator)
        return self.output

    def backward(self, d_out):
        from numpy import multiply, subtract

        weighted = multiply(d_out, self.output)
        weighted_sum = self._sum_keepdims(weighted)
        return multiply(self.output, subtract(d_out, weighted_sum))
    
@from_scratch('torch.nn.CrossEntropyLoss')
class MyCrossEntropyLoss(MyLoss):
    def __repr__(self):
        return "CrossEntropyLoss()"

    def forward(self, logits, target):
        from numpy import exp, log, sum

        exponentials = exp(logits)
        probabilities = exponentials / sum(exponentials, axis=1, keepdims=True)
        batch_size = logits.shape[0]
        losses = -target * log(probabilities)
        self.value = sum(losses) / batch_size
        self.d_in = (probabilities - target) / batch_size
        
        return self

@from_scratch("torch.optim.AdamW")
class MyAdamW(MyOptimizer):
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False, maximize=False, foreach=None, capturable=False, differentiable=False, fused=None):
        params = list(params)

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "amsgrad": amsgrad,
            "maximize": maximize,
            "foreach": foreach,
            "capturable": capturable,
            "differentiable": differentiable,
            "fused": fused
        }

        super().__init__(params, defaults)

        self.lr = lr
        self.grad_decay, self.squared_grad_decay = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.amsgrad = amsgrad
        self.maximize = maximize

        self.step_counts = [0 for _ in params]
        self.grad_avgs = [param.data * 0 for param in params]
        self.squared_grad_avgs = [param.data * 0 for param in params]
        self.max_squared_grad_avgs = [param.data * 0 for param in params]

    def step(self):
        from numpy import maximum, sqrt

        for i, param in enumerate(self.params):
            if param.grad is None:
                continue

            grad = param.grad

            if self.maximize:
                grad = -grad

            param.data = param.data * (1 - self.lr * self.weight_decay)
            self.step_counts[i] += 1
            self.grad_avgs[i] = self.grad_decay * self.grad_avgs[i] + (1 - self.grad_decay) * grad
            self.squared_grad_avgs[i] = self.squared_grad_decay * self.squared_grad_avgs[i] + (1 - self.squared_grad_decay) * (grad * grad)

            if self.amsgrad:
                self.max_squared_grad_avgs[i] = maximum(self.max_squared_grad_avgs[i], self.squared_grad_avgs[i])
                squared_grad_avg = self.max_squared_grad_avgs[i]
            else:
                squared_grad_avg = self.squared_grad_avgs[i]

            grad_bias_correction = 1 - self.grad_decay ** self.step_counts[i]
            squared_grad_bias_correction = 1 - self.squared_grad_decay ** self.step_counts[i]

            corrected_grad_avg = self.grad_avgs[i] / grad_bias_correction
            corrected_squared_grad_avg = squared_grad_avg / squared_grad_bias_correction

            param.data = param.data - self.lr * corrected_grad_avg / (sqrt(corrected_squared_grad_avg) + self.eps)

@from_scratch("raschka.gpt.SoftmaxRegression")
class MySoftmaxRegression(MyModule):

    def __init__(self, num_inputs,num_outputs):
        self.linear = MyLinear(num_inputs, num_outputs)
        self.softmax = MySoftmax(dim=1)

    def forward(self, x):
        logits = self.linear(x)
        probabilities = self.softmax(logits)

        return probabilities

    def backward(self, d_out):
        d_out = self.softmax.backward(d_out)
        d_input = self.linear.backward(d_out)

        return d_input

    def parameters(self):
        return self.linear.parameters()


@from_scratch("torch.bernoulli")
def bernoulli(input):
    from numpy import shape
    from numpy.random import rand

    draws = rand(*shape(input))
    return (draws < input) * 1.0

@from_scratch("torch.nn.Dropout")
class MyDropout(MyModule):
    def __init__(self, p=0.5):
        if not 0 <= p <= 1:
            raise ValueError("p must be between 0 and 1")
        self.p = p
        self.training = True
        self.scaled_mask = None

    def train(self, mode=True):
        self.training = mode
        return self

    def eval(self):
        return self.train(False)

    def forward(self, x):
        from numpy import shape, broadcast_to
        from torch import bernoulli

        self.scaled_mask = None
        if not self.training or MyModule.model_eval or self.p == 0:
            return x

        if self.p == 1:
            self.scaled_mask = 0.0
        else:
            keep_probability = 1 - self.p
            probabilities = broadcast_to(keep_probability, shape(x))
            self.scaled_mask = bernoulli(probabilities) / keep_probability

        return x * self.scaled_mask

    def backward(self, d_out):
        if self.scaled_mask is None:
            return d_out
        return d_out * self.scaled_mask

@from_scratch("numpy.where")
def where(condition, x, y):
    from numpy import broadcast_arrays

    condition, x, y = broadcast_arrays(condition, x, y)
    def select(mask, if_true, if_false):
        if isinstance(mask, list):
            result = []
            for flag, true_value, false_value in zip(mask, if_true, if_false):
                result.append(select(flag, true_value, false_value))
            return result

        if mask:
            return if_true
        return if_false

    return select(condition, x, y)

@from_scratch("numpy.ravel")
def ravel(x):
    if not isinstance(x, (list, tuple)):
        return [x]

    result = []
    for item in x:
        result.extend(ravel(item))
    return result

@from_scratch("numpy.reshape")
def reshape(x, shape):
    from numpy import ravel

    def product(dims):
        total = 1
        for dim in dims:
            total *= dim
        return total

    if isinstance(shape, int):
        shape = (shape,)
    else:
        shape = tuple(shape)

    flat = ravel(x)
    if any(dim < 0 for dim in shape) or len(flat) != product(shape):
        raise ValueError("cannot reshape to the requested shape")

    def build(values, dims):
        if not dims:
            return values[0]

        chunk_size = product(dims[1:])
        return [build(values[i * chunk_size : (i + 1) * chunk_size], dims[1:]) for i in range(dims[0])]

    return build(flat, shape)


@from_scratch("raschka.gpt.MultiHeadAttention")
class MyMultiHeadAttention(MyModule):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):

        if num_heads <= 0 or d_out <= 0 or d_out % num_heads != 0:
            raise ValueError("d_out must be positive and divisible by num_heads")

        self.d_out = d_out
        self.context_length = context_length
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.scale = self.head_dim ** -0.5

        self.W_query = MyLinear(d_in, d_out, bias=qkv_bias)
        self.W_key = MyLinear(d_in, d_out, bias=qkv_bias)
        self.W_value = MyLinear(d_in, d_out, bias=qkv_bias)
        self.out_proj = MyLinear(d_out, d_out)

        self.softmax = MySoftmax(dim=-1)
        self.dropout = MyDropout(dropout)
        self.mask = []
        for row in range(context_length):
            mask_row = []
            for col in range(context_length):
                is_future = col > row
                mask_row.append(is_future)
            self.mask.append(mask_row)

    def parameters(self):
        layers = (self.W_query, self.W_key, self.W_value, self.out_proj)
        return [param for layer in layers for param in layer.parameters()]

    def forward(self, x):
        from numpy import matmul, multiply, reshape, shape, transpose, where

        b, num_tokens, _ = shape(x)
        if num_tokens > self.context_length:
            raise ValueError("input exceeds context length")

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # (batch, tokens, d_out) -> (batch, tokens, heads, head_dim)
        head_shape = (b, num_tokens, self.num_heads, self.head_dim)
        keys = reshape(keys, head_shape)
        queries = reshape(queries, head_shape)
        values = reshape(values, head_shape)

        # (batch, tokens, heads, head_dim) -> (batch, heads, tokens, head_dim)
        self.keys = transpose(keys, (0, 2, 1, 3))
        self.queries = transpose(queries, (0, 2, 1, 3))
        self.values = transpose(values, (0, 2, 1, 3))

        # One score per query/key pair in each head.
        attn_scores = matmul(self.queries, transpose(self.keys, (0, 1, 3, 2)))

        # True marks future keys. Their scores become -inf.
        mask_bool = [row[:num_tokens] for row in self.mask[:num_tokens]]
        attn_scores = where(mask_bool, float("-inf"), attn_scores)

        scaled_scores = multiply(attn_scores, self.scale)
        self.probabilities = self.softmax(scaled_scores)
        self.attention_weights = self.dropout(self.probabilities)

        context_vec = matmul(self.attention_weights, self.values)
        context_vec = transpose(context_vec, (0, 2, 1, 3))

        # (batch, tokens, heads, head_dim) -> (batch, tokens, d_out)
        context_vec = reshape(context_vec, (b, num_tokens, self.d_out))
        return self.out_proj(context_vec)

    def backward(self, d_out):
        from numpy import add, matmul, multiply, reshape, shape, transpose

        d_context = self.out_proj.backward(d_out)
        batch_size, num_tokens, _ = shape(d_context)

        # (batch, tokens, d_out) -> (batch, heads, tokens, head_dim)
        head_shape = (batch_size, num_tokens, self.num_heads, self.head_dim)
        d_context = reshape(d_context, head_shape)
        d_context = transpose(d_context, (0, 2, 1, 3))

        # Backprop through context = attention_weights @ values.
        d_weights = matmul(d_context, transpose(self.values, (0, 1, 3, 2)))
        d_values = matmul(
            transpose(self.attention_weights, (0, 1, 3, 2)), d_context
        )

        d_probabilities = self.dropout.backward(d_weights)
        d_scores = multiply(self.softmax.backward(d_probabilities), self.scale)

        # Backprop through scores = queries @ keys_t.
        d_queries = matmul(d_scores, self.keys)
        d_keys = matmul(transpose(d_scores, (0, 1, 3, 2)), self.queries)

        # (batch, heads, tokens, head_dim) -> (batch, tokens, d_out)
        projection_shape = (batch_size, num_tokens, self.d_out)
        d_queries = reshape(transpose(d_queries, (0, 2, 1, 3)), projection_shape)
        d_keys = reshape(transpose(d_keys, (0, 2, 1, 3)), projection_shape)
        d_values = reshape(transpose(d_values, (0, 2, 1, 3)), projection_shape)

        d_x_query = self.W_query.backward(d_queries)
        d_x_key = self.W_key.backward(d_keys)
        d_x_value = self.W_value.backward(d_values)

        return add(add(d_x_query, d_x_key), d_x_value)

@from_scratch("numpy.tanh")
def tanh(x, out=None):
    from math import copysign, exp, expm1, tan
    from numpy import shape

    def calculate(value):
        if isinstance(value, (list, tuple)):
            return [calculate(item) for item in value]

        if isinstance(value, complex) and value.real == 0:
            return 1j * tan(value.imag)

        exponent = -2 * abs(value)
        return copysign(-expm1(exponent) / (1 + exp(exponent)), value)

    result = calculate(x)
    if out is None:
        return result

    if shape(result) != shape(out):
        raise ValueError("output shape does not match the result")

    out[:] = result
    return out

@from_scratch("numpy.random.randn")
def randn(*shape):
    from random import gauss

    for dim in shape:
        if dim < 0:
            raise ValueError("negative dimensions are not allowed")

    def build(dims):
        if not dims:
            return gauss(0.0, 1.0)

        return [build(dims[1:]) for _ in range(dims[0])]

    return build(shape)

@from_scratch("raschka.gpt.GELU")
class MyGELU(MyModule):
    def __init__(self):
        from math import pi

        self.scale = (2 / pi) ** 0.5

    def forward(self, x):
        from numpy import tanh

        self.x = x
        self.t = tanh(self.scale * (x + 0.044715 * x ** 3))
        return 0.5 * x * (1 + self.t)

    def backward(self, d_out):
        x = self.x
        t = self.t

        d_inner = self.scale * (1 + 3 * 0.044715 * (x * x))
        d_tanh = (1 - t * t) * d_inner
        return d_out * 0.5 * (1 + t + x * d_tanh)



@from_scratch("raschka.gpt.FeedForward")
class MyFeedForward(MyModule):
    def __init__(self, cfg):
        emb_dim = cfg["emb_dim"]
        hidden_dim = 4 * emb_dim

        self.layers = MySequential(
            MyLinear(emb_dim, hidden_dim),
            MyGELU(),
            MyLinear(hidden_dim, emb_dim),
        )

    def forward(self, x):
        return self.layers(x)

    def backward(self, d_out):
        return self.layers.backward(d_out)

    def parameters(self):
        return self.layers.parameters()

@from_scratch("raschka.gpt.LayerNorm")
class MyLayerNorm(MyModule):
    def __init__(self, emb_dim):
        self.eps = 1e-5
        self.scale = MyParameter([1.0] * emb_dim)
        self.shift = MyParameter([0.0] * emb_dim)

        # Multiply a row by this column to get its mean.
        self.mean_column = [[1.0 / emb_dim] for _ in range(emb_dim)]

    def forward(self, x):
        from numpy import add, divide, matmul, multiply, sqrt, subtract

        mean = matmul(x, self.mean_column)
        centered = subtract(x, mean)
        var = matmul(multiply(centered, centered), self.mean_column)

        self.inv_std = divide(1.0, sqrt(add(var, self.eps)))
        norm_x = multiply(centered, self.inv_std)
        self.normalized = norm_x

        return add(multiply(self.scale.data, norm_x), self.shift.data)
    
    def backward(self, d_out):
        from numpy import matmul, multiply, reshape, shape, subtract

        dims = shape(d_out)
        emb_dim = dims[-1]
        num_rows = 1
        for dim in dims[:-1]:
            num_rows *= dim

        # Add each feature's parameter gradients across batches and tokens.
        row_shape = (num_rows, emb_dim)
        ones_row = [[1.0] * num_rows]
        d_scale_rows = reshape(multiply(d_out, self.normalized), row_shape)
        d_shift_rows = reshape(d_out, row_shape)
        self.scale.backward(matmul(ones_row, d_scale_rows)[0])
        self.shift.backward(matmul(ones_row, d_shift_rows)[0])

        d_normalized = multiply(d_out, self.scale.data)
        mean_grad = matmul(d_normalized, self.mean_column)
        mean_weighted_grad = matmul(
            multiply(d_normalized, self.normalized), self.mean_column
        )

        d_x = subtract(d_normalized, mean_grad)
        d_x = subtract(d_x, multiply(self.normalized, mean_weighted_grad))
        return multiply(d_x, self.inv_std)

    def parameters(self):
        return [self.scale, self.shift]