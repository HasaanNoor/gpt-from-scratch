@from_scratch("torch.bernoulli")
def bernoulli(input):
    def sample(probability):
        if isinstance(probability, list):
            return [sample(value) for value in probability]

        if not 0 <= probability <= 1:
            raise ValueError("Bernoulli probabilities must be between 0 and 1")

        return float(random.random() < probability)
    
    return sample(input.tolist() if hasattr(input, "tolist") else input)


@from_scratch("torch.nn.Dropout")
class MyDropout(MyModule):
    def __init__(self, p=0.5, inplace=False):
        if not 0 <= p <= 1:
            raise ValueError("p must be between 0 and 1")

        self.p = p
        self.inplace = inplace
        self.training = True
        self.scaled_mask = None

    def __repr__(self):
        return f"Dropout(p={self.p}, inplace={self.inplace})"

    def train(self, mode=True):
        self.training = mode
        return self

    def eval(self):
        return self.train(False)

    def forward(self, x):
        self.scaled_mask = None

        if not self.training or MyModule.model_eval or self.p == 0:
            return x

        values = x.tolist()
        keep_probability = 1 - self.p

        if self.p == 1:
            self.scaled_mask = 0.0
        else:
            mask = self.make_mask(values, keep_probability)
            self.scaled_mask = multiply(mask, 1 / keep_probability)

        output = multiply(values, self.scaled_mask)
        if self.inplace:
            x[...] = output
            return x

        return output

    def make_mask(self, values, keep_probability):
        if keep_probability == 0.5:
            from numpy.random import rand

            def sample(value):
                if isinstance(value, list):
                    return [sample(item) for item in value]

                # The CPU reference consumes two words for each mask entry.
                first_draw = rand(2)[0]
                first_word_bits = int(float(first_draw) * (1 << 24))
                return float((first_word_bits & (1 << 20)) == 0)

            return sample(values)

        def make_probabilities(value):
            if isinstance(value, list):
                return [make_probabilities(item) for item in value]
            return keep_probability

        return bernoulli(make_probabilities(values))

    def backward(self, d_out):
        if self.scaled_mask is None:
            return d_out

        return multiply(d_out.tolist(), self.scaled_mask)