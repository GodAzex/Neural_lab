# Neural Lab — Developer Notes

Last reviewed: 2026-12-30

This is a living reference for the current code, not a completed user API. It records how the system works, why each part exists, and what is still missing.

## 1. Project direction

Neural Lab aims to become an easy-to-use, transparent and capable deep learning framework. The first goal is a correct neural network written from fundamentals. Later goals include real datasets, flexible models, automatic differentiation, tensors, and faster CPU/GPU execution.

Learning rule: understand the problem and mathematics first, design the feature, implement it, test it, and update these notes.

## 2. Architecture

```text
network.py    Network: owns layers and controls the flow between them
    |
    +-- layer.py    Layer: owns neurons and operates on them as a group
            |
            +-- neuron.py   Neuron: owns weights and bias, calculates one output
```

A neuron does not know the whole network. A layer gives the same input vector to all its neurons. A network sends one layer's outputs into the next layer.

### Example: current network

```python
model = network([
    layer(neuron_count=4, weight_count=2),
    layer(neuron_count=6, weight_count=4),
    layer(neuron_count=1, weight_count=6)
])
```

| Stage | Inputs | Neurons | Weights | Biases | Outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layer 1 | 2 | 4 | 8 | 4 | 4 |
| Layer 2 | 4 | 6 | 24 | 6 | 6 |
| Layer 3 | 6 | 1 | 6 | 1 | 1 |
| Total parameters | | 11 | 38 | 11 | |

The model has 49 trainable parameters (38 weights + 11 biases). Each neuron receives all inputs to its layer. The neuron count in one layer must match the input count of the next layer.

## 3. Function reference

### neuron.py

| Function | Purpose | Parameters | Returns / side effects |
| --- | --- | --- | --- |
| `neuron(weight_number)` | Create a neuron | Number of inputs/weights | Neuron object; initializes separate random weights and one bias |
| `predict(inputs)` | Calculate weighted sum and sigmoid | List or tuple of inputs, same length as weights | One float; no parameter changes |
| `train(train_data, lr)` | Train one neuron through one pass of dataset | Pairs of (inputs, expected scalar), learning rate | None; changes weights and bias after each example |
| `stats()` | Inspect current parameters | None | Prints weights and bias; returns None |
| `accuracy(train_data)` | Measure binary classification accuracy | Nonempty dataset of (inputs, expected 0 or 1) | Accuracy percentage; no training |

```python
n = neuron(weight_number=2)
result = n.predict([1, 0])
n.train([([1, 0], 1)], lr=0.1)
```

The module also contains AND, OR and XOR datasets. A single sigmoid neuron can learn linearly separable gates such as AND and OR, but not XOR perfectly.

### layer.py

| Function | Purpose | Parameters | Returns / side effects |
| --- | --- | --- | --- |
| `layer(neuron_count, weight_count)` | Create a fully connected layer | Number of neurons, inputs per neuron | Layer object |
| `predict(inputs)` | Calculate every neuron's output | One shared input vector | List of outputs, one per neuron |
| `update(inputs, deltas, lr)` | Apply already calculated deltas | Inputs to this layer, one delta per neuron, learning rate | Intended: None; changes weights and biases. Current index bug must be fixed. |

```python
l = layer(neuron_count=2, weight_count=3)
outputs = l.predict([1, 0, 1])  # two floats
```

`layer.update()` is not responsible for calculating error or delta. Those values must already exist before it runs.

### network.py

| Function | Purpose | Parameters | Returns / side effects |
| --- | --- | --- | --- |
| `network(layers)` | Assemble compatible layers | Ordered list of layer objects | Network object; checks adjacent layer sizes |
| `forward(inputs)` | Calculate and collect every layer's outputs | Original model input vector | List containing original inputs followed by each layer's output vector |
| `predict(inputs)` | Get only the final output | Original model input vector | Last output list, not a single float |
| `accuracy(train_data)` | Measure accuracy | Dataset | Currently incompatible with list output; needs fixing |
| `error_calculator(train_data)` | Calculate mean absolute error | Dataset | Currently incompatible with list output; needs fixing |

The new architecture does not have a `network.train()` function yet. It also does not have a `layer.backward()` function yet.

### Why forward and predict are separate

Example returned by `forward([1, 0])` (illustrative numbers):

```text
index 0: [1, 0]                       original inputs
index 1: [0.2, 0.7, 0.4, 0.8]         layer 1 outputs
index 2: [0.3, 0.4, 0.9, 0.1, 0.5, 0.6]  layer 2 outputs
index 3: [0.85]                       layer 3 outputs
```

`predict([1, 0])` returns only `[0.85]`.

During training, the intermediate outputs are necessary because each layer's output is the next layer's input. The cached sigmoid outputs are also needed to compute sigmoid derivatives.

For layer index `k` (starting at 0):
- Its input is `activations[k]`.
- Its output is `activations[k + 1]`.

## 4. Mathematics

### Forward calculation

| Formula | Meaning | Where the information comes from |
| --- | --- | --- |
| `z = sum(x[i] * w[i]) + b` | Weighted sum | Inputs, neuron weights, neuron bias |
| `a = 1 / (1 + exp(-z))` | Sigmoid output | Weighted sum |
| `error = y - a` | Signed prediction difference | Expected output y and actual output a |
| `sigmoid_derivative = a * (1 - a)` | Local slope of sigmoid | The neuron's sigmoid output |

Sigmoid gives a continuous output between 0 and 1 and adds nonlinearity. Its derivative describes how much the output changes locally when z changes. It does NOT undo sigmoid.

Example: inputs [1, 0, 1], weights [0.5, -0.3, 0.8], bias -0.2:
- z = 0.5 + 0 + 0.8 - 0.2 = 1.1
- a ≈ 0.7503

### Error, loss and delta

These are different concepts:
- Error: the signed difference between expected and predicted value.
- Loss: a number measuring how bad a prediction is.
- Delta: the training signal for a neuron, defined here as the negative derivative of loss with respect to its weighted sum z.
- Learning rate (lr): controls the size of the parameter update.

Planned convention for binary classification: sigmoid output + binary cross-entropy (BCE). The loss is `-y*log(a) - (1-y)*log(1-a)`. For this particular combination, output delta simplifies to `y - a`, matching the existing single-neuron update rule. The sigmoid derivative cancels in that calculation. BCE loss evaluation is not implemented in the current code. If using half squared error instead, output delta is `(y - a) * a * (1 - a)`. Do not mix these formulas.

### Hidden-layer delta (planned)

For a hidden neuron i:

```text
backward_signal[i] = sum(next_delta[j] * next_layer.neurons[j].weights[i])
delta[i] = backward_signal[i] * output[i] * (1 - output[i])
```

Sum over every neuron j in the next layer, because the current neuron contributes to each of them.

Example: current neuron output = 0.5; next deltas = [0.4, 0.2]; outgoing weights = [0.5, 0.8].
- Backward signal = 0.4*0.5 + 0.2*0.8 = 0.36
- Delta = 0.36*0.5*(1-0.5) = 0.09

Why multiply by the slope? This is the chain rule: the weight affects z, z affects the activation, and activation affects downstream loss. The gradient measures that combined effect on loss. Learning rate scales the resulting update; it does not replace this calculation.

### Parameter updates

Using the negative-gradient convention above:

```text
new_weight = old_weight + lr * delta * input
new_bias   = old_bias + lr * delta
```

The input is the particular value entering the connection being updated, not the neuron output. Bias acts like a connection with constant input 1.

Example: old weights [0.4, 0.6], bias 0, input [1, 0], delta 0.4, lr 0.1:
- New weights = [0.44, 0.60]
- New bias = 0.04

## 5. Planned training flow

For each (inputs, expected) training example:

```text
1. FORWARD     -> cache inputs and all activations
2. OUTPUT      -> compute final layer deltas from expected and predicted values
3. BACKWARD    -> compute hidden deltas from last layer toward first layer
4. UPDATE      -> update each layer's weights and biases
```

Calculate all deltas using the original weights of this forward pass before changing any weights. Repeat for the entire dataset (one epoch), and repeat epochs as necessary.

Example of update data for layer k:
- Inputs: activations[k]
- Deltas: layer_deltas[k]
- Learning rate: lr

The plan is to understand this as one training process first, then decide which parts to separate into functions.

## 6. Current status and next work

Based on source inspection, not a runtime test:

- [x] Random neuron initialization
- [x] Sigmoid neuron prediction
- [x] Single-neuron training implementation
- [x] Configurable dense layers
- [x] Configurable network and adjacent-layer validation
- [x] Forward activation collection and prediction
- [ ] Fix layer.update: its inner loop currently iterates over float weight values but uses them as list indices.
- [ ] Implement and verify network training with dynamic backpropagation.
- [ ] Correct network accuracy and error_calculator: predict returns a list, but these methods assume a scalar.
- [ ] Choose and document target shape conventions.
- [ ] Add reproducible tests with fixed weights; test XOR and loss reduction.
- [ ] Move demonstration code under a main guard so importing network.py does not execute it.
- [ ] Later: input validation (including empty data / zero-width layers), numerically stable sigmoid, dedicated loss functions.

### Next session

Start with the difference between forward activations and deltas. Review layer.update with a two-neuron example. Then fix its indexing, test the update, and design the complete training flow before coding it.

## 7. Long-term roadmap (not implemented)

1. Correct general dense networks, training, tests and documentation.
2. Multiple output units, activation/loss choices, regression and classification; real tabular datasets.
3. Tensor and automatic differentiation architecture, efficient batching, optimizers, model persistence.
4. Larger model building blocks (e.g. convolution and attention), benchmarks, CPU vectorization and GPU backends as feasible.
5. Public packaging, examples, reliable API design and community feedback.

Do not treat this as a fixed schedule. Measure correctness and usefulness before optimizing or adding features.

## 8. Maintenance

After a session, update changed function signatures and formulas, check off verified features, and write the next small task. Keep planned designs marked as planned. Avoid maintaining a second copy of the source code here.
