# Autograd Engine & Neural Network Framework from Scratch

A lightweight automatic differentiation engine
This project builds the core components of modern deep learning frameworks from first principles, including computational graphs backpropagation, neural network layers, and training on the MNIST handwritten digit classification dataset.

## Features

### Automatic Differentiation Engine

* Dynamic computational graph construction
* Backpropagation
* Automatic gradient computation using the chain rule

### Mathematical Operations

Implemented with gradient support:

* Addition (`+`)
* Subtraction (`-`)
* Multiplication (`*`)
* Division (`/`)
* Power (`**`)
* Hyperbolic Tangent (`tanh`)
* Exponential (`exp`)
* Logarithm (`log`)

### Neural Network Components

* Neuron
* Multi-Layer Perceptron (MLP)
* Gradient-based optimization

### Classification Utilities

* Softmax activation
* Cross-Entropy Loss


### MNIST Digit Recognition

The framework is capable of training a neural network to classify handwritten digits from the MNIST dataset without using PyTorch, TensorFlow, or any external automatic differentiation library.


## Example: Automatic Differentiation

```python
x1 = Value(2.0)
x2 = Value(3.0)

y = x1 * x2 + x1

y.backward()

print(x1.grad)
print(x2.grad)
```

---

## Example: Training a Neural Network

```python
model = MLP(784, [64, 10])

logits = model(image)

probs = softmax(logits)

loss = -probs[label].log()

loss.backward()
```

---

## MNIST Classification

### Dataset

* 28 × 28 grayscale handwritten digit images
* 784 input features after flattening
* 10 output classes (digits 0–9)

### Model Architecture

```text
784 → Hidden Layer → 10
```

### Training Pipeline

1. Load and normalize MNIST images
2. Forward pass through the MLP
3. Compute softmax probabilities
4. Compute cross-entropy loss
5. Backpropagate gradients
6. Update parameters using gradient descent

---

## Concepts Implemented

This project demonstrates understanding of:

* Computational Graphs
* Backpropagation
* Chain Rule
* Gradient Descent
* Neural Networks
* Activation Functions
* Softmax
* Cross-Entropy Loss
---

## Why This Project?

Modern deep learning frameworks such as PyTorch automate gradient computation behind the scenes. This project recreates those fundamental mechanisms from scratch to provide a deeper understanding of how neural networks learn.

By building the entire training pipeline manually, it helps in understanding the implementation of the core ideas behind deep learning systems.

---

## References

* Andrej Karpathy's Micrograd


---

## Future Improvements

* Tensor-based autograd engine
* Mini-batch training
* Adam optimizer
* Additional activation functions (ReLU, GELU, Sigmoid)
* Gradient checking
* GPU acceleration
* Transformer components