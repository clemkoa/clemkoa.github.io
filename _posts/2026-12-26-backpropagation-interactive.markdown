---
layout: post
title: "A numerical example of backpropagation"
description: "An interactive, step-by-step numerical example of backpropagation: forward pass, loss, gradients and weight update in a tiny neural network."
categories: software
---

<link rel="stylesheet" href="{{ "/assets/js/backprop/network.css" | relative_url }}?v={{ site.time | date: "%s" }}">

This post aims to give a very simple numerical example of backpropagation in a neural network.
Backpropagation is the algorithm behind the training of every neural network you know, including LLMs (see my post on [attention in transformers]({% post_url 2023-07-18-attention-details %})). There's some math behind it, but I find it useful to also look at small practical examples to understand how it works, step by step.

*AI disclaimer: I used AI to build the interactive figures and to rewrite some sentences. The words in this post are mine.*

## The network

In this post we'll consider a simple neural network with two inputs, two hidden units and one output. Every unit uses a sigmoid activation $$ \sigma(z) = \frac{1}{1 + e^{-z}} $$. We train it on a single example: inputs $$ x = (1.0, 0.5) $$, and we want the output to be $$ t = 0.9 $$. There are no biases, to keep the figures readable.

Each weight is drawn in blue when positive and orange when negative, thicker when larger in magnitude.

<div class="bp-figure" data-mode="forward"></div>
*<center>Figure 1. Run the whole forward pass, or go one layer at a time with the step buttons. Then drag any weight left or right, or move the sliders, and watch the output and the loss change.</center>*

## 1. Forward pass

The forward pass just computes the output, layer by layer. Each hidden unit takes a weighted sum of the inputs, then applies the sigmoid:

$$ z_j = w_{1j} x_1 + w_{2j} x_2 \qquad h_j = \sigma(z_j) $$

The output does the same with the hidden values:

$$ z_o = v_1 h_1 + v_2 h_2 \qquad \hat{y} = \sigma(z_o) $$

With the initial weights we get $$ h_1 = 0.562 $$, $$ h_2 = 0.622 $$ and $$ \hat{y} = 0.508 $$. We wanted 0.9, so we are quite far.

## 2. Loss

To measure how far, we use a loss. Here it's the squared error:

$$ L = \frac{1}{2} (\hat{y} - t)^2 = \frac{1}{2} (0.508 - 0.9)^2 = 0.0768 $$

Training means changing the six weights to make $$ L $$ smaller. You can do it by hand in Figure 1, but with millions of weights we need to know in which direction to move each one. That is the gradient $$ \frac{\partial L}{\partial w} $$: how much the loss changes when the weight changes a tiny bit.

## 3. Backward pass

To calculate this gradient for every weight we start from the loss and work our way back, layer by layer. That is the chain rule, and backpropagation is just applying it from the loss backwards.

Worth noting two derivatives that we'll use a lot in this example:

$$ \frac{\partial L}{\partial \hat{y}} = \hat{y} - t \qquad \sigma'(z) = \sigma(z) (1 - \sigma(z)) $$

The second one is convenient: the derivative of the sigmoid only needs its output, which we kept from the forward pass.

**Output weights.** For $$ v_1 $$, the chain is $$ L \leftarrow \hat{y} \leftarrow z_o \leftarrow v_1 $$:

$$ \frac{\partial L}{\partial v_1} = \underbrace{(\hat{y} - t)}_{\partial L / \partial \hat{y}} \cdot \underbrace{\hat{y}(1 - \hat{y})}_{\partial \hat{y} / \partial z_o} \cdot \underbrace{h_1}_{\partial z_o / \partial v_1} $$

The first two factors are shared by every weight, so we name them $$ \delta_o = (\hat{y} - t)\,\hat{y}(1 - \hat{y}) = -0.098 $$. Then $$ \frac{\partial L}{\partial v_1} = \delta_o h_1 = -0.055 $$.

**Hidden weights.** For $$ w_{11} $$ the chain is longer, $$ L \leftarrow \hat{y} \leftarrow z_o \leftarrow h_1 \leftarrow z_1 \leftarrow w_{11} $$, but it starts with the same $$ \delta_o $$:

$$ \delta_1 = \delta_o \cdot v_1 \cdot h_1 (1 - h_1) \qquad \frac{\partial L}{\partial w_{11}} = \delta_1 x_1 = -0.012 $$

This is the whole trick: the error signal $$ \delta $$ flows backwards through the same weights used in the forward pass, and each weight's gradient is just *the $$ \delta $$ of the unit it feeds into* times *the value it received*.

## 4. Update

Gradient descent moves every weight a small step against its gradient, scaled by the learning rate $$ \eta $$:

$$ w \leftarrow w - \eta \frac{\partial L}{\partial w} $$

With $$ \eta = 1 $$, $$ v_1 $$ goes from 0.500 to 0.555. All six weights move at once, and the loss drops from 0.0768 to 0.0699.

<div class="bp-figure" data-mode="backward"></div>
*<center>Figure 2. The forward pass is already done. Run the backward pass and the update, or step through them one layer at a time. Hover any weight to highlight the path its gradient flows through, and see that gradient as a product of local derivatives. Click a weight to keep it in the panel.</center>*

A few things to notice in Figure 2:

- The output weights get gradients five to ten times larger than the first layer's: the error signal shrinks a bit at every sigmoid it goes through. Stack many layers and you get the vanishing gradient problem.
- $$ w_{12} $$ has a *positive* gradient, so it decreases. Since $$ v_2 $$ is negative, making $$ h_2 $$ smaller makes the output larger. Click it to see the sign of each factor.

## Training

One step only moved the loss from 0.0768 to 0.0699. Training is just repeating the same three steps: forward pass, backward pass, update. After 50 steps the output is 0.83, after 200 it is 0.89.

<div class="bp-figure" data-mode="train"></div>
*<center>Figure 3. Each step is one forward pass, one backward pass and one update. You can still drag the weights.</center>*

Things to try:

- Change the learning rate and see how the loss changes over time.
- Drag $$ v_1 $$ to 0 and train. Then $$ \delta_1 $$ is 0 and the weights going into $$ h_1 $$ stop moving, until $$ v_1 $$ moves away from 0.
- Back in Figure 1, set both inputs to 0. The hidden units output 0.5 whatever their weights, and since each first-layer gradient is multiplied by its input, the first layer cannot learn at all.

## Frozen layers

Freezing a layer means its weights are not updated during training. It is common when fine-tuning a pretrained LLM: most of the network is kept as it is, and only a few layers are trained.

Freezing layers can save memory during training if we freeze the first layers. I want to go through an example here where that's not the case, so we can see what happens.

Let's freeze the output layer, $$ v_1 $$ and $$ v_2 $$, and only train the first layer. What changes in the backward pass?

- $$ \frac{\partial L}{\partial v_1} $$ and $$ \frac{\partial L}{\partial v_2} $$ are no longer needed, so we skip them. That's it for the savings.
- $$ \delta_o $$ is still needed, exactly as before.
- $$ \delta_1 = \delta_o \cdot v_1 \cdot h_1 (1 - h_1) $$ still uses $$ v_1 $$: the error has to go *through* the frozen layer to reach the first layer. A frozen layer still takes part in the backward pass, it just doesn't get updated.
- The first layer gradients $$ \frac{\partial L}{\partial w_{ij}} = \delta_j x_i $$ don't change at all.

<div class="bp-figure" data-mode="frozen"></div>
*<center>Figure 4. The same backward pass and update as Figure 2, with the output layer frozen. Hover a weight to see the path of its gradient: the paths to the first layer still go through the frozen weights.</center>*

After the update, only the first layer has moved, and the loss goes from 0.0768 to 0.0765, a much smaller step than the 0.0699 we got by training everything. Training longer doesn't save it: with $$ v_1 = 0.5 $$ and $$ v_2 = -0.4 $$ fixed, the output can never go above $$ \sigma(0.5) \approx 0.62 $$, whatever the first layer does. After 200 steps it is stuck at 0.59, far from 0.9.

So freezing a layer near the output saves very little compute, since the backward pass still has to go through it. Freezing the *first* layer is different: nothing below it needs a gradient, so the backward pass can stop before reaching it. That's where you can save memory during training.

<script src="{{ "/assets/js/backprop/network.js" | relative_url }}?v={{ site.time | date: "%s" }}"></script>
