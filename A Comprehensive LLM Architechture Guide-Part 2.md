# Chapter 5 — How Large Language Models Learn

At its core, a Large Language Model (LLM) learns by repeatedly trying to predict the next token in a sequence and correcting itself whenever it makes a mistake.

This learning process is similar to how a student improves through practice:

1. Read an example.
2. Make a prediction.
3. Compare the prediction with the correct answer.
4. Measure the mistake.
5. Adjust understanding.
6. Repeat billions of times.

After enough repetitions, the model becomes increasingly accurate at predicting language.


# Learning by Prediction

Suppose the training dataset contains the sentence:

```text
The capital of France is Paris.
```

The model never sees the entire sentence as a single prediction.

Instead, it learns from many smaller prediction tasks.

Example:

| Input | Target |
|--------|---------|
| The | capital |
| The capital | of |
| The capital of | France |
| The capital of France | is |
| The capital of France is | Paris |
| The capital of France is Paris | . |

Every sentence in the training dataset becomes hundreds or thousands of prediction examples.

This process is repeated across billions or trillions of tokens.



# The Learning Pipeline

A simplified training pipeline looks like this:

```text
Training Dataset
       │
       ▼
 Tokenization
       │
       ▼
Convert Tokens to Numbers
       │
       ▼
Neural Network Prediction
       │
       ▼
Calculate Error (Loss)
       │
       ▼
Update Parameters
       │
       ▼
Repeat Billions of Times
```

Every training iteration slightly improves the model's ability to predict the next token.


# The Role of Neural Networks

An LLM is fundamentally a very large neural network.

A neural network is a mathematical function with millions—or billions—of adjustable values called **parameters**.

These parameters determine how the model processes information.

Initially, these parameters contain random values.

Because they are random, the model produces essentially random predictions.

Example:

Input:

```text
The sky is
```

Initial prediction:

```text
banana
```

Obviously incorrect.

After training:

```text
blue
```

Much better.

Training is simply the process of adjusting these parameters until predictions become increasingly accurate.


# Parameters

Parameters are the learned values inside a neural network.

They are not explicitly programmed.

Instead, they are discovered during training.

Think of parameters as the model's accumulated knowledge about language patterns.

Modern LLMs contain billions of parameters.

Examples:

| Model | Parameters |
|--------|------------|
| GPT-2 Small | 117 Million |
| GPT-2 XL | 1.5 Billion |
| GPT-3 | 175 Billion |
| Llama 2 7B | 7 Billion |
| Llama 3 70B | 70 Billion |

Each parameter is simply a floating-point number.

Example:

```text
0.28391

-1.49283

0.00041

3.18392
```

Individually they mean almost nothing.

Collectively they encode complex language behavior.


# What Do Parameters Learn?

Parameters gradually learn statistical relationships such as:

- grammar
- spelling
- sentence structure
- programming syntax
- factual associations
- writing styles
- reasoning patterns
- mathematical relationships

For example, after enough training the model learns relationships like:

```text
king → queen

Paris → France

dog → animal

Python → programming
```

These relationships are not stored as explicit rules.

They emerge naturally from repeated exposure to language.



# Why So Many Parameters?

Human language is extremely complex.

Consider the sentence:

```text
I saw the man with the telescope.
```

Who has the telescope?

The observer?

Or the man?

Language contains ambiguity everywhere.

Capturing these subtle relationships requires enormous representational capacity.

More parameters allow the model to represent increasingly complex patterns.


# Training Data

An LLM learns entirely from its training data.

Typical sources include:

- books
- encyclopedias
- research papers
- documentation
- public websites
- programming repositories
- educational material
- conversations

Before training, the data is heavily processed.


# Data Cleaning

Raw internet data contains many problems:

- duplicate pages
- advertisements
- spam
- corrupted text
- HTML tags
- broken formatting
- low-quality content

Training data therefore goes through extensive cleaning.

Typical preprocessing steps include:

- removing duplicates
- filtering spam
- removing corrupted files
- language detection
- profanity filtering (depending on the dataset)
- document quality scoring

Higher-quality datasets generally produce better models.


# Tokenization

After cleaning, every document is tokenized.

Example:

Original text:

```text
Machine learning is amazing.
```

Tokenized:

```text
["Machine",
" learning",
" is",
" amazing",
"."]
```

Each token is converted into a numerical ID.

Example:

| Token | ID |
|--------|----|
| Machine | 5821 |
| learning | 1943 |
| is | 329 |
| amazing | 8127 |
| . | 13 |

The neural network never processes text directly.

It only processes numbers.


# The Training Objective

The objective is simple:

Predict the next token.

Suppose the model sees:

```text
Machine learning is
```

Possible predictions:

| Token | Probability |
|--------|------------|
| difficult | 12% |
| fun | 18% |
| amazing | 55% |
| terrible | 3% |
| expensive | 12% |

The correct answer is:

```text
amazing
```

If the model assigns a low probability to "amazing," it has made an error.

Training adjusts the parameters so that next time "amazing" receives a higher probability.


# Loss

The model needs a way to measure how wrong it is.

This measurement is called the **loss**.

A high loss means:

> The prediction was poor.

A low loss means:

> The prediction was accurate.

Training attempts to minimize the loss over time.

Graphically:

```text
High Loss

↓

Lower Loss

↓

Even Lower Loss

↓

Converged Model
```



# Cross-Entropy Loss

Most modern LLMs use **cross-entropy loss**.

Conceptually:

- If the correct token receives high probability,
  the loss is small.

- If the correct token receives low probability,
  the loss is large.

Example:

Correct token:

```text
Paris
```

Prediction:

| Token | Probability |
|--------|------------|
| Paris | 97% |
| London | 2% |
| Berlin | 1% |

Very low loss.

Now:

| Token | Probability |
|--------|------------|
| London | 60% |
| Berlin | 30% |
| Paris | 10% |

Much larger loss.

Training tries to reduce this discrepancy.



# Backpropagation

After calculating the loss, the model asks:

> Which parameters caused this mistake?

Backpropagation answers this question.

It computes how each parameter contributed to the prediction error.

Conceptually:

```text
Prediction

↓

Loss

↓

Calculate Responsibility

↓

Adjust Parameters
```

Backpropagation is the mechanism that enables learning.

Without it, the model would never improve.



# Gradient Descent

Once the model knows which parameters contributed to the error, it updates them.

This optimization process is called **gradient descent**.

Imagine standing on a mountain covered in fog.

Your goal is to reach the lowest point.

You cannot see the entire mountain.

Instead:

- take a small step downhill
- check the slope again
- repeat

Eventually you reach the valley.

Training works similarly.

The "valley" represents the lowest possible loss.



# The Optimizer

Gradient descent describes the general idea.

An **optimizer** determines exactly how parameters should change.

Modern LLMs commonly use:

- Adam
- AdamW

These optimizers automatically adapt learning rates for different parameters, making training faster and more stable.



# Learning Rate

The learning rate controls how large each parameter update should be.

Too small:

```text
Very slow learning
```

Too large:

```text
Training becomes unstable
```

A good learning rate balances speed and stability.



# Batch Size

Instead of processing one sentence at a time, LLMs process many examples together.

A batch might contain:

- 64 sequences
- 512 sequences
- 2048 sequences
- thousands of sequences

Larger batches improve GPU utilization but require more memory.


# Epochs

An epoch represents one complete pass through the training dataset.

Example:

Dataset:

```text
100 billion tokens
```

One epoch means:

The model has processed all 100 billion tokens once.

Large foundation models often train for only a small number of epochs because their datasets are enormous.



# Checkpoints

Training can last for weeks or months.

The model's parameters are periodically saved.

These saved versions are called **checkpoints**.

Example:

```text
checkpoint_10000.pt

checkpoint_20000.pt

checkpoint_50000.pt
```

If training fails, it can resume from the latest checkpoint instead of starting over.



# Why Training Is Expensive

Training modern LLMs requires:

- enormous datasets
- high-end GPUs
- massive storage
- fast networking
- weeks of continuous computation

The cost arises from repeating the prediction-and-update cycle trillions of times.

A simplified view:

```text
Read Tokens

↓

Predict

↓

Calculate Loss

↓

Update Parameters

↓

Repeat
```

This loop may execute trillions of times before training is complete.



# Emergent Learning

One of the most fascinating aspects of LLMs is that many abilities are never explicitly taught.

The model is **never directly trained** to:

- summarize articles
- translate languages
- write poetry
- answer questions
- explain code

Instead, these capabilities emerge from becoming extremely good at predicting the next token.

This phenomenon is known as **emergent behavior**.

As models become larger and are trained on more data, entirely new capabilities can appear unexpectedly.



# What an LLM Actually Learns

It is tempting to think that an LLM memorizes the internet.

In reality, it compresses statistical patterns into billions of parameters.

Rather than storing exact documents, it learns:

- which words commonly appear together
- how sentences are structured
- how ideas relate
- how programming languages are written
- how mathematical notation is used
- how conversations typically unfold

This compressed statistical representation enables the model to generate coherent language for prompts it has never seen before.



# Key Takeaways

- LLMs learn by predicting the next token.
- Every prediction is compared against the correct token.
- The prediction error is measured using a loss function.
- Backpropagation identifies which parameters caused the error.
- Gradient-based optimization updates the parameters.
- Repeating this process billions of times gradually teaches the model the statistical structure of language.
- The model does not memorize rules; it learns patterns encoded in billions of numerical parameters.
- Many sophisticated capabilities emerge naturally from large-scale next-token prediction.
