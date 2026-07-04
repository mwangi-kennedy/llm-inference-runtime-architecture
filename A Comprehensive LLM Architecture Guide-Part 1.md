# Large Language Models (LLMs): A Comprehensive Architecture Guide

> A complete guide to understanding Large Language Models (LLMs), from first principles to modern architectures, training, inference, limitations, and practical considerations.

---

# Table of Contents

- Chapter 1 — Introduction to Large Language Models
- Chapter 2 — Understanding Language as Data
- Chapter 3 — Tokens and Tokenization
- Chapter 4 — Next Token Prediction
- Chapter 5 — How LLMs Learn
- Chapter 6 — Pretraining
- Chapter 7 — Fine-tuning
- Chapter 8 — Hallucinations
- Chapter 9 — Improving Accuracy
- Chapter 10 — Retrieval-Augmented Generation (RAG)
- Chapter 11 — Inference
- Chapter 12 — Token Costs
- Chapter 13 — End-to-End LLM Workflow
- Chapter 14 — The Future of LLMs

---

# Chapter 1 — Introduction to Large Language Models

## What is a Large Language Model?

A Large Language Model (LLM) is a machine learning model trained to understand and generate human language.

Unlike traditional software that follows explicitly programmed rules, an LLM learns statistical patterns from enormous collections of text. During training, it reads billions or even trillions of words from books, articles, websites, documentation, research papers, conversations, and many other sources.

Instead of memorizing exact answers, an LLM learns relationships between words, phrases, sentences, and ideas.

Its primary task is surprisingly simple:

> Predict the next token in a sequence.

Everything an LLM does, from answering questions to writing code, is built upon this single objective.

---

## An Intuitive Analogy

Imagine reading millions of books throughout your life.

Over time you begin to notice patterns:

- Certain words often appear together.
- Questions usually have particular types of answers.
- Stories follow recognizable structures.
- Programming languages have consistent syntax.
- Mathematical proofs follow logical steps.

Eventually, when someone starts a sentence, you become remarkably good at predicting how it might continue.

An LLM works similarly but at a vastly larger scale.

Rather than remembering facts exactly like a database, it learns statistical relationships between pieces of language.



## Why Are They Called "Large"?

The word **Large** refers to several aspects simultaneously.

### Large Training Data

Modern LLMs are trained on datasets containing trillions of words.

These datasets may include:

- Books
- Wikipedia
- Research papers
- Technical documentation
- Public websites
- Programming code
- Online discussions

The enormous amount of data exposes the model to an immense variety of language patterns.



### Large Neural Networks

Modern LLMs contain billions or even hundreds of billions of trainable parameters.

Examples include:

| Model | Approximate Parameters |
|---------|-----------------------|
| GPT-2 | 1.5 Billion |
| Llama 2 7B | 7 Billion |
| GPT-3 | 175 Billion |
| Llama 3 70B | 70 Billion |

More parameters generally allow the model to represent more complex language patterns, although bigger is not always better.

---

### Large Compute

Training an LLM requires enormous computational resources.

Training typically involves:

- Thousands of GPUs
- Weeks or months of computation
- Petabytes of storage
- Millions of dollars in infrastructure

Because of these costs, only a handful of organizations currently train frontier foundation models.


# Chapter 2 — Understanding Language as Data

Humans see language as sentences.

Computers do not.

A computer only understands numbers.

Therefore, before an LLM can process language, every piece of text must be converted into numerical representations.

The processing pipeline looks like this:

```
Text

↓

Tokenization

↓

Tokens

↓

IDs

↓

Embeddings

↓

Neural Network
```

Everything begins with **tokens**.



# Chapter 3 — Tokens

## What is a Token?

A token is the smallest unit of text processed by an LLM.

Many people assume a token is simply a word.

This is only partially true.

A token may be:

- a complete word
- part of a word
- punctuation
- whitespace
- numbers
- symbols

Different tokenizers split text differently.

---

## Example

Sentence:

```
Hello, how are you today?
```

One tokenizer may produce:

```
["Hello",
 ",",
 " how",
 " are",
 " you",
 " today",
 "?"]
```

This sentence contains **7 tokens**.

Notice that spaces may be attached to tokens.

---

## Another Example

Word:

```
Unbelievable
```

may become

```
["Un",
 "believable"]
```

Two tokens instead of one.

---

## Programming Example

Input

```
print("Hello")
```

might become

```
["print",
 "(",
 "\"",
 "Hello",
 "\"",
 ")"]
```

The tokenizer understands programming syntax differently than natural language.

---

# Why Not Process Characters?

Suppose we processed language character by character.

```
H
e
l
l
o
```

Five separate processing steps would be required.

Now imagine an entire book.

Character-level processing becomes inefficient.

Whole-word processing also has problems because there are millions of possible words.

Tokens provide a compromise.

They reduce vocabulary size while remaining expressive.

---

# Types of Tokens

## Whole Word Tokens

Example

```
cat
dog
computer
```

Each word becomes one token.

---

## Subword Tokens

Example

```
running

↓

run
ning
```

Subword tokenization allows unknown words to be represented by combining smaller pieces.

---

## Character Tokens

Example

```
hello

↓

h
e
l
l
o
```

Rarely used in modern LLMs because sequences become much longer.

---

## Special Tokens

Special tokens have predefined meanings.

Examples include:

```
<BOS>    Beginning of sentence

<EOS>    End of sentence

<PAD>    Padding

<UNK>    Unknown token
```

Different models define different special tokens.



# Why Tokens Matter

Tokens determine:

- model input length
- memory usage
- inference speed
- API costs
- context window limits

Everything inside an LLM is measured in tokens rather than words.



## Example Token Counts

| Text | Approximate Tokens |
|--------|-------------------|
| Hello | 1 |
| Hello there | 2 |
| Artificial Intelligence | 2 |
| GPT-4 | 2 |
| I love machine learning | 5 |

These counts vary depending on the tokenizer.

---

# Context Window

An LLM cannot read unlimited text.

Instead, it processes only a fixed number of tokens at once.

This limit is called the **context window**.

Example context windows:

| Model | Context Window |
|---------|---------------|
| GPT-3 | 4K tokens |
| GPT-3.5 | 16K tokens |
| GPT-4 Turbo | 128K tokens |
| Claude | 200K+ tokens |

If the conversation exceeds the context window, older tokens must be removed or summarized.

---

# Chapter 4 — Next Token Prediction

Everything an LLM does can be reduced to one task:

> Predict the next token.

Suppose the input is:

```
The weather today is
```

The model does not immediately generate an entire sentence.

Instead, it predicts only the next token.

For example:

| Candidate Token | Probability |
|-----------------|------------|
| sunny | 0.31 |
| cold | 0.25 |
| rainy | 0.17 |
| warm | 0.12 |
| beautiful | 0.05 |

The model chooses one token.

Suppose it selects:

```
sunny
```

The sentence becomes

```
The weather today is sunny
```

Now it predicts the next token again.

Possible predictions:

| Candidate | Probability |
|------------|------------|
| today | 0.28 |
| and | 0.25 |
| . | 0.21 |
| with | 0.10 |

Again, one token is selected.

This process repeats until the model generates a stopping token or reaches the maximum output length.

---

## Autoregressive Generation

Because each prediction depends on all previous tokens, this process is called **autoregressive generation**.

```
Input

↓

Predict Token

↓

Append Token

↓

Predict Again

↓

Append Again

↓

Repeat
```

The model never predicts an entire paragraph at once.

It builds text one token at a time.

---

# Why This Works

During training, the model has already seen billions of examples like:

```
The sky is blue.

The sky is cloudy.

The weather is sunny.

The weather is cold.

The weather is rainy.
```

Rather than memorizing each sentence, it learns statistical relationships between tokens.

When it encounters:

```
The weather today is
```

it has learned that words such as

- sunny
- rainy
- cold
- warm

are common continuations.

Generation is therefore a probability estimation problem rather than a fact retrieval problem.



# Key Takeaways

- LLMs process tokens, not words.
- Every input is converted into tokens before processing.
- Every output is generated token by token.
- The only objective of an LLM is next-token prediction.
- Complex abilities such as reasoning, coding, and conversation emerge from repeatedly predicting the most likely next token.



**Next:** Chapter 5 

 How LLMs Learn (Training, Parameters, Neural Networks, and Why Prediction Improves with Experience)