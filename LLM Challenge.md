# Technical Challenge: Building a Custom LLM Core Decoding Engine & GQA Paged Inference Runtime

## Part 1: System Architecture & Design Constraints
You are building a high-throughput inference serving engine for an open-source, frontier-class Decoder-Only Transformer. To bypass high VRAM constraints and context-window memory degradation, your architecture must discard standard Multi-Head Attention (MHA) in favor of **Grouped-Query Attention (GQA)**. 

Furthermore, your production deployment faces severe VRAM internal fragmentation. You are tasked with implementing a dynamic **PagedAttention** architecture that drops continuous sequence allocations, splitting the Key-Value (KV) Cache into fixed-size virtual blocks mapped non-contiguously.

## Part 2: The Core Engineering Challenge

### Section A: Low-Level Subword Tokenizer Engine
Implement a miniature, deterministic **Byte-Pair Encoding (BPE)** tokenization method. Given a raw input string, the engine must look up a static base vocabulary and iteratively merge character byte pairs based on predefined frequent token pairs, converting arbitrary strings into an explicit integer list of Token IDs.

### Section B: Grouped-Query Attention (GQA) Matrix Math Engine
Implement the pure mathematical forward pass of a GQA attention block. The function must accept an input tensor and slice it into $8$ Query Heads, but only $2$ Key and Value Heads (a $4:1$ Grouping Ratio). It must compute Scaled Dot-Product Attention utilizing explicit matrix multiplication, causal masking (preventing future token lookahead), and value aggregation:

$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d}_k} + \mathbf{M}\right)\mathbf{V}$$

Where $\mathbf{M}$ is the lower-triangular causal matrix ($0$ for valid attention, $-\infty$ for masked tokens).

### Section C: PagedAttention Virtual Block Cache Allocator
Build an operating-system-inspired memory management runtime. Instead of reserving continuous chunks of VRAM for the KV cache of a generating sequence, implement an orchestrator that fragments the incoming Key and Value vectors into small, fixed-size blocks (e.g., block size of 2 tokens) and dynamically maps them to arbitrary physical block slots via a Virtual Block Table mapping index.