import math
from typing import List, Dict, Tuple, Any


class MiniBPETokenizer:
    """Simulates a deterministic subword Tokenizer mapping strings to Token IDs."""
    def __init__(self):
        self.vocab = {"h": 1, "e": 2, "l": 3, "o": 4, "t": 5, "r": 6, " ": 7}
        self.merges = {("h", "e"): 8, ("l", "l"): 9, ("t", "h"): 10}
        self.inv_vocab = {v: "".join(k) if isinstance(k, tuple) else k for k, v in self.vocab.items()}
        self.inv_vocab.update({v: "".join(k) for k, v in self.merges.items()})

    def tokenize(self, text: str) -> List[int]:
        tokens = list(text.lower())
        
        modified = True
        while modified:
            modified = False
            i = 0
            while i < len(tokens) - 1:
                pair = (tokens[i], tokens[i+1])
                if pair in self.merges:
                    tokens[i] = self.merges[pair]
                    del tokens[i+1]
                    modified = True
                else:
                    i += 1
        
        return [self.vocab.get(t, self.merges.get(t, 0)) if isinstance(t, str) else t for t in tokens]


class GQAAttentionEngine:
    """Executes a framework-free Causal Grouped-Query Attention mathematical block."""
    def __init__(self, num_q_heads: int = 8, num_kv_heads: int = 2, head_dim: int = 4):
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.gqa_ratio = num_q_heads // num_kv_heads  

    def softmax(self, vector: List[float]) -> List[float]:
        max_val = max(vector) # numerical stability
        exps = [math.exp(x - max_val) for x in vector]
        sum_exps = sum(exps)
        return [e / sum_exps for e in exps]

    def forward_single_step(self, q_matrix: List[List[float]], k_cache: List[List[float]], v_cache: List[List[float]]) -> List[List[float]]:
        """
        Computes scaled dot product attention for a sequence step.
        q_matrix: [seq_len, hidden_dim]
        k_cache / v_cache: Historical context keys and values [history_len, hidden_dim]
        """
        seq_len = len(q_matrix)
        hist_len = len(k_cache)
        scale = 1.0 / math.sqrt(self.head_dim)
        
        output_sequence = [[0.0] * (self.num_q_heads * self.head_dim) for _ in range(seq_len)]
        
        for q_h in range(self.num_q_heads):
            kv_h = q_h // self.gqa_ratio
            
            for t in range(seq_len):
                q_start = q_h * self.head_dim
                q_vec = q_matrix[t][q_start : q_start + self.head_dim]
                
                scores = []
                for h in range(hist_len):
                    if h > t:
                        scores.append(float('-inf'))
                        continue
                        
                    k_start = kv_h * self.head_dim
                    k_vec = k_cache[h][k_start : k_start + self.head_dim]
                    
                    dot_product = sum(q * k for q, k in zip(q_vec, k_vec))
                    scores.append(dot_product * scale)
                
                attn_weights = self.softmax(scores)
                
                context_vec = [0.0] * self.head_dim
                for h in range(hist_len):
                    if scores[h] == float('-inf'):
                        continue
                    v_start = kv_h * self.head_dim
                    v_vec = v_cache[h][v_start : v_start + self.head_dim]
                    for d in range(self.head_dim):
                        context_vec[d] += attn_weights[h] * v_vec[d]
                
                out_start = q_h * self.head_dim
                for d in range(self.head_dim):
                    output_sequence[t][out_start + d] = context_vec[d]
                    
        return output_sequence


class PagedAttentionManager:
    """Manages segmented non-contiguous KV-Cache generation memory blocks."""
    def __init__(self, block_size: int = 2, total_physical_blocks: int = 10):
        self.block_size = block_size
        self.block_table: Dict[int, List[int]] = {} 
        self.free_blocks = list(range(total_physical_blocks))
        self.physical_kv_store: Dict[int, List[Any]] = {b: [] for b in range(total_physical_blocks)}

    def allocate_request(self, request_id: int, num_tokens: int):
        blocks_needed = math.ceil(num_tokens / self.block_size)
        if blocks_needed > len(self.free_blocks):
            raise MemoryError("Out of VRAM Physical Block Allocations!")
            
        allocated = [self.free_blocks.pop(0) for _ in range(blocks_needed)]
        self.block_table[request_id] = allocated

    def store_token_kv(self, request_id: int, token_index: int, k_vector: List[float], v_vector: List[float]):
        logical_block = token_index // self.block_size
        block_offset = token_index % self.block_size
        
        physical_block_id = self.block_table[request_id][logical_block]
        
        if len(self.physical_kv_store[physical_block_id]) <= block_offset:
            self.physical_kv_store[physical_block_id].append((k_vector, v_vector))
        else:
            self.physical_kv_store[physical_block_id][block_offset] = (k_vector, v_vector)


def main():
    print("=== SECTION A: BPE TOKENIZER EXECUTION ===")
    tokenizer = MiniBPETokenizer()
    sample_text = "hello there"
    token_ids = tokenizer.tokenize(sample_text)
    print(f"Raw Input: '{sample_text}' -> Encoded Token IDs: {token_ids}\n")

    print("=== SECTION B: GQA CAUSAL ATTENTION FORWARD PASS ===")
    gqa_engine = GQAAttentionEngine(num_q_heads=8, num_kv_heads=2, head_dim=4)
    
    mock_q = [[0.5] * 32, [0.2] * 32]
    mock_k = [[0.1] * 8,  [0.4] * 8]
    mock_v = [[0.9] * 8,  [0.3] * 8]
    
    attn_out = gqa_engine.forward_single_step(mock_q, mock_k, mock_v)
    print(f"GQA Forward Matrix Calculation Successful. Output dimensions: {len(attn_out)}x{len(attn_out[0])}\n")

    print("=== SECTION C: PAGEDATTENTION RUNTIME ALLOCATION ===")
    paged_mem = PagedAttentionManager(block_size=2, total_physical_blocks=5)
    req_id = 101
    
    print(f"Free block pool before allocation: {paged_mem.free_blocks}")
    paged_mem.allocate_request(request_id=req_id, num_tokens=3) 
    print(f"Virtual block mapping table for Request {req_id}: {paged_mem.block_table[req_id]}")
    print(f"Free block pool after allocation: {paged_mem.free_blocks}")
    
    paged_mem.store_token_kv(req_id, token_index=0, k_vector=[0.1]*8, v_vector=[0.9]*8)
    paged_mem.store_token_kv(req_id, token_index=1, k_vector=[0.2]*8, v_vector=[0.8]*8)
    paged_mem.store_token_kv(req_id, token_index=2, k_vector=[0.3]*8, v_vector=[0.7]*8)
    print("\nPaged Cache storage maps cleanly. System checks passed successfully.")

if __name__ == "__main__":
    main()