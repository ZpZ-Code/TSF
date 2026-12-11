# Import shim: upstream layers import LSHSelfAttention at module load, but DLinear never uses it.
# Any actual use raises, so this cannot silently change results.
class LSHSelfAttention:
    def __init__(self, *a, **k):
        raise RuntimeError("reformer_pytorch shim: Reformer is not installed/used in this project")
