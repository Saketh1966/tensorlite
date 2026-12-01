# Security Policy — TensorLite
Model checkpoints use `.npz` array archives loaded with `allow_pickle=False` to prevent arbitrary object deserialization (`pickle` RCE).
