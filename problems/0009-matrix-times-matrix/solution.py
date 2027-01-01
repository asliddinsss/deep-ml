import torch

def matrixmul(a, b) -> torch.Tensor:
    """
    Multiply two matrices using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a 2D tensor of shape (m, n) or a scalar tensor -1 if dimensions mismatch.
    """
    A = torch.as_tensor(a)
    B = torch.as_tensor(b)
    if A.dim() != 2 or B.dim() != 2 or A.shape[1] != B.shape[0]:
        return torch.tensor(-1)
    return torch.matmul(A, B)
