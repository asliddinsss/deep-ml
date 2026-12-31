import numpy as np
def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
    
    eigenvalues = np.linalg.eigvals(np.asarray(matrix, dtype=float))
    return np.sort(eigenvalues)[::-1].tolist()
    #return eigenvalues