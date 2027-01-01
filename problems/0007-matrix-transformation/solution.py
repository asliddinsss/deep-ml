import numpy as np

def transform_matrix(A: list[list[int|float]], T: list[list[int|float]], S: list[list[int|float]]) -> list[list[int|float]]:
    A = np.asarray(A, dtype=float)
    T = np.asarray(T, dtype=float)
    S = np.asarray(S, dtype=float)

    # Step 1: check that T and S are invertible (determinant not zero)
    if np.isclose(np.linalg.det(T), 0) or np.isclose(np.linalg.det(S), 0):
        return -1

    # Step 2: compute T⁻¹ · (A · S)
    # np.linalg.solve(T, X) gives T⁻¹X without computing the inverse explicitly
    transformed_matrix = np.linalg.solve(T, A @ S)
    return transformed_matrix