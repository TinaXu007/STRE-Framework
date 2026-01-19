"""
Memory-Efficient Data Generation Script
Uses chunked processing to handle large datasets like 'eye'.
"""

import os
import gc
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path
from enum import Enum
from tqdm import tqdm

print("Loading memory-efficient data generation script...")


class DATASET(Enum):
    hair = 'hair'
    lactose = 'lactose'
    eye = 'eye'


epsilon_bases = {
    DATASET.lactose: 9091,
    DATASET.hair: 9389,
    DATASET.eye: 28396
}

effective_epsilon_range = [0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100]


def load_target_data(dataset):
    file_path = f'data/cleansed/{dataset.value}/data.csv'
    return pd.read_csv(file_path, index_col=0).values.astype(np.int32)


def load_reference_data(dataset):
    file_path = f'data/cleansed/{dataset.value}/reference.csv'
    return pd.read_csv(file_path, index_col=0).values.astype(np.int32)


def save_shared_data(data, dataset, epsilon, index=0, method='proposed'):
    output_path = f'data/{method}/{dataset.value}/'
    Path(output_path).mkdir(parents=True, exist_ok=True)
    np.save(Path(output_path, f'{epsilon:.4f}_{index}.npy'), data)


def encode_vectorized(matrix):
    n, m = matrix.shape
    encoded = np.zeros((n, m * 2), dtype=np.int32)
    encoded[:, 0::2] = (matrix == 2).astype(np.int32)
    encoded[:, 1::2] = (matrix >= 1).astype(np.int32)
    return encoded


def decode_vectorized(matrix):
    return (matrix[:, 0::2] + matrix[:, 1::2]).astype(np.int32)


def get_mafs(encoded_matrix):
    n, p = encoded_matrix.shape
    return np.sum(encoded_matrix.reshape(n, p//2, 2), axis=(0, 2)) / (n * 2)


def transport_vectorized(noisy_encoded_matrix, target_mafs):
    noisy_mafs = get_mafs(noisy_encoded_matrix)
    n_samples = noisy_encoded_matrix.shape[0]
    points_to_flip = ((noisy_mafs - target_mafs) * n_samples * 2).astype(np.int32)
    result = noisy_encoded_matrix.copy()

    for j in range(len(noisy_mafs)):
        if points_to_flip[j] == 0:
            continue
        snp_values = result[:, 2*j:2*j+2].flatten()
        value_flipped = 1 if points_to_flip[j] > 0 else 0
        indices = np.where(snp_values == value_flipped)[0]
        flip_count = abs(points_to_flip[j])
        if len(indices) < flip_count:
            continue
        chosen = np.random.choice(indices, flip_count, replace=False)
        snp_values[chosen] = 1 - value_flipped
        result[:, 2*j:2*j+2] = snp_values.reshape(-1, 2)
    return result


def xor_mechanism_memory_efficient(matrix, epsilon, reference_matrix, chunk_size=5000):
    """
    Memory-efficient XOR mechanism that processes in chunks.
    Computes B_probs without forming the full covariance matrices.
    """
    eps = np.finfo(np.float32).eps

    matrix = np.asarray(matrix, dtype=np.float32)
    nrows, ncols = matrix.shape
    sens = ncols

    A = np.asarray(reference_matrix, dtype=np.float32)
    A_nrows, A_ncols = A.shape

    # Compute column statistics (these are small - just vectors)
    M_1 = A.sum(axis=0)  # Column sums, shape (A_ncols,)
    M_0 = A_nrows - M_1

    # For diagonal of theta_tilde
    diag_theta_tilde = np.log((M_1 + eps) / (M_0 + eps))

    # For off-diagonal, we need M_11, M_00, M_01, M_10
    # M_11[i,j] = sum_k A[k,i] * A[k,j] = (A.T @ A)[i,j]
    # M_01[i,j] = sum_k (1-A[k,i]) * A[k,j] = M_1[j] - M_11[i,j]
    # M_10[i,j] = sum_k A[k,i] * (1-A[k,j]) = M_1[i] - M_11[i,j]
    # M_00[i,j] = A_nrows - M_01[i,j] - M_10[i,j] - M_11[i,j]

    # We need to compute for B_probs:
    # theta_tilde[i,j] = log((M_11*M_00 + eps) / (M_10*M_01 + eps))
    # theta = (epsilon / (sens * f_theta)) * theta_tilde
    # off_diagonal sums and diagonal

    # Compute f_theta (Frobenius norm) by processing in chunks
    print("    Computing theta parameters in chunks...")

    f_theta_sq = 0.0  # Sum of squares

    # Process in chunks to compute f_theta and accumulate sums
    diag_theta = np.zeros(ncols, dtype=np.float32)
    off_diag_pos_sum = np.zeros(ncols, dtype=np.float32)  # Sum of positive off-diagonals per row
    off_diag_neg_sum = np.zeros(ncols, dtype=np.float32)  # Sum of negative off-diagonals per row

    n_chunks = (ncols + chunk_size - 1) // chunk_size

    for chunk_i in range(n_chunks):
        i_start = chunk_i * chunk_size
        i_end = min((chunk_i + 1) * chunk_size, ncols)

        # Compute M_11 chunk: A[:, i_start:i_end].T @ A
        # This gives M_11[i_start:i_end, :]
        A_chunk_i = A[:, i_start:i_end]  # Shape: (A_nrows, chunk_size_i)
        M_11_chunk = A_chunk_i.T @ A  # Shape: (chunk_size_i, ncols)

        M_1_chunk_i = M_1[i_start:i_end]  # Shape: (chunk_size_i,)

        # Compute theta_tilde for this chunk of rows
        for local_i, global_i in enumerate(range(i_start, i_end)):
            M_11_row = M_11_chunk[local_i]  # Shape: (ncols,)

            # M_01[i,j] = M_1[j] - M_11[i,j]
            M_01_row = M_1 - M_11_row
            # M_10[i,j] = M_1[i] - M_11[i,j]
            M_10_row = M_1_chunk_i[local_i] - M_11_row
            # M_00[i,j] = A_nrows - M_01 - M_10 - M_11
            M_00_row = A_nrows - M_01_row - M_10_row - M_11_row

            # theta_tilde[i,j] = log((M_11*M_00 + eps) / (M_10*M_01 + eps))
            theta_tilde_row = np.log((M_11_row * M_00_row + eps) / (M_10_row * M_01_row + eps))

            # Set diagonal
            theta_tilde_row[global_i] = diag_theta_tilde[global_i]

            # Accumulate for Frobenius norm
            f_theta_sq += np.sum(theta_tilde_row ** 2)

        # Clean up
        del A_chunk_i, M_11_chunk
        gc.collect()

    f_theta = np.sqrt(f_theta_sq)
    scale = epsilon / (sens * f_theta)

    print(f"    f_theta={f_theta:.4f}, scale={scale:.6f}")

    # Now compute B_probs by processing chunks again
    print("    Computing B_probs...")

    # We need: off_diagonal sums (positive and negative) and diagonal of theta
    # theta[i,j] = scale * theta_tilde[i,j]
    # B_probs[i] depends on row i of theta

    B_probs = np.zeros(ncols, dtype=np.float32)

    for chunk_i in tqdm(range(n_chunks), desc="    Chunks", leave=False):
        i_start = chunk_i * chunk_size
        i_end = min((chunk_i + 1) * chunk_size, ncols)

        A_chunk_i = A[:, i_start:i_end]
        M_11_chunk = A_chunk_i.T @ A

        M_1_chunk_i = M_1[i_start:i_end]

        for local_i, global_i in enumerate(range(i_start, i_end)):
            M_11_row = M_11_chunk[local_i]
            M_01_row = M_1 - M_11_row
            M_10_row = M_1_chunk_i[local_i] - M_11_row
            M_00_row = A_nrows - M_01_row - M_10_row - M_11_row

            theta_tilde_row = np.log((M_11_row * M_00_row + eps) / (M_10_row * M_01_row + eps))
            theta_tilde_row[global_i] = diag_theta_tilde[global_i]

            theta_row = scale * theta_tilde_row
            diag_val = theta_row[global_i]

            # Off-diagonal elements (exclude diagonal)
            theta_row[global_i] = 0
            off_diag = theta_row

            pos_sum = np.sum(off_diag[off_diag > 0])
            neg_sum = np.sum(off_diag[off_diag < 0])

            min_val = 2 * neg_sum + diag_val
            max_val = 2 * pos_sum + diag_val
            coeff = np.exp(min_val) - 1
            bound = min_val if coeff < 0 else max_val
            B_probs[global_i] = (1 + coeff / (1 + np.exp(bound))) / 2

        del A_chunk_i, M_11_chunk
        gc.collect()

    # Generate XOR matrix
    print("    Generating XOR matrix...")
    B = np.random.binomial(n=1, p=B_probs, size=(nrows, ncols)).astype(np.int32)
    xor_matrix = np.logical_xor(matrix.astype(np.int32), B).astype(np.int32)

    return xor_matrix


def generate_ldp_dataset(matrix, epsilon):
    nrows, ncols = matrix.shape
    # p = probability to KEEP original value (high epsilon = high p = keep more)
    p = np.exp(epsilon / ncols) / (np.exp(epsilon / ncols) + 2)
    perturbed_matrix = matrix.copy()
    # Use 1-p for flipping: high epsilon -> low flip rate -> keep original
    flip_mask = np.random.binomial(1, 1-p, size=matrix.shape).astype(bool)
    random_values = np.random.choice([0, 1, 2], size=matrix.shape).astype(np.int32)
    perturbed_matrix[flip_mask] = random_values[flip_mask]
    return perturbed_matrix


def main():
    print("=" * 60)
    print("Memory-Efficient Data Generation Script")
    print("=" * 60)

    copies = 10
    expected_per_dataset = len(effective_epsilon_range) * copies

    # Check existing files
    print("\nChecking existing files...")
    for method in ['proposed', 'ldp']:
        for dataset in [DATASET.lactose, DATASET.hair, DATASET.eye]:
            path = f'data/{method}/{dataset.value}'
            count = len([f for f in os.listdir(path) if f.endswith('.npy')]) if os.path.exists(path) else 0
            print(f"  {method}/{dataset.value}: {count}/90")

    # Generate EYE proposed datasets (the problematic one)
    print("\n" + "=" * 60)
    print("Generating EYE proposed datasets (memory-efficient)")
    print("=" * 60)

    dataset = DATASET.eye
    epsilon_base = epsilon_bases[dataset]

    print(f"\nLoading eye dataset...")
    data = load_target_data(dataset)
    reference = load_reference_data(dataset)
    print(f"  Data shape: {data.shape}")
    print(f"  Reference shape: {reference.shape}")

    encoded_data = encode_vectorized(data)
    encoded_ref = encode_vectorized(reference)
    target_mafs = get_mafs(encoded_data)

    print(f"  Encoded shape: {encoded_data.shape}")

    for effective_epsilon in effective_epsilon_range:
        total_epsilon = effective_epsilon * epsilon_base
        print(f"\nEpsilon: {effective_epsilon} (total: {total_epsilon})")

        for index in range(copies):
            output_file = f'data/proposed/{dataset.value}/{total_epsilon:.4f}_{index}.npy'
            if os.path.exists(output_file):
                print(f"  Copy {index}: exists, skipping")
                continue

            print(f"  Copy {index}: generating...")

            xor_binary_matrix = xor_mechanism_memory_efficient(
                encoded_data, total_epsilon, encoded_ref, chunk_size=3000
            )
            shared_data = decode_vectorized(transport_vectorized(xor_binary_matrix, target_mafs))
            save_shared_data(shared_data, dataset, total_epsilon, index=index, method='proposed')

            print(f"  Copy {index}: saved")
            gc.collect()

    # Generate LDP datasets (all three - these are fast and memory-light)
    print("\n" + "=" * 60)
    print("Generating LDP datasets (all)")
    print("=" * 60)

    for dataset in [DATASET.lactose, DATASET.hair, DATASET.eye]:
        print(f"\nDataset: {dataset.value}")
        data = load_target_data(dataset)
        encoded_data = encode_vectorized(data)
        target_mafs = get_mafs(encoded_data)
        epsilon_base = epsilon_bases[dataset]

        for effective_epsilon in tqdm(effective_epsilon_range, desc=f"  {dataset.value}"):
            total_epsilon = effective_epsilon * epsilon_base

            for index in range(copies):
                output_file = f'data/ldp/{dataset.value}/{total_epsilon:.4f}_{index}.npy'
                if os.path.exists(output_file):
                    continue

                perturbed = generate_ldp_dataset(data, total_epsilon)
                binary = encode_vectorized(perturbed)
                # LDP does NOT use transport/MAF adjustment (per paper Section 6.3)
                shared = decode_vectorized(binary)
                save_shared_data(shared, dataset, total_epsilon, index=index, method='ldp')

    # Verification
    print("\n" + "=" * 60)
    print("Verification")
    print("=" * 60)

    total = 0
    for method in ['proposed', 'ldp']:
        for dataset in [DATASET.lactose, DATASET.hair, DATASET.eye]:
            path = f'data/{method}/{dataset.value}'
            count = len([f for f in os.listdir(path) if f.endswith('.npy')]) if os.path.exists(path) else 0
            total += count
            status = "[OK]" if count >= 90 else f"[{count}/90]"
            print(f"  {method}/{dataset.value}: {count} files {status}")

    print(f"\nTotal: {total}/540 files")
    print("\nDone!")


if __name__ == '__main__':
    main()
