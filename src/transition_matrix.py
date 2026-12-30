import numpy as np
from scipy import sparse
import math

# Dyadic Transition matrix
class TransitionMatrix:
    def __init__(self, data=[0]):
        # Convert input to a CSR sparse matrix
        if isinstance(data, sparse.spmatrix):
            sp_matrix = data.tocsr()
        else:
            sp_matrix = sparse.csr_matrix(data, dtype=float)
        
        # Validate dimensions are powers of 2
        self._check_dyadic_dim(sp_matrix.shape[0], "rows")
        self._check_dyadic_dim(sp_matrix.shape[1], "columns")
        
        self.matrix = sp_matrix

    def _check_dyadic_dim(self, n, dim_name):
        """Checks if n is a power of 2 using bitwise logic."""
        if n == 0 or (n & (n - 1) != 0):
            raise ValueError(f"Invalid dimension: {dim_name} ({n}) must be a power of 2.")

    @classmethod
    def from_bitstring(cls, bitstr):
        """Converts a bitstring to a sparse row vector."""
        n = len(bitstr)
        size = 2**n
        index = int(bitstr, 2)
        
        row, col, data = np.array([0]), np.array([index]), np.array([1.0])
        sp_matrix = sparse.csr_matrix((data, (row, col)), shape=(1, size))
        return cls(sp_matrix)

    def normalize(self):
        """Ensures row sums are 0 or 1."""
        row_sums = np.array(self.matrix.sum(axis=1)).flatten()
        
        # Safely calculate 1/row_sums only where row_sums is not 0
        inv_row_sums = np.divide(
            1.0, 
            row_sums, 
            out=np.zeros_like(row_sums), 
            where=row_sums != 0
        )
        
        m = sparse.diags(inv_row_sums)
        return TransitionMatrix(m @ self.matrix)

    def reverse(self):
        """Bayesian Inverse. Transposes the matrix and normalizes the result."""
        # Transpose then Normalize
        return TransitionMatrix(self.matrix.T).normalize()
    
    def measure(self):
        """
        Collapses a state vector (1x2^n matrix) into a single bitstring 
        based on the probabilities in the matrix.
        """
        # 1. Ensure it is a one-row matrix (state vector)
        if self.matrix.shape[0] != 1:
            raise ValueError(f"Measurement requires a state vector (1 row). "
                             f"Current matrix has {self.matrix.shape[0]} rows.")

        # 2. Extract probabilities and handle sparse format
        # We convert to a dense 1D array for np.random.choice
        probs = self.matrix.toarray().flatten()

        # 3. Handle floating point precision
        # np.random.choice requires probabilities to sum EXACTLY to 1.0
        total_prob = np.sum(probs)
        if total_prob == 0:
            raise ValueError("Cannot measure a zero vector (no possible outcomes).")
        
        # Re-normalize locally to fix tiny floating-point errors
        probs = probs / total_prob

        # 4. Pick an index based on the distribution
        indices = np.arange(len(probs))
        chosen_index = np.random.choice(indices, p=probs)

        # 5. Convert index back to bitstring
        num_bits = int(math.log2(self.matrix.shape[1]))
        return bin(chosen_index)[2:].zfill(num_bits)

    def __matmul__(self, other):
        """Dot Product (A @ B)"""
        return TransitionMatrix(self.matrix @ other.matrix)

    def __xor__(self, other):
        """Kronecker Product (A ^ B)"""
        return TransitionMatrix(sparse.kron(self.matrix, other.matrix))

    def __pow__(self, n):
        """Kronecker Power (A ** n)"""
        if not isinstance(n, int) or n < 1:
            raise ValueError("Power must be a positive integer.")
        res = self.matrix
        for _ in range(n - 1):
            res = sparse.kron(res, self.matrix)
        return TransitionMatrix(res)

    def __add__(self, other):
        """Matrix addition"""
        return TransitionMatrix(self.matrix + other.matrix)

    def __mul__(self, other):
        """Hadamard Product. Element-wise multiplication"""
        return TransitionMatrix(self.matrix.multiply(other.matrix))

    def toarray(self):
        return self.matrix.toarray()

    def __repr__(self):
        return f"TransitionMatrix({self.matrix.shape[0]}x{self.matrix.shape[1]})\n{self.toarray()}"
    
    def to_katex(self, precision=2, show_labels=False, show_dims=False, 
                     h_lines=[], v_lines=[], corner_label="", 
                     show_all=True, row_labels=None, col_labels=None, as_sum=False):
            from IPython.display import Latex
            import math
    
            # 1. Determine which rows and columns to display
            rows_n, cols_n = self.matrix.shape
            if show_all:
                active_rows = list(range(rows_n))
                active_cols = list(range(cols_n))
            else:
                coo = self.matrix.tocoo()
                active_rows = sorted(list(set(coo.row)))
                active_cols = sorted(list(set(coo.col)))
    
            if not active_rows or not active_cols:
                return Latex("$$ \\text{Empty Matrix} $$")

            # --- display as sum of bitstrings ---
            if as_sum:
                dense = self.matrix.toarray()
                row_bits = int(math.log2(rows_n))
                col_bits = int(math.log2(cols_n))
                terms = []

                for r in active_rows:
                    for c in active_cols:
                        val = dense[r, c]
                        if np.isclose(val, 0.0):
                            continue

                        # Gestion du coefficient
                        if np.isclose(val, 1.0):
                            coeff_str = ""
                        elif np.isclose(val, -1.0):
                            coeff_str = "-"
                        else:
                            coeff_str = f"{val:.{precision}g} "

                        # Bitstrings avec guillemets LaTeX
                        r_str = f"\\text{{``{bin(r)[2:].zfill(row_bits)}''}}"
                        c_str = f"\\text{{``{bin(c)[2:].zfill(col_bits)}''}}"

                        # Simplifications selon les dimensions
                        if rows_n == 1:
                            term = f"{coeff_str}{c_str}"
                        elif cols_n == 1:
                            term = f"{coeff_str}{r_str}^T"
                        else:
                            term = f"{coeff_str}{r_str}^T {c_str}"

                        terms.append(term)

                if not terms:
                    return Latex("$$ 0 $$")
                
                # Assemblage avec le signe '+'
                sum_tex = " + ".join(terms).replace("+ -", "- ")
                return Latex(f"$$ {sum_tex} $$")
        # ----------------------------------------------------------------------
    
            # 2. Label helper logic
            row_bits = int(math.log2(rows_n))
            col_bits = int(math.log2(cols_n))
            
            def get_label(idx, bits, custom_list):
                if custom_list and idx < len(custom_list):
                    return f"\\text{{{custom_list[idx]}}}"
                # Default to LaTeX curly quotes bitstring
                return f"\\text{{``{bin(idx)[2:].zfill(bits)}''}}"
    
            # 3. Build Column Alignment String (The Box)
            # r for labels, | border, c for data, | border
            align = "r" if show_labels else "" 
            align += "|"
            for i, c_idx in enumerate(active_cols):
                align += "c"
                # Draw internal vertical separator if specified
                if c_idx in v_lines and i < len(active_cols) - 1:
                    align += "|"
            align += "|"
            
            # 4. Build Table Header
            tex = f"\\begin{{array}}{{{align}}} "
            if show_labels:
                headers = [f"\\text{{{corner_label}}}"] 
                for c in active_cols:
                    col_label = "~" if cols_n == 1 else get_label(c, col_bits, col_labels)
                    headers.append(col_label)
                tex += " & ".join(headers) + " \\\\ "
    
            tex += " \\hline " # Top box border
    
            # 5. Build Rows
            dense = self.matrix.toarray()
            for i, r_idx in enumerate(active_rows):
                # Internal horizontal separator
                if r_idx in h_lines and i > 0:
                    tex += " \\hline "
                
                row_cells = []
                if show_labels:
                    row_label = "~" if rows_n == 1 else get_label(r_idx, row_bits, row_labels)
                    row_cells.append(row_label)
                
                tol = 10**(-precision)
                for c_idx in active_cols:
                    val = dense[r_idx, c_idx]
                    if np.isclose(val, 0.0, atol=tol): 
                        row_cells.append("0") 
                    elif np.isclose(val, 1.0, atol=tol): 
                        row_cells.append("1")
                    elif np.isclose(val, -1.0, atol=tol): 
                        row_cells.append("-1")
                    else: 
                        row_cells.append(f"{val:.{precision}g}")
                
                tex += " & ".join(row_cells) + " \\\\ "
    
            tex += " \\hline " # Bottom box border
            tex += "\\end{array}"
    
            # 6. Dimension Footer
            if show_dims:
                dim_str = f"({rows_n} \\times {cols_n})"
                tex = f"\\begin{{array}}{{r}} {tex} \\\\ \\scriptstyle {dim_str} \\end{{array}}"
    
            return Latex(f"$$ {tex} $$")
        
    def _repr_latex_(self):
        """Internal hook for Jupyter to render LaTeX automatically."""
        return self.to_katex().data

    @classmethod
    def from_qubit(cls, qubit):
        """
        Compiles a continuous complex qubit into an 8-channel TransitionMatrix
        using the Direct Pauli-Aligned Protobit Bus (Px (x) Py (x) Pz).
        
        Protobit 0 (MSB): Pauli X [ (1-x)/2, (1+x)/2 ]
        Protobit 1 (Mid): Pauli Y [ (1-y)/2, (1+y)/2 ]
        Protobit 2 (LSB): Pauli Z [ (1-z)/2, (1+z)/2 ]
        """
        if not isinstance(qubit, np.ndarray):
            qubit = np.array(qubit, dtype=complex)

        # Handle both column (2, 1) and row (1, 2) vectors
        if qubit.shape == (2, 1):
            c0, c1 = qubit[0, 0], qubit[1, 0]
        elif qubit.shape == (1, 2):
            c0, c1 = qubit[0, 0], qubit[0, 1]
        elif qubit.ndim == 1 and len(qubit) == 2:
            c0, c1 = qubit[0], qubit[1]
        else:
            raise ValueError(f"Invalid qubit shape: Expected 2 elements, received {qubit.shape}.")

        # 1. Normalize qubit
        norm_sq = np.abs(c0)**2 + np.abs(c1)**2
        if norm_sq <= 0:
            raise ValueError("Cannot compile a zero-norm qubit state.")
        c0, c1 = c0 / np.sqrt(norm_sq), c1 / np.sqrt(norm_sq)

        # 2. Extract Bloch coordinates: x, y, z in [-1, 1]
        # x = 2*Re(c0* . c1), y = 2*Im(c0* . c1), z = |c0|^2 - |c1|^2
        x = float(2.0 * np.real(np.conj(c0) * c1))
        y = float(2.0 * np.imag(np.conj(c0) * c1))
        z = float(np.abs(c0)**2 - np.abs(c1)**2)

        # Clamp against floating point precision noise
        x = np.clip(x, -1.0, 1.0)
        y = np.clip(y, -1.0, 1.0)
        z = np.clip(z, -1.0, 1.0)

        # 3. Form 1-bit marginal distributions: P_alpha = [(1 - r)/2, (1 + r)/2]
        p_x = np.array([(1.0 - x) / 2.0, (1.0 + x) / 2.0], dtype=float)  # Line 0 (MSB)
        p_y = np.array([(1.0 - y) / 2.0, (1.0 + y) / 2.0], dtype=float)  # Line 1 (Middle)
        p_z = np.array([(1.0 - z) / 2.0, (1.0 + z) / 2.0], dtype=float)  # Line 2 (LSB)

        # 4. Joint Kronecker Tensor Product: P = P_x (x) P_y (x) P_z
        # Bit order [b0, b1, b2] = [X, Y, Z]
        p_joint = np.kron(p_x, np.kron(p_y, p_z))

        return cls(sparse.csr_matrix(p_joint.reshape(1, 8)))
    
    def to_qubit(self):
        """
        Reconstructs the continuous complex qubit column vector from the 8-channel TransitionMatrix
        using the Pauli-aligned convention:
          - Protobit 0 (MSB): Pauli X
          - Protobit 1 (Mid): Pauli Y
          - Protobit 2 (LSB): Pauli Z
        """
        if self.matrix.shape != (1, 8):
            raise ValueError(f"Reconstruction requires an 8-channel state vector (1x8). Received {self.matrix.shape}.")

        p = self.matrix.toarray().flatten()

        # Reshape to a 2x2x2 cube indexed by [b0, b1, b2] = [X, Y, Z]
        cube = p.reshape((2, 2, 2))

        # Marginal along X: x = P(b0=1) - P(b0=0)
        prob_x0 = float(np.sum(cube[0, :, :]))
        prob_x1 = float(np.sum(cube[1, :, :]))
        x = prob_x1 - prob_x0

        # Marginal along Y: y = P(b1=1) - P(b1=0)
        prob_y0 = float(np.sum(cube[:, 0, :]))
        prob_y1 = float(np.sum(cube[:, 1, :]))
        y = prob_y1 - prob_y0

        # Marginal along Z: z = P(b2=1) - P(b2=0)
        prob_z0 = float(np.sum(cube[:, :, 0]))
        prob_z1 = float(np.sum(cube[:, :, 1]))
        z = prob_z1 - prob_z0

        # Clamp against numerical drift to ensure it stays on/inside the unit sphere
        norm_r = np.sqrt(x*x + y*y + z*z)
        if norm_r > 1.0:
            x, y, z = x / norm_r, y / norm_r, z / norm_r

        # Reconstruct complex amplitudes:
        # Since |0> has z = +1, |c0|^2 = (1 + z)/2
        # Since |1> has z = -1, |c1|^2 = (1 - z)/2
        mag0 = np.sqrt(max(0.0, (1.0 + z) / 2.0))
        mag1 = np.sqrt(max(0.0, (1.0 - z) / 2.0))
        
        # Azimuthal phase in X-Y plane
        phi = np.arctan2(y, x)

        c0 = complex(mag0, 0.0)
        c1 = complex(mag1 * np.cos(phi), mag1 * np.sin(phi))

        return np.array([[c0], [c1]])

    def measure_as_qubit(self, basis: str = 'Z'):
        """
        Samples a quantum measurement outcome ('0' or '1') along the chosen Pauli axis:
          - 'X': Read Protobit 0 (b0) -> Outcome '0' is |+> (b0=1), Outcome '1' is |-> (b0=0)
          - 'Y': Read Protobit 1 (b1) -> Outcome '0' is |+i> (b1=1), Outcome '1' is |-i> (b1=0)
          - 'Z': Read Protobit 2 (b2) -> Outcome '0' is |0> (b2=1), Outcome '1' is |1> (b2=0)
        """
        basis = basis.upper()
        if basis not in ('X', 'Y', 'Z'):
            raise ValueError(f"Invalid basis: '{basis}'. Must be 'X', 'Y', or 'Z'.")

        p = self.matrix.toarray().flatten()
        cube = p.reshape((2, 2, 2))

        # Outcome '0' corresponds to the positive eigenvalue along that axis (bit value 1 in our encoding)
        # Outcome '1' corresponds to the negative eigenvalue along that axis (bit value 0 in our encoding)
        if basis == 'X':
            prob_outcome_0 = float(np.sum(cube[1, :, :]))  # b0 = 1 (+X)
        elif basis == 'Y':
            prob_outcome_0 = float(np.sum(cube[:, 1, :]))  # b1 = 1 (+Y)
        elif basis == 'Z':
            prob_outcome_0 = float(np.sum(cube[:, :, 1]))  # b2 = 1 (+Z = |0>)

        prob_outcome_0 = np.clip(prob_outcome_0, 0.0, 1.0)
        prob_outcome_1 = 1.0 - prob_outcome_0

        return np.random.choice(['0', '1'], p=[prob_outcome_0, prob_outcome_1])

    @classmethod
    def from_quantum_gate(cls, U):
        """
        Universally compiles an arbitrary N-qubit unitary gate U (2^N x 2^N)
        into a strictly positive, stochastic TransitionMatrix (8^N x 8^N)
        using the Pauli-aligned convention:
          - Protobit 0 (MSB): Pauli X
          - Protobit 1 (Mid): Pauli Y
          - Protobit 2 (LSB): Pauli Z
        """
        import itertools
        U = np.array(U, dtype=complex)
        dim = U.shape[0]
        if U.shape != (dim, dim) or (dim & (dim - 1) != 0) or dim < 2:
            raise ValueError(f"U must be a square matrix of dimension 2^N. Received shape {U.shape}.")

        num_qubits = int(math.log2(dim))
        total_protobits = 3 * num_qubits
        matrix_size = 2**total_protobits  # 8^N

        # Canonical Pauli matrices in order: X, Y, Z
        I2 = np.eye(2, dtype=complex)
        s_x = np.array([[0, 1], [1, 0]], dtype=complex)
        s_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        s_z = np.array([[1, 0], [0, -1]], dtype=complex)
        paulis = [s_x, s_y, s_z]

        # Table of 8 sign coordinates for 1 qubit: [X, Y, Z]
        # Bit 0 -> -1.0, Bit 1 -> +1.0
        # Indices: b0 (MSB)=X, b1 (Mid)=Y, b2 (LSB)=Z
        signs_1q = np.zeros((8, 3), dtype=float)
        for idx in range(8):
            b0 = (idx >> 2) & 1  # X (MSB)
            b1 = (idx >> 1) & 1  # Y (Middle)
            b2 = (idx >> 0) & 1  # Z (LSB)
            signs_1q[idx] = [-1.0 if b0 == 0 else 1.0,
                             -1.0 if b1 == 0 else 1.0,
                             -1.0 if b2 == 0 else 1.0]

        # -------------------------------------------------------------
        # 1-Qubit Fast Analytical Path
        # -------------------------------------------------------------
        if num_qubits == 1:
            U_dag = U.conj().T
            R = np.zeros((3, 3), dtype=float)
            for i in range(3):
                for j in range(3):
                    val = 0.5 * np.trace(paulis[i] @ U @ paulis[j] @ U_dag)
                    R[i, j] = float(np.real(val))

            T = np.zeros((8, 8), dtype=float)
            for j in range(8):
                # Rotated Bloch coordinates
                w = R @ signs_1q[j]
                for k in range(8):
                    s_out = signs_1q[k]
                    px = (1.0 + s_out[0] * w[0]) / 2.0
                    py = (1.0 + s_out[1] * w[1]) / 2.0
                    pz = (1.0 + s_out[2] * w[2]) / 2.0
                    # Projection on non-negative probabilities
                    T[j, k] = max(0.0, px * py * pz)

            # Row normalization
            row_sums = T.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            T = T / row_sums
            return cls(sparse.csr_matrix(T))

        # -------------------------------------------------------------
        # N-Qubit General Liouville Path (N >= 2)
        # -------------------------------------------------------------
        signs_N = np.zeros((matrix_size, 3 * num_qubits), dtype=float)
        for idx in range(matrix_size):
            for q in range(num_qubits):
                shift = 3 * (num_qubits - 1 - q)
                sub_idx = (idx >> shift) & 7
                signs_N[idx, 3*q : 3*q + 3] = signs_1q[sub_idx]

        U_dag = U.conj().T
        T = np.zeros((matrix_size, matrix_size), dtype=float)

        for j in range(matrix_size):
            s_in = signs_N[j]
            rho_j = np.array([[1.0]], dtype=complex)
            for q in range(num_qubits):
                sx, sy, sz = s_in[3*q], s_in[3*q+1], s_in[3*q+2]
                rho_q = 0.5 * (I2 + sx * s_x + sy * s_y + sz * s_z)
                rho_j = np.kron(rho_j, rho_q)

            rho_evolved = U @ rho_j @ U_dag

            # Coordinates of output along each axis
            w_out = np.zeros(3 * num_qubits, dtype=float)
            for q in range(num_qubits):
                for axis_idx, sigma in enumerate(paulis):
                    op = np.array([[1.0]], dtype=complex)
                    for k in range(num_qubits):
                        op = np.kron(op, sigma if k == q else I2)
                    w_out[3*q + axis_idx] = float(np.real(np.trace(op @ rho_evolved)))

            for k in range(matrix_size):
                s_out = signs_N[k]
                prob = 1.0
                for d in range(3 * num_qubits):
                    prob *= (1.0 + s_out[d] * w_out[d]) / 2.0
                T[j, k] = max(0.0, prob)

        # Row normalization
        row_sums = T.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        T = T / row_sums
        return cls(sparse.csr_matrix(T))
    
    @classmethod
    def from_resonances(cls, resonances: list):
        """
        Builds a 2^M x 2^N TransitionMatrix from a list of CarbonMolecule resonance states.
        
        M: Number of input bonds (role == 'input')
        N: Number of output bonds (role == 'output')
        
        Each resonance adds +1 to the matrix cell corresponding to (input_index, output_index).
        The resulting matrix rows are normalized to sum to 1 (or 0 if unreachable).
        """
        if not resonances:
            raise ValueError("The resonance list cannot be empty.")

        ref_mol = resonances[0]

        # 1. Identify input and output bond indices
        input_indices = [i for i, b in enumerate(ref_mol.bonds) if b.role == "input"]
        output_indices = [i for i, b in enumerate(ref_mol.bonds) if b.role == "output"]

        M = len(input_indices)
        N = len(output_indices)

        num_rows = 2**M
        num_cols = 2**N

        # 2. Accumulate counts in a dense matrix initialized to zero
        counts = np.zeros((num_rows, num_cols), dtype=float)

        for res_mol in resonances:
            # Construct input bitstring (MSB to LSB)
            in_bits = "".join(
                "1" if res_mol.bonds[i].order == "double" else "0" 
                for i in input_indices
            )
            # Construct output bitstring
            out_bits = "".join(
                "1" if res_mol.bonds[i].order == "double" else "0" 
                for i in output_indices
            )

            # Convert bitstrings to integer coordinates
            r_idx = int(in_bits, 2) if in_bits else 0
            c_idx = int(out_bits, 2) if out_bits else 0

            counts[r_idx, c_idx] += 1.0

        # 3. Row normalization: each non-zero row sums to 1.0
        row_sums = counts.sum(axis=1)
        # Avoid division by zero for unreachable inputs
        inv_sums = np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=row_sums != 0)
        normalized_matrix = counts * inv_sums[:, np.newaxis]

        # 4. Return as a TransitionMatrix instance
        sp_mat = sparse.csr_matrix(normalized_matrix)
        return cls(sp_mat)


#
# Functions
#

def custom_swap(n, bit_i, bit_j):
    """
    Returns a 2^n x 2^n TransitionMatrix that swaps the values of bit_i and bit_j.
    
    Validation:
    - n, bit_i, bit_j must be integers.
    - n must be >= 1.
    - bit_i and bit_j must be in the range [0, n-1].
    """
    
    # 1. Validate Types
    if not all(isinstance(x, int) for x in [n, bit_i, bit_j]):
        raise TypeError(f"All parameters must be integers. Received: n={type(n)}, "
                        f"bit_i={type(bit_i)}, bit_j={type(bit_j)}")

    # 2. Validate n
    if n < 1:
        raise ValueError(f"The number of bits (n) must be at least 1. Received: {n}")

    # 3. Validate Bit Indices
    for label, idx in [("bit_i", bit_i), ("bit_j", bit_j)]:
        if not (0 <= idx < n):
            raise ValueError(f"Index {label} ({idx}) is out of range for a {n}-bit system. "
                             f"Indices must be between 0 and {n-1}.")

    # --- Logical Implementation ---

    if bit_i == bit_j:
        # Swapping a bit with itself is mathematically the Identity matrix
        return TransitionMatrix(sparse.eye(2**n))

    size = 2**n
    rows = np.arange(size)
    cols = np.zeros(size, dtype=int)

    # Shift logic: bit 0 is the leftmost (most significant)
    shift_i = n - 1 - bit_i
    shift_j = n - 1 - bit_j

    for k in range(size):
        # Extract the bit values at the two positions
        val_i = (k >> shift_i) & 1
        val_j = (k >> shift_j) & 1

        if val_i == val_j:
            # No change if bits are identical (both 0 or both 1)
            cols[k] = k
        else:
            # Flip both bits to perform the swap
            # XOR with (1 << pos) flips the bit at that position
            new_k = k ^ (1 << shift_i) ^ (1 << shift_j)
            cols[k] = new_k

    # Create the sparse permutation matrix
    data = np.ones(size)
    sp_matrix = sparse.csr_matrix((data, (rows, cols)), shape=(size, size))
    
    return TransitionMatrix(sp_matrix)

def permute(mapping):
    """
    Returns a 2^n x 2^n TransitionMatrix that rearranges bits according to the mapping.
    
    mapping: A list of length n where mapping[i] is the destination index for bit i.
    Example: n=3, mapping=[2, 0, 1] 
             Bit 0 -> Pos 2
             Bit 1 -> Pos 0
             Bit 2 -> Pos 1
    """

    n = len(mapping)
    
    # 1. Validation
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a non-zero positive integer.")
    
    if not isinstance(mapping, (list, tuple, np.ndarray)):
        raise TypeError("mapping must be a list or array-like.")
        
    # Check if mapping is a valid permutation (contains all indices from 0 to n-1)
    if sorted(mapping) != list(range(n)):
        raise ValueError("mapping must be a valid permutation of indices from 0 to n-1 (no duplicates/missing indices).")

    # 2. Logic (Pull mapping)
    size = 2**n
    rows = np.arange(size)
    cols = np.zeros(size, dtype=int)

    # out_shifts[i] is the shift to place bit at output position i
    # in_shifts[i] is the shift to extract bit from input position mapping[i]
    out_shifts = [n - 1 - i for i in range(n)]
    in_shifts = [n - 1 - mapping[i] for i in range(n)]

    for k in range(size):
        new_k = 0
        for i in range(n):
            # Extract the bit from source position mapping[i]
            bit_val = (k >> in_shifts[i]) & 1
            # Place it at destination position i
            new_k |= (bit_val << out_shifts[i])
        cols[k] = new_k

    # 3. Create Sparse Matrix
    data = np.ones(size)
    sp_matrix = sparse.csr_matrix((data, (rows, cols)), shape=(size, size))
    
    return TransitionMatrix(sp_matrix)

def random_qubit():
    """Generate a random normalized qubit state (left-to-right notation)."""
    # Generate two random complex numbers (real and imaginary parts)
    z0 = np.random.randn() + 1j * np.random.randn()
    z1 = np.random.randn() + 1j * np.random.randn()

    # Combine into a vector
    psi = np.array([[z0, z1]])

    # Normalize
    psi = psi / np.linalg.norm(psi)
    
    return psi

#
# Common Transition matrices definitions
#

# Molecular elements

zero_out = TransitionMatrix([
    [1, 0]
])

zero_in = zero_out.reverse()

one_out = TransitionMatrix([
    [0, 1]
])

one_in = one_out.reverse()

random = TransitionMatrix([
    [1/2, 1/2]
])

end = TransitionMatrix([
    [1],
    [1]
])

start = end.reverse()

identity = TransitionMatrix([
    [1, 0],
    [0, 1]
])

negate = TransitionMatrix([
    [0, 1],
    [1, 0]
])

fork = TransitionMatrix([
    [0, 1/2, 1/2, 0],
    [1, 0  , 0  , 0]
])

merge = fork.reverse()

swap = TransitionMatrix([
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1]
])

terminate = TransitionMatrix([
    [0],
    [1],
    [1],
    [0]
])

coupler_q = TransitionMatrix([
    [1, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 1]
])

contravariant = terminate.reverse()

close = TransitionMatrix([
    [1],
    [0],
    [0],
    [1]
])

open = close.reverse()

river = TransitionMatrix([
    [1/2, 0, 0, 1/2],
    [0  , 0, 1, 0],
    [0  , 1, 0, 0],
    [1  , 0, 0, 0]
])

bridge = TransitionMatrix([
    [1, 0  , 0  , 0],
    [0, 1/2, 1/2, 0],
    [0, 1/2, 1/2, 0],
    [0, 0  , 0  , 0]
])

converge = TransitionMatrix([
    [0], 
    [1],
    [1], 
    [0], 
    [1], 
    [0], 
    [0], 
    [0]
])

diverge = converge.reverse()

cut = TransitionMatrix([
    [1/2, 1/2],
    [1/2, 1/2]
])

join = TransitionMatrix([
    [1, 0],
    [0, 0],
    [0, 0],
    [0, 1]
])

split = join.reverse()


# Logic gates

not_q = TransitionMatrix([
    [0, 1],
    [1, 0]
])

and_q = TransitionMatrix([
    [1, 0],
    [1, 0],
    [1, 0],
    [0, 1]
])

nand_q = and_q @ not_q

or_q = TransitionMatrix([
    [1, 0],
    [0, 1],
    [0, 1],
    [0, 1]
])

nor_q = or_q @ not_q

xor_q = TransitionMatrix([
    [1, 0],
    [0, 1],
    [0, 1],
    [1, 0]
])

triple_xor_q = (xor_q ^ identity) @ xor_q

# This is the easy way to define XNOR
#xnor_q = xor_q @ not_q

# This is the hard way to define NXOR. We do it here only to prove that the molecule theory works
xnor_q = ((fork ^ fork) @ (identity ^ close ^ identity) @ merge).normalize()

# Reversed logic gates

not_rev_q = not_q

and_rev_q = and_q.reverse()
nand_rev_q = nand_q.reverse()

or_rev_q = or_q.reverse()
nor_rev_q = nor_q.reverse()

xor_rev_q = xor_q.reverse()
xnor_rev_q = xnor_q.reverse()


###
# Quaternions

i_multiply = (split ^ identity ^ split) @ (identity ^ triple_xor_q ^ negate)
j_multiply = (split ^ identity ^ identity) @ (negate ^ xor_q ^ identity)
k_multiply = (identity ^ identity ^ split) @ (negate ^ xor_q ^ negate)
neg_multiply = (identity ^ negate ^ identity)
i_ident_multiply = (identity ^ identity ^ split) @ (identity ^ xor_q ^ negate)


###
# Qubits

qubit_zero = TransitionMatrix.from_bitstring("000")  # [1 0]
qubit_zero_i = TransitionMatrix.from_bitstring("001")  # [i 0]
qubit_zero_neg = TransitionMatrix.from_bitstring("010")  # [-1 0]
qubit_zero_neg_i = TransitionMatrix.from_bitstring("011")  # [-i 0]

qubit_one = TransitionMatrix.from_bitstring("100")  # [0 1]
qubit_one_i = TransitionMatrix.from_bitstring("101")  # [0 i]
qubit_one_neg = TransitionMatrix.from_bitstring("110")  # [0 -1]
qubit_one_neg_i = TransitionMatrix.from_bitstring("111")  # [0 -i]

 
x_proto = (negate ^ identity ^ identity)
y_proto = (split ^ split ^ identity) @ (identity ^ swap ^ identity ^ identity) @ (negate ^ negate ^ triple_xor_q)
z_proto = (split ^ identity ^ identity) @ (identity ^ swap ^ identity) @ (identity ^ identity ^ xor_q)
s_proto = (split ^ split ^ identity) @ (identity ^ swap ^ identity ^ identity) @ \
    (split ^ identity ^ and_q ^ identity) @ (identity ^ xor_q ^ xor_q)

hadamard_proto = (identity**3) @ (random ^ identity**3) @ (split ^ identity**3) @ (identity ^ and_q ^ identity**2) @ \
    (identity ^ swap ^ identity) @ (identity ^ identity ^ xor_q)

t_proto = (identity**3) @ (split ^ random ^ identity ^ identity) @ (identity ^ and_q ^ identity ^ identity) @ \
    (identity ^ split ^ split ^ identity) @ (identity ^ identity ^ xor_q ^ identity ^ identity) @ \
    (identity ^ swap ^ identity ^ identity) @ (identity ^ identity ^ and_q ^ identity) @ (identity ^ identity ^ xor_q)

swap_proto = permute([3,4,5,0,1,2])

cnot_proto = (split ^ identity**5) @ permute([0,2,3,4,1,5,6]) @ (identity**3 ^ xor_q ^ identity**2)

cz_proto = (split ^ identity**2 ^ split ^ identity**2) @ permute([0,2,3,4,6,1,5,7]) @ \
    (identity**5 ^ and_q ^ identity) @ (identity**5 ^ xor_q)

ccnot_proto = (split ^ identity**2 ^ split ^ identity**5) @ permute([0,2,3,4,6,7,5,1,8,9,10]) @ \
    (identity**6 ^ and_q ^ identity**3) @ (identity**6 ^ xor_q ^ identity**2)

toffoli_proto = ccnot_proto

#phase_pi_div_4 = t_proto
phase_pi_div_2 = s_proto
phase_pi = z_proto
phase_3pi_div_2 = phase_pi_div_2 @ phase_pi

rotate_x_pi = (negate ^ identity ^ negate) @ (identity ^ identity ^ split) @ (identity ^ xor_q ^ identity) 
rotate_y_pi = (identity**3) @ (split ^ identity ^ identity) @ (negate ^ xor_q ^ identity)
rotate_z_pi = (identity ^ identity ^ negate) @ (split ^ identity ^ split) @ (identity ^ xor_q ^ identity ^ identity) @ (identity ^ xor_q ^ identity)

rotate_x_pi_div_2 = (identity**3 + rotate_x_pi).normalize()