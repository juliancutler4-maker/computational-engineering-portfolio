"""
FEA Structural Solver — 2D Plane Stress with CST Elements
==========================================================
Implements the direct stiffness method for linear elastic analysis.

Author: Portfolio Project
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from dataclasses import dataclass
from typing import Optional


@dataclass
class Material:
    """Isotropic linear elastic material properties."""
    E: float          # Young's modulus [Pa]
    nu: float         # Poisson's ratio [-]
    thickness: float  # Element thickness [m]

    @property
    def D(self) -> np.ndarray:
        """Plane stress constitutive matrix [3x3]."""
        E, nu = self.E, self.nu
        factor = E / (1 - nu**2)
        return factor * np.array([
            [1,    nu,         0       ],
            [nu,   1,          0       ],
            [0,    0,  (1 - nu) / 2   ],
        ])


@dataclass
class Mesh:
    """2D triangular mesh (CST elements)."""
    nodes: np.ndarray       # [N, 2] — (x, y) coordinates
    elements: np.ndarray    # [E, 3] — node indices per element


@dataclass
class BoundaryConditions:
    """Prescribed DOFs and nodal forces."""
    fixed_dofs: np.ndarray   # Indices of constrained DOFs
    forces: np.ndarray       # Global force vector [2N]


class FEASolver:
    """
    2D plane stress FEA solver using Constant Strain Triangle (CST) elements.

    Example
    -------
    >>> mesh = generate_mesh(1.0, 0.5, 20, 10)
    >>> mat = Material(E=200e9, nu=0.3, thickness=0.01)
    >>> bc = apply_cantilever_bc(mesh, force=50_000)
    >>> solver = FEASolver(mesh, mat, bc)
    >>> u, stress = solver.solve()
    """

    def __init__(self, mesh: Mesh, material: Material, bc: BoundaryConditions):
        self.mesh = mesh
        self.material = material
        self.bc = bc
        self.n_nodes = len(mesh.nodes)
        self.n_dofs = 2 * self.n_nodes

    def _element_stiffness(self, elem_nodes: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Compute element stiffness matrix k_e = t * A * B^T D B.

        Parameters
        ----------
        elem_nodes : array of shape (3,) — node indices

        Returns
        -------
        k_e : (6, 6) element stiffness matrix
        area : element area
        """
        coords = self.mesh.nodes[elem_nodes]  # (3, 2)
        x1, y1 = coords[0]
        x2, y2 = coords[1]
        x3, y3 = coords[2]

        # Area of the triangle
        area = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if area < 1e-15:
            raise ValueError(f"Degenerate element with nodes {elem_nodes}")

        # Shape function derivatives (constant for CST)
        b1 = (y2 - y3) / (2 * area)
        b2 = (y3 - y1) / (2 * area)
        b3 = (y1 - y2) / (2 * area)
        c1 = (x3 - x2) / (2 * area)
        c2 = (x1 - x3) / (2 * area)
        c3 = (x2 - x1) / (2 * area)

        # Strain-displacement matrix B [3x6]
        B = np.array([
            [b1,  0,  b2,  0,  b3,  0 ],
            [0,  c1,   0, c2,   0, c3 ],
            [c1, b1,  c2, b2,  c3, b3 ],
        ])

        D = self.material.D
        t = self.material.thickness
        k_e = t * area * (B.T @ D @ B)
        return k_e, area, B

    def _assemble_global_stiffness(self) -> csr_matrix:
        """Assemble global stiffness matrix via direct stiffness method."""
        K = lil_matrix((self.n_dofs, self.n_dofs))

        for elem in self.mesh.elements:
            k_e, _, _ = self._element_stiffness(elem)
            # DOF mapping: node i → dofs [2i, 2i+1]
            dofs = np.array([2 * elem[0], 2 * elem[0] + 1,
                             2 * elem[1], 2 * elem[1] + 1,
                             2 * elem[2], 2 * elem[2] + 1])
            for i, gi in enumerate(dofs):
                for j, gj in enumerate(dofs):
                    K[gi, gj] += k_e[i, j]

        return K.tocsr()

    def solve(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Solve the FEA system [K]{u} = {F}.

        Returns
        -------
        u      : nodal displacement vector [2N]
        stress : von Mises stress per element [E]
        """
        K = self._assemble_global_stiffness()
        F = self.bc.forces.copy()

        # Apply boundary conditions (penalty / elimination method)
        free_dofs = np.setdiff1d(np.arange(self.n_dofs), self.bc.fixed_dofs)
        K_free = K[np.ix_(free_dofs, free_dofs)]
        F_free = F[free_dofs]

        # Solve reduced system
        u_free = spsolve(K_free, F_free)
        u = np.zeros(self.n_dofs)
        u[free_dofs] = u_free

        # Recover stresses
        stress = self._compute_stress(u)
        return u, stress

    def _compute_stress(self, u: np.ndarray) -> np.ndarray:
        """
        Compute von Mises stress for each element.

        Parameters
        ----------
        u : global displacement vector [2N]

        Returns
        -------
        von_mises : array of shape (n_elements,)
        """
        D = self.material.D
        von_mises = np.zeros(len(self.mesh.elements))

        for idx, elem in enumerate(self.mesh.elements):
            _, _, B = self._element_stiffness(elem)
            dofs = np.array([2 * elem[0], 2 * elem[0] + 1,
                             2 * elem[1], 2 * elem[1] + 1,
                             2 * elem[2], 2 * elem[2] + 1])
            u_e = u[dofs]
            eps = B @ u_e           # strain vector [exx, eyy, gxy]
            sig = D @ eps           # stress vector [sxx, syy, txy]

            sxx, syy, txy = sig
            von_mises[idx] = np.sqrt(
                sxx**2 - sxx * syy + syy**2 + 3 * txy**2
            )

        return von_mises
