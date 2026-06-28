"""
Mesh Generation for 2D FEA
===========================
Generates structured triangular meshes (CST) for rectangular domains.
"""

from __future__ import annotations
import numpy as np
from solver import Mesh, BoundaryConditions


def generate_mesh(width: float, height: float, nx: int, ny: int) -> Mesh:
    """
    Generate a structured rectangular mesh of CST triangles.

    Each quad cell is split into 2 triangles:
        3---2
        |  /|
        | / |
        |/  |
        0---1

    Parameters
    ----------
    width, height : domain dimensions [m]
    nx, ny        : number of elements in x and y directions

    Returns
    -------
    Mesh with (nx+1)*(ny+1) nodes and 2*nx*ny elements
    """
    x = np.linspace(0, width, nx + 1)
    y = np.linspace(0, height, ny + 1)
    xx, yy = np.meshgrid(x, y)
    nodes = np.column_stack([xx.ravel(), yy.ravel()])  # (N, 2)

    node_id = lambda i, j: j * (nx + 1) + i  # row-major index

    elements = []
    for j in range(ny):
        for i in range(nx):
            n0 = node_id(i,   j  )
            n1 = node_id(i+1, j  )
            n2 = node_id(i+1, j+1)
            n3 = node_id(i,   j+1)
            elements.append([n0, n1, n2])   # lower-right triangle
            elements.append([n0, n2, n3])   # upper-left triangle

    return Mesh(nodes=nodes, elements=np.array(elements))


def apply_cantilever_bc(mesh: Mesh, force: float) -> BoundaryConditions:
    """
    Cantilever beam boundary conditions:
      - Left edge (x ≈ 0): fully clamped (u_x = u_y = 0)
      - Right edge: distributed shear load (F_y)

    Parameters
    ----------
    mesh  : Mesh object
    force : total applied force [N] (positive = upward)

    Returns
    -------
    BoundaryConditions
    """
    nodes = mesh.nodes
    n_dofs = 2 * len(nodes)
    F = np.zeros(n_dofs)

    # Fixed DOFs: nodes on left edge (x ≈ 0)
    left_nodes = np.where(np.isclose(nodes[:, 0], 0.0))[0]
    fixed_dofs = np.array([[2 * n, 2 * n + 1] for n in left_nodes]).ravel()

    # Load: distribute force over right edge nodes
    right_nodes = np.where(np.isclose(nodes[:, 0], nodes[:, 0].max()))[0]
    f_per_node = force / len(right_nodes)
    for n in right_nodes:
        F[2 * n + 1] = f_per_node   # y-direction load

    return BoundaryConditions(fixed_dofs=fixed_dofs, forces=F)
