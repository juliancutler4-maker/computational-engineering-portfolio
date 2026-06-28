"""
Tests for the FEA Structural Solver
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'projects', '01_fea_structural_analysis'))

import numpy as np
import pytest

from solver import FEASolver, Material
from mesh import generate_mesh, apply_cantilever_bc


# ─── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def steel():
    return Material(E=200e9, nu=0.3, thickness=0.01)

@pytest.fixture
def small_mesh():
    return generate_mesh(width=1.0, height=0.5, nx=5, ny=3)

@pytest.fixture
def simple_bc(small_mesh):
    return apply_cantilever_bc(small_mesh, force=10_000)


# ─── Mesh Tests ──────────────────────────────────────────────────────────────

class TestMesh:
    def test_node_count(self):
        mesh = generate_mesh(1.0, 0.5, 10, 5)
        assert len(mesh.nodes) == 11 * 6   # (nx+1)*(ny+1)

    def test_element_count(self):
        mesh = generate_mesh(1.0, 0.5, 10, 5)
        assert len(mesh.elements) == 2 * 10 * 5   # 2 triangles per quad cell

    def test_node_coordinates_in_range(self):
        mesh = generate_mesh(2.0, 1.0, 8, 4)
        assert mesh.nodes[:, 0].min() >= 0.0
        assert mesh.nodes[:, 0].max() <= 2.0
        assert mesh.nodes[:, 1].min() >= 0.0
        assert mesh.nodes[:, 1].max() <= 1.0

    def test_elements_reference_valid_nodes(self):
        mesh = generate_mesh(1.0, 0.5, 5, 3)
        n = len(mesh.nodes)
        assert mesh.elements.min() >= 0
        assert mesh.elements.max() < n


# ─── Boundary Conditions Tests ───────────────────────────────────────────────

class TestBoundaryConditions:
    def test_fixed_dofs_on_left_edge(self, small_mesh):
        bc = apply_cantilever_bc(small_mesh, force=1000)
        left_nodes = np.where(np.isclose(small_mesh.nodes[:, 0], 0.0))[0]
        expected_dofs = set()
        for n in left_nodes:
            expected_dofs.update([2*n, 2*n+1])
        assert expected_dofs.issubset(set(bc.fixed_dofs.tolist()))

    def test_total_force_balanced(self, small_mesh):
        force = 50_000
        bc = apply_cantilever_bc(small_mesh, force=force)
        assert pytest.approx(bc.forces.sum(), rel=1e-8) == force

    def test_force_in_y_direction_only(self, small_mesh):
        bc = apply_cantilever_bc(small_mesh, force=1000)
        # x-DOFs (even indices) of right-edge nodes should be zero
        right_nodes = np.where(np.isclose(small_mesh.nodes[:, 0], 1.0))[0]
        for n in right_nodes:
            assert bc.forces[2*n] == pytest.approx(0.0)


# ─── Solver Tests ────────────────────────────────────────────────────────────

class TestFEASolver:
    def test_displacement_shape(self, small_mesh, steel, simple_bc):
        solver = FEASolver(small_mesh, steel, simple_bc)
        u, s = solver.solve()
        assert u.shape == (2 * len(small_mesh.nodes),)
        assert s.shape == (len(small_mesh.elements),)

    def test_fixed_dofs_zero(self, small_mesh, steel, simple_bc):
        solver = FEASolver(small_mesh, steel, simple_bc)
        u, _ = solver.solve()
        for dof in simple_bc.fixed_dofs:
            assert u[dof] == pytest.approx(0.0, abs=1e-10)

    def test_deflection_sign(self, small_mesh, steel, simple_bc):
        """Tip deflection should be in the direction of the applied force (+y)."""
        solver = FEASolver(small_mesh, steel, simple_bc)
        u, _ = solver.solve()
        right_nodes = np.where(np.isclose(small_mesh.nodes[:, 0], 1.0))[0]
        u_y_tip = u[2 * right_nodes[0] + 1]
        assert u_y_tip > 0

    def test_stress_non_negative(self, small_mesh, steel, simple_bc):
        """von Mises stress must be non-negative everywhere."""
        solver = FEASolver(small_mesh, steel, simple_bc)
        _, von_mises = solver.solve()
        assert np.all(von_mises >= 0)

    def test_stiffer_material_less_deflection(self, small_mesh, simple_bc):
        """Higher Young's modulus → smaller displacements."""
        mat_soft = Material(E=70e9, nu=0.3, thickness=0.01)
        mat_hard = Material(E=200e9, nu=0.3, thickness=0.01)

        u_soft, _ = FEASolver(small_mesh, mat_soft, simple_bc).solve()
        u_hard, _ = FEASolver(small_mesh, mat_hard, simple_bc).solve()

        assert np.max(np.abs(u_soft)) > np.max(np.abs(u_hard))

    def test_euler_bernoulli_approximation(self):
        """
        Compare FEA tip deflection against Euler-Bernoulli beam theory:
            δ = F * L³ / (3 * E * I)

        For a coarse mesh, expect agreement within ~10%.
        """
        L, H = 1.0, 0.1
        E, nu, t = 200e9, 0.3, 0.05
        F = 10_000

        mesh = generate_mesh(L, H, 30, 6)
        mat  = Material(E=E, nu=nu, thickness=t)
        bc   = apply_cantilever_bc(mesh, force=F)

        u, _ = FEASolver(mesh, mat, bc).solve()

        # Tip deflection (max y displacement on right edge)
        right_nodes = np.where(np.isclose(mesh.nodes[:, 0], L))[0]
        u_tip_fea = np.mean(u[2 * right_nodes + 1])

        I = t * H**3 / 12
        u_tip_theory = F * L**3 / (3 * E * I)

        rel_error = abs(u_tip_fea - u_tip_theory) / u_tip_theory
        assert rel_error < 0.10, f"FEA vs. Euler-Bernoulli error: {rel_error:.1%}"


# ─── Material Constitutive Matrix ────────────────────────────────────────────

class TestMaterial:
    def test_D_matrix_symmetry(self, steel):
        D = steel.D
        np.testing.assert_allclose(D, D.T, atol=1e-10)

    def test_D_matrix_positive_definite(self, steel):
        D = steel.D
        eigenvalues = np.linalg.eigvalsh(D)
        assert np.all(eigenvalues > 0)
