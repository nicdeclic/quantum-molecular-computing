"""
CarbonMolecule: A framework for modeling, manipulating, and rendering 
conjugated carbon molecular networks with custom isotopes, bonds, and couplers.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import math
import numpy as np

import schemdraw
import schemdraw.elements as elm


@dataclass(eq=False)
class Atom:
    """Represents a carbon atom node."""
    x: float
    y: float
    visible: bool = True
    isotope: str = "C12"  # 'C12' or 'C13'
    label: str = ""

    def pos(self) -> Tuple[float, float]:
        return (self.x, self.y)


@dataclass(eq=False)
class Bond:
    """
    Represents a chemical bond (protobit) between two atoms.
    Order: 'single' (0) or 'double' (1)
    State type: 'floating' (resonating) or 'fixed'
    Role: 'input', 'output', or 'intermediate'
    """
    atom1: Atom
    atom2: Atom
    ctrl1: Optional[Tuple[float, float]] = None  # Bézier control point 1
    ctrl2: Optional[Tuple[float, float]] = None  # Bézier control point 2
    order: str = "single"                        # 'single' or 'double'
    state_type: str = "floating"                 # 'floating' or 'fixed'
    role: str = "intermediate"                   # 'input', 'output', 'intermediate'
    label: str = ""
    label_pos: Optional[Tuple[float, float]] = None

    def get_midpoint(self) -> Tuple[float, float]:
        """Calculates default midpoint between the two connected atoms."""
        return ((self.atom1.x + self.atom2.x) / 2.0, (self.atom1.y + self.atom2.y) / 2.0)


@dataclass
class Coupler:
    """Represents an interaction or coupling between two bonds."""
    bond1: Bond
    bond2: Bond
    visible: bool = True
    ctrl1: Optional[Tuple[float, float]] = None  # point 1 override
    ctrl2: Optional[Tuple[float, float]] = None  # point 2 override
    label: str = ""


class CarbonMolecule:
    def __init__(self, name: str = "CarbonNetwork"):
        self.name = name
        self.atoms: List[Atom] = []
        self.bonds: List[Bond] = []
        self.couplers: List[Coupler] = []

    # ==========================================
    # ATOM MANAGEMENT
    # ==========================================
    def add_atom(self, x: float, y: float, isotope: str = "C12", 
                 visible: bool = True, label: str = "") -> Atom:
        """Creates and appends a new carbon atom."""
        if isotope not in ("C12", "C13"):
            raise ValueError("Isotope must be 'C12' or 'C13'.")
        atom = Atom(x=x, y=y, visible=visible, isotope=isotope, label=label)
        self.atoms.append(atom)
        return atom

    def remove_atom(self, atom: Atom) -> None:
        """Removes an atom and any cascading connected bonds and couplers."""
        if atom in self.atoms:
            # Remove associated bonds
            connected_bonds = [b for b in self.bonds if b.atom1 == atom or b.atom2 == atom]
            for b in connected_bonds:
                self.remove_bond(b)
            self.atoms.remove(atom)

    def find_atom(self, label: str) -> Optional[Atom]:
        """Finds the first atom matching the given label."""
        for a in self.atoms:
            if a.label == label:
                return a
        return None

    # ==========================================
    # BOND MANAGEMENT
    # ==========================================
    def add_bond(self, atom1: Atom, atom2: Atom, order: str = "single",
                 state_type: str = "floating", role: str = "intermediate",
                 ctrl1: Optional[Tuple[float, float]] = None,
                 ctrl2: Optional[Tuple[float, float]] = None,
                 label: str = "", label_pos: Optional[Tuple[float, float]] = None) -> Bond:
        """Connects two atoms with a bond."""
        if atom1 not in self.atoms or atom2 not in self.atoms:
            raise ValueError("Both atoms must belong to this molecule.")
        if order not in ("single", "double"):
            raise ValueError("Order must be 'single' or 'double'.")
        if role not in ("input", "output", "intermediate"):
            raise ValueError("Role must be 'input', 'output', or 'intermediate'.")

        bond = Bond(
            atom1=atom1, atom2=atom2, ctrl1=ctrl1, ctrl2=ctrl2,
            order=order, state_type=state_type, role=role,
            label=label, label_pos=label_pos
        )
        self.bonds.append(bond)
        return bond

    def remove_bond(self, bond: Bond) -> None:
        """Removes a bond and any couplers attached to it."""
        if bond in self.bonds:
            connected_couplers = [c for c in self.couplers if c.bond1 == bond or c.bond2 == bond]
            for c in connected_couplers:
                self.remove_coupler(c)
            self.bonds.remove(bond)

    def find_bond(self, label: str) -> Optional[Bond]:
        """Finds the first bond matching the given label."""
        for b in self.bonds:
            if b.label == label:
                return b
        return None

    # ==========================================
    # COUPLER MANAGEMENT
    # ==========================================
    def add_coupler(self, bond1: Bond, bond2: Bond, 
                    ctrl1: Optional[Tuple[float, float]] = None,
                    ctrl2: Optional[Tuple[float, float]] = None,            
                    label: str = "", visible: bool = True) -> Coupler:
        """Creates an interaction link between two bonds."""
        if bond1 not in self.bonds or bond2 not in self.bonds:
            raise ValueError("Both bonds must exist in this molecule.")
        coupler = Coupler(bond1=bond1, bond2=bond2, ctrl1=ctrl1, ctrl2=ctrl2, label=label, visible=visible)
        self.couplers.append(coupler)
        return coupler

    def remove_coupler(self, coupler: Coupler) -> None:
        """Removes a coupler."""
        if coupler in self.couplers:
            self.couplers.remove(coupler)

    def find_coupler(self, label: str) -> Optional[Coupler]:
        """Finds the first coupler matching the given label."""
        for c in self.couplers:
            if c.label == label:
                return c
        return None

    # ==========================================
    # CLONING & OFFSET MERGE
    # ==========================================
    def copy_from(self, other: "CarbonMolecule", offset: Tuple[float, float] = (0.0, 0.0)) -> None:
        """
        Copies all atoms, bonds, and couplers from another molecule into this one,
        applying a 2D translational offset.
        """
        dx, dy = offset
        atom_map: Dict[Atom, Atom] = {}

        # 1. Replicate atoms with offset
        for a in other.atoms:
            new_atom = self.add_atom(
                x=a.x + dx, y=a.y + dy,
                isotope=a.isotope, visible=a.visible, label=a.label
            )
            atom_map[a] = new_atom

        # 2. Replicate bonds
        bond_map: Dict[Bond, Bond] = {}
        for b in other.bonds:
            c1 = (b.ctrl1[0] + dx, b.ctrl1[1] + dy) if b.ctrl1 else None
            c2 = (b.ctrl2[0] + dx, b.ctrl2[1] + dy) if b.ctrl2 else None
            lpos = (b.label_pos[0] + dx, b.label_pos[1] + dy) if b.label_pos else None

            new_bond = self.add_bond(
                atom1=atom_map[b.atom1], atom2=atom_map[b.atom2],
                order=b.order, state_type=b.state_type, role=b.role,
                ctrl1=c1, ctrl2=c2, label=b.label, label_pos=lpos
            )
            bond_map[b] = new_bond

        # 3. Replicate couplers
        for c in other.couplers:
            self.add_coupler(
                bond1=bond_map[c.bond1],
                bond2=bond_map[c.bond2],
                label=c.label
            )

    # ==========================================
    # AUTOMATIC LAYOUT (OPTIONAL HELPER)
    # ==========================================
    def auto_layout(self, scale: float = 2.5) -> None:
        """
        Calculates aesthetic 2D positions for atoms using a force-directed layout.
        Requires networkx if used, with an analytic geometric fallback.
        """
        try:
            import networkx as nx
            G = nx.Graph()
            for idx, a in enumerate(self.atoms):
                G.add_node(idx)
            for b in self.bonds:
                G.add_edge(self.atoms.index(b.atom1), self.atoms.index(b.atom2))

            positions = nx.spring_layout(G, scale=scale, seed=42)
            for idx, a in enumerate(self.atoms):
                a.x, a.y = positions[idx][0], positions[idx][1]
        except ImportError:
            # Fallback ring placement if networkx is absent
            n = len(self.atoms)
            if n == 0:
                return
            for i, a in enumerate(self.atoms):
                angle = 2 * math.pi * i / n
                a.x = scale * math.cos(angle)
                a.y = scale * math.sin(angle)

    # ==========================================
    # SCHEMDRAW VISUALIZATION
    # ==========================================
    def draw(self, auto_layout: bool = False, scale: float = 1.0, margin: float = 0.12, ax=None):
        """
        Renders the molecule in compact, crisp vector graphics using Matplotlib.
        - C12: Small solid black circle with white centered label.
        - C13: Small Bullseye (Black outer, white ring, black center).
        - Single bond: Thin black line.
        - Double bond: Thick black line.
        - Couplers: Centered dashed blue line between the two bonds.
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib.path import Path

        if auto_layout:
            self.auto_layout()

         # Calculate the bounding box of the molecule
        if self.atoms:
            xs = [a.x for a in self.atoms]
            ys = [a.y for a in self.atoms]
            min_x, max_x = min(xs) - margin, max(xs) + margin
            min_y, max_y = min(ys) - margin, max(ys) + margin
        else:
            min_x, max_x, min_y, max_y = -1, 1, -1, 1

        width_units = max_x - min_x
        height_units = max_y - min_y

        # Automatically compute canvas size (figsize) to keep atoms constant in size
        # 1 unit in coordinate space = 'scale' inches on screen
        figsize = (width_units * scale, height_units * scale)

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
            should_show = True
        else:
            should_show = False

        ax.set_aspect("equal")
        ax.axis("off")

        # Set strict limits based on the computed box
        ax.set_xlim(min_x, max_x)
        ax.set_ylim(min_y, max_y)

        # 1. Draw Bonds
        for b in self.bonds:
            lw = 1.5 if b.order == "single" else 6.0
            p1 = (b.atom1.x, b.atom1.y)
            p2 = (b.atom2.x, b.atom2.y)

            if b.ctrl1 and b.ctrl2:
                # Cubic Bézier curve
                verts = [p1, b.ctrl1, b.ctrl2, p2]
                codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
                path = Path(verts, codes)
                patch = patches.PathPatch(path, facecolor="none", edgecolor="black", lw=lw, zorder=1)
                ax.add_patch(patch)
            else:
                # Straight line bond
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", lw=lw, zorder=1)

            # Bond label
            if b.label:
                l_pos = b.label_pos if b.label_pos else b.get_midpoint()
                ax.text(l_pos[0], l_pos[1], b.label, color="black", fontsize=10,
                        ha="center", va="center", zorder=4,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8))

        # 2. Draw Couplers (Centered, parallel dashed blue line from P1 to P2)
        for c in self.couplers:
            if not c.visible:
                continue
                
            b1 = c.bond1
            b2 = c.bond2

            # Coordinates of the atoms forming bond 1
            a1 = np.array([b1.atom1.x, b1.atom1.y])
            b1_end = np.array([b1.atom2.x, b1.atom2.y])

            # Coordinates of the atoms forming bond 2
            a2 = np.array([b2.atom1.x, b2.atom1.y])
            b2_end = np.array([b2.atom2.x, b2.atom2.y])

            # Candidate 1: Direct alignment (A1 <-> A2, B1 <-> B2)
            p1_direct = (a1 + a2) / 2.0
            p2_direct = (b1_end + b2_end) / 2.0

            # Candidate 2: Inverted alignment (A1 <-> B2, B1 <-> A2)
            p1_inv = (a1 + b2_end) / 2.0
            p2_inv = (b1_end + a2) / 2.0

            # Pick the pair that yields the longest line
            if np.linalg.norm(p2_direct - p1_direct) >= np.linalg.norm(p2_inv - p1_inv):
                p1, p2 = p1_direct, p2_direct
            else:
                p1, p2 = p1_inv, p2_inv

            # Override points if specified
            if c.ctrl1 and c.ctrl2:
                p1=c.ctrl1
                p2=c.ctrl2

            # Draw the dashed blue line from P1 to P2
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                    color="blue", lw=2.0, linestyle="--", zorder=2)

            # Draw the label at the center of the coupler line
            if c.label:
                mid_coupler = (p1 + p2) / 2.0
                ax.text(mid_coupler[0], mid_coupler[1], c.label, color="blue", fontsize=8,
                        ha="center", va="center", zorder=4,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))

        # 3. Draw Atoms
        atom_radius = 0.1
        for a in self.atoms:
            if not a.visible:
                continue

            if a.isotope == "C12":
                # Solid black circle
                circle = patches.Circle((a.x, a.y), atom_radius, facecolor="black", edgecolor="black", zorder=3)
                ax.add_patch(circle)
            else:
                # C13: Bullseye (Outer black, white ring, inner black core)
                c_outer = patches.Circle((a.x, a.y), atom_radius, facecolor="black", edgecolor="black", zorder=3)
                c_mid   = patches.Circle((a.x, a.y), atom_radius * 0.85, facecolor="white", edgecolor="white", zorder=3)
                c_inner = patches.Circle((a.x, a.y), atom_radius * 0.70, facecolor="black", edgecolor="black", zorder=3)
                ax.add_patch(c_outer)
                ax.add_patch(c_mid)
                ax.add_patch(c_inner)

            # Centered white label
            if a.label:
                ax.text(a.x, a.y, a.label, color="white", fontsize=10,
                        ha="center", va="center", weight="bold", zorder=4)

        # 3. Final display without distorting the bounding box
        fig = ax.figure
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

        plt.show()

    def resonance(self) -> List["CarbonMolecule"]:
        """
        Enumerates all valid chemical resonance structures using backtracking.
        
        Strict valency rules enforced:
        - Visible atoms MUST have EXACTLY ONE double bond.
        - Non-visible atoms (external leads) can have 0 or 1 double bond.
        """
        floating_bonds = [b for b in self.bonds if b.state_type == "floating"]
        
        # Build lookup table: atom -> list of connected bonds
        atom_bonds: Dict[Atom, List[Bond]] = {a: [] for a in self.atoms}
        for b in self.bonds:
            atom_bonds[b.atom1].append(b)
            atom_bonds[b.atom2].append(b)

        # Build equivalence groups for couplers (Union-Find)
        parent = {b: b for b in self.bonds}

        def find(b):
            if parent[b] != b:
                parent[b] = find(parent[b])
            return parent[b]

        def union(b1, b2):
            root1, root2 = find(b1), find(b2)
            if root1 != root2:
                parent[root2] = root1

        for c in self.couplers:
            union(c.bond1, c.bond2)

        # Pre-assign fixed bonds
        current_assignment: Dict[Bond, str] = {}
        for b in self.bonds:
            if b.state_type == "fixed":
                current_assignment[b] = b.order

        valid_solutions: List[Dict[Bond, str]] = []

        def is_valid_partial() -> bool:
            # During search: No atom can have MORE than 1 double bond
            for atom, connected in atom_bonds.items():
                double_count = 0
                for b in connected:
                    if b in current_assignment and current_assignment[b] == "double":
                        double_count += 1
                if double_count > 1:
                    return False

            # Coupler constraint: coupled bonds must share the exact same order
            groups: Dict[Bond, str] = {}
            for b, val in current_assignment.items():
                root = find(b)
                if root in groups:
                    if groups[root] != val:
                        return False
                else:
                    groups[root] = val

            return True

        def is_valid_complete() -> bool:
            for atom, connected in atom_bonds.items():
                double_count = 0
                for b in connected:
                    if current_assignment.get(b) == "double":
                        double_count += 1
                
                # Rule: Visible atom must have strictly 1 double bond
                if atom.visible:
                    if double_count != 1:
                        return False
                # Non-visible atom can have 0 or 1 double bond
                else:
                    if double_count > 1:
                        return False
            return True

        def backtrack(index: int):                        
            if not is_valid_partial():
                return

            if index == len(floating_bonds):
                if is_valid_complete():
                    valid_solutions.append(dict(current_assignment))
                return

            bond = floating_bonds[index]

            # Try 'single' (0) first, then 'double' (1)
            current_assignment[bond] = "single"
            backtrack(index + 1)            

            current_assignment[bond] = "double"
            backtrack(index + 1)

            # Cleanup
            del current_assignment[bond]

        # Launch search
        backtrack(0)

        # Reconstruct valid CarbonMolecule instances
        resonances: List["CarbonMolecule"] = []
        for sol_idx, solution in enumerate(valid_solutions):
            new_mol = CarbonMolecule(name=f"{self.name}_resonance_{sol_idx + 1}")
            new_mol.copy_from(self)

            for original_bond, solved_order in solution.items():
                idx = self.bonds.index(original_bond)
                new_mol.bonds[idx].order = solved_order

            resonances.append(new_mol)

        return resonances

    @staticmethod
    def resonance_table(resonances: List["CarbonMolecule"]):
        """
        Generates a LaTeX truth table summarizing all resonance states.
        
        - Columns: Labeled bonds only (order: '1' for double, '0' for single).
        - Rows: Each row corresponds to one resonance structure.
        """
        from IPython.display import Latex

        if not resonances:
            return Latex(r"$$ \text{No resonance states available} $$")

        # 1. Identify and alphabetically sort bonds with non-empty labels
        ref_mol = resonances[0]
        labeled_bonds_indices = sorted(
            [i for i, b in enumerate(ref_mol.bonds) if b.label.strip() != ""],
            key=lambda i: ref_mol.bonds[i].label
        )

        if not labeled_bonds_indices:
            return Latex(r"$$ \text{No labeled bonds found to display} $$")

        # 2. Extract column header names
        headers = [ref_mol.bonds[i].label for i in labeled_bonds_indices]
        num_cols = len(headers)

        # Build LaTeX table format (e.g., "|c|c|c|")
        align = "|" + "c|" * num_cols

        # 3. Build LaTeX string
        tex = [f"\\begin{{array}}{{{align}}}", "\\hline"]
        
        # Header row
        header_row = " & ".join([f"\\mathbf{{{h}}}" for h in headers]) + " \\\\"
        tex.append(header_row)
        tex.append("\\hline")

        # Data rows (one per resonance state)
        for res_mol in resonances:
            row_vals = []
            for idx in labeled_bonds_indices:
                val = "1" if res_mol.bonds[idx].order == "double" else "0"
                row_vals.append(val)
            tex.append(" & ".join(row_vals) + " \\\\")

        tex.append("\\hline")
        tex.append("\\end{array}")

        latex_code = " ".join(tex)
        return Latex(f"$${latex_code}$$")