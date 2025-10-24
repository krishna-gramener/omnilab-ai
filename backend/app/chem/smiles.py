from __future__ import annotations

import os
from typing import Optional, Dict, List, Any

try:  # pragma: no cover - runtime availability guard
    print("Attempting to import RDKit modules...")
    from rdkit import Chem
    print("  ✓ Imported rdkit.Chem")
    from rdkit.Chem import AllChem
    print("  ✓ Imported rdkit.Chem.AllChem")
    from rdkit.Chem import Descriptors
    print("  ✓ Imported rdkit.Chem.Descriptors")
    from rdkit.Chem import rdMolDescriptors
    print("  ✓ Imported rdkit.Chem.rdMolDescriptors")
    from rdkit.Chem import Lipinski
    print("  ✓ Imported rdkit.Chem.Lipinski")
    import numpy as np
    print("  ✓ Imported numpy")

    _HAS_RDKIT = True
    print("✓ RDKit successfully imported!")
except ImportError as e:  # pragma: no cover - graceful fallback
    print(f"✗ Failed to import RDKit: {e}")
    Chem = None  # type: ignore
    AllChem = None  # type: ignore
    Descriptors = None  # type: ignore
    rdMolDescriptors = None  # type: ignore
    Lipinski = None  # type: ignore
    np = None  # type: ignore
    _HAS_RDKIT = False
    print("✗ RDKit not available, using fallbacks")



def has_rdkit() -> bool:
    """Return True when RDKit is importable."""
    
    # Force import check to make sure
    try:
        from rdkit import Chem
        print("RDKit availability confirmed via direct import check")
        return True
    except ImportError:
        print("RDKit confirmed unavailable via direct import check")
        return False


def load_smiles(smiles: str):
    """Parse a SMILES string into an RDKit Mol.
    
    This function attempts to parse a SMILES string using RDKit and returns the molecule object.
    It includes better error handling to match the approach in simple_rdkit_analysis.py.
    """
    print(f"\n[load_smiles] Called with SMILES: {smiles}")
    
    # Always try direct import first
    try:
        print("[load_smiles] Attempting direct RDKit import...")
        from rdkit import Chem as DirectChem
        print("[load_smiles] Direct import successful, using it for SMILES parsing")
        
        # Parse SMILES string with direct import
        print(f"[load_smiles] Attempting to parse SMILES with direct Chem.MolFromSmiles()...")
        mol = DirectChem.MolFromSmiles(smiles)
        if mol is None:
            print(f"[load_smiles] Warning: Direct parsing failed for SMILES: {smiles}")
        else:
            print(f"[load_smiles] Successfully parsed SMILES directly. Atom count: {mol.GetNumAtoms()}")
            return mol
    except Exception as direct_error:
        print(f"[load_smiles] Direct import/parsing failed: {direct_error}")
    
    # Fall back to module-level import if direct import failed
    if not _HAS_RDKIT:
        print("[load_smiles] Module-level RDKit not available. Using fallback.")
        return None
    
    try:
        # Parse SMILES string with module-level import
        print(f"[load_smiles] Attempting to parse SMILES with module-level Chem.MolFromSmiles()...")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"[load_smiles] Warning: Unable to parse SMILES: {smiles}")
            return None
        print(f"[load_smiles] Successfully parsed SMILES. Atom count: {mol.GetNumAtoms()}")
        return mol
    except Exception as e:
        print(f"[load_smiles] Error parsing SMILES: {e}")
        return None


def embed_3d(mol):
    """Generate a 3D conformer using ETKDG; returns a copy.

    This function attempts to generate 3D coordinates for a molecule using RDKit.
    It includes better error handling to match the approach in simple_rdkit_analysis.py.
    """
    print(f"\n[embed_3d] Called with molecule: {mol}")
    
    if not _HAS_RDKIT or mol is None:
        print("[embed_3d] RDKit not available or molecule is None. Cannot generate 3D structure.")
        return None

    try:
        # Create a copy of the molecule and add hydrogens
        print("[embed_3d] Creating copy and adding hydrogens...")
        mol3d = Chem.AddHs(Chem.Mol(mol))
        print(f"[embed_3d] Hydrogens added. New atom count: {mol3d.GetNumAtoms()}")
        
        # Generate 3D coordinates
        print("[embed_3d] Generating 3D coordinates with ETKDG...")
        params = AllChem.ETKDGv3()
        params.randomSeed = 0xC0FFEE
        result = AllChem.EmbedMolecule(mol3d, params)
        
        if result == -1:
            print("[embed_3d] Warning: Could not embed molecule. Using fallback.")
            return mol  # Return original molecule as fallback
            
        print("[embed_3d] Successfully embedded molecule in 3D")
        
        # Optimize the structure
        print("[embed_3d] Optimizing structure with UFF...")
        opt_result = AllChem.UFFOptimizeMolecule(mol3d, maxIters=200)
        print(f"[embed_3d] Optimization completed with result: {opt_result}")
        
        return mol3d
    except Exception as e:
        print(f"[embed_3d] Error generating 3D structure: {e}")
        return mol  # Return original molecule as fallback


def protonate_for_ph(mol3d, ph: float):
    """Perform crude protonation adjustments for the requested pH.

    This function adjusts the protonation state of a molecule based on pH.
    It includes better error handling to match the approach in simple_rdkit_analysis.py.
    """
    print(f"\n[protonate_for_ph] Called with molecule and pH: {ph}")
    
    if not _HAS_RDKIT or mol3d is None:
        print("[protonate_for_ph] RDKit not available or molecule is None. Cannot adjust protonation.")
        return mol3d

    try:
        # Create a copy of the molecule
        print("[protonate_for_ph] Creating copy of molecule...")
        mol_copy = Chem.Mol(mol3d)
        print(f"[protonate_for_ph] Copy created. Atom count: {mol_copy.GetNumAtoms()}")
        
        # Basic heuristic: for acidic pH, add hydrogens; for basic, remove some.
        ph = float(ph)
        print(f"[protonate_for_ph] Adjusting protonation for pH {ph}")
        
        if ph < 6.5:
            print("[protonate_for_ph] Acidic pH detected. Adding hydrogens...")
            before_count = mol_copy.GetNumAtoms()
            mol_copy = Chem.AddHs(mol_copy, explicitOnly=True)
            after_count = mol_copy.GetNumAtoms()
            print(f"[protonate_for_ph] Added {after_count - before_count} hydrogens")
        elif ph > 8.5:
            print("[protonate_for_ph] Basic pH detected. Removing hydrogens...")
            before_count = mol_copy.GetNumAtoms()
            mol_copy = Chem.RemoveHs(mol_copy)
            after_count = mol_copy.GetNumAtoms()
            print(f"[protonate_for_ph] Removed {before_count - after_count} hydrogens")
        else:
            print("[protonate_for_ph] Neutral pH. No protonation changes needed.")
            
        print("[protonate_for_ph] Protonation adjustment complete")
        return mol_copy
    except Exception as e:
        print(f"[protonate_for_ph] Error adjusting protonation: {e}")
        return mol3d  # Return original molecule as fallback


def analyze_molecule(mol) -> Dict[str, Any]:
    """Analyze a molecule using RDKit and return its properties.
    
    Args:
        mol: RDKit molecule object
        
    Returns:
        Dictionary of molecular properties
    """
    print(f"\n[analyze_molecule] Called with molecule: {mol}")
    
    if not _HAS_RDKIT or mol is None:
        print("[analyze_molecule] RDKit not available or invalid molecule")
        return {"error": "RDKit not available or invalid molecule"}
    
    try:
        print("[analyze_molecule] Calculating molecular properties...")
        # Calculate basic properties
        properties = {
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "exact_mass": Descriptors.ExactMolWt(mol),
            "mol_weight": Descriptors.MolWt(mol),
            "logp": Descriptors.MolLogP(mol),
            "h_donors": Lipinski.NumHDonors(mol),
            "h_acceptors": Lipinski.NumHAcceptors(mol),
            "rot_bonds": Descriptors.NumRotatableBonds(mol),
            "heavy_atoms": mol.GetNumHeavyAtoms(),
            "ring_count": rdMolDescriptors.CalcNumRings(mol),
            "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
            "formal_charge": Chem.GetFormalCharge(mol),
            "tpsa": rdMolDescriptors.CalcTPSA(mol),
        }
        print(f"[analyze_molecule] Properties calculated: {properties['formula']}")
        
        # Calculate stability-related properties
        print("[analyze_molecule] Calculating stability metrics...")
        temp_sensitivity = calculate_temp_sensitivity(mol)
        ph_sensitivity = calculate_ph_sensitivity(mol)
        
        estimated_stability = calculate_estimated_stability(properties, temp_sensitivity, ph_sensitivity)
        
        stability_metrics = {
            "temp_sensitivity": temp_sensitivity,
            "ph_sensitivity": ph_sensitivity,
            "estimated_stability": estimated_stability
        }
        
        print(f"[analyze_molecule] Stability metrics calculated: {stability_metrics}")
        
        return {
            "properties": properties,
            "stability": stability_metrics
        }
    except Exception as e:
        print(f"[analyze_molecule] Error analyzing molecule: {e}")
        return {"error": f"Error analyzing molecule: {e}"}


def calculate_temp_sensitivity(mol) -> float:
    """Calculate a simplified temperature sensitivity score.
    
    This is a simplified heuristic based on molecular features that might
    correlate with temperature sensitivity. In a real application, this would
    be based on experimental data or more sophisticated models.
    """
    if not _HAS_RDKIT or mol is None:
        return 0.05  # Default medium sensitivity
        
    # More flexible molecules tend to be more temperature sensitive
    rot_bonds = Descriptors.NumRotatableBonds(mol)
    
    # Molecules with more hydrogen bonds tend to be more stable
    h_donors = Lipinski.NumHDonors(mol)
    h_acceptors = Lipinski.NumHAcceptors(mol)
    
    # Aromatic rings can provide stability
    aromatic_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    
    # Simple scoring model (would need validation in real applications)
    score = 0.05 + (rot_bonds * 0.02) - (h_donors * 0.01) - (h_acceptors * 0.005) - (aromatic_rings * 0.03)
    
    # Clamp to a reasonable range
    return max(0.01, min(0.09, score))


def calculate_ph_sensitivity(mol) -> float:
    """Calculate a simplified pH sensitivity score.
    
    This is a simplified heuristic based on molecular features that might
    correlate with pH sensitivity. In a real application, this would be
    based on experimental data or more sophisticated models.
    """
    if not _HAS_RDKIT or mol is None:
        return 0.04  # Default medium sensitivity
        
    # Molecules with ionizable groups are more pH sensitive
    acidic_groups = count_substructure(mol, "C(=O)[OH]")  # Carboxylic acids
    basic_groups = count_substructure(mol, "N[!$(N=*)]")  # Amines
    
    # Simple scoring model (would need validation in real applications)
    score = 0.02 + (acidic_groups * 0.02) + (basic_groups * 0.015)
    
    # Clamp to a reasonable range
    return max(0.01, min(0.08, score))


def calculate_estimated_stability(properties: Dict[str, Any], temp_sensitivity: float, ph_sensitivity: float) -> float:
    """Calculate an estimated stability score based on molecular properties.
    
    This is a simplified model that would need validation in real applications.
    """
    if not _HAS_RDKIT:
        return 0.8  # Default good stability
        
    # Base stability score
    stability = 0.85
    
    # Adjust based on sensitivities
    stability -= temp_sensitivity * 1.5
    stability -= ph_sensitivity * 1.2
    
    # Adjust based on other properties
    if properties["aromatic_rings"] > 0:
        stability += 0.05  # Aromatic rings can enhance stability
    
    if properties["rot_bonds"] > 5:
        stability -= 0.03  # Many rotatable bonds can reduce stability
        
    if properties["formal_charge"] != 0:
        stability -= 0.02 * abs(properties["formal_charge"])  # Charged molecules can be less stable
    
    # Clamp to 0-1 range
    return max(0.0, min(1.0, stability))


def count_substructure(mol, smarts_pattern: str) -> int:
    """Count occurrences of a substructure pattern in a molecule."""
    if not _HAS_RDKIT or mol is None:
        return 0
        
    pattern = Chem.MolFromSmarts(smarts_pattern)
    if pattern:
        return len(mol.GetSubstructMatches(pattern))
    return 0


def generate_heatmap_data(mol, temps: List[float], phs: List[float]) -> List[List[float]]:
    """Generate a heatmap of stability values across temperature and pH ranges.
    
    Args:
        mol: RDKit molecule object
        temps: List of temperature values
        phs: List of pH values
        
    Returns:
        2D list of stability values [temp_idx][ph_idx]
    """
    if not _HAS_RDKIT or mol is None:
        # Return a default heatmap with medium stability values
        return [[0.8 for _ in phs] for _ in temps]
    
    # Get molecule analysis
    analysis = analyze_molecule(mol)
    properties = analysis["properties"]
    
    # Calculate base sensitivities
    base_temp_sensitivity = calculate_temp_sensitivity(mol)
    base_ph_sensitivity = calculate_ph_sensitivity(mol)
    
    # Generate heatmap data
    heatmap = []
    for temp_idx, temp in enumerate(temps):
        row = []
        for ph_idx, ph in enumerate(phs):
            # Temperature effect increases with temperature
            temp_effect = base_temp_sensitivity * (1.0 + (temp - temps[0]) / (temps[-1] - temps[0]))
            
            # pH effect is strongest at extremes
            ph_center = (phs[0] + phs[-1]) / 2
            ph_range = phs[-1] - phs[0]
            ph_effect = base_ph_sensitivity * (1.0 + 2.0 * abs(ph - ph_center) / ph_range)
            
            # Calculate stability
            stability = 0.9  # Base stability
            stability -= temp_effect * 0.5  # Temperature effect
            stability -= ph_effect * 0.3  # pH effect
            
            # Add some molecule-specific adjustments
            if properties["aromatic_rings"] > 0:
                stability += 0.03  # Aromatic rings enhance stability
            
            if properties["rot_bonds"] > 5:
                stability -= 0.02  # Many rotatable bonds reduce stability
            
            # Clamp to 0-1 range and add a small random variation if numpy is available
            if np is not None:
                stability = max(0.5, min(0.95, stability + np.random.normal(0, 0.01)))
            else:
                stability = max(0.5, min(0.95, stability))
                
            row.append(round(stability, 2))
        
        heatmap.append(row)
    
    return heatmap
