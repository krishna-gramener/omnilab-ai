from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import logging
from pathlib import Path
import json
import csv
import subprocess

from pydantic import BaseModel

from .chem import (
    load_smiles,
    embed_3d,
    protonate_for_ph,
    protein_pka,
    has_propka,
    has_rdkit,
    dock,
    mmgbsa_like,
)

app = FastAPI(title="Reagent Robustness API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA = Path(__file__).resolve().parent.parent / "data"
FRONTEND_ROOT = Path(__file__).resolve().parents[2] / "frontend"
FRONTEND_DIST = FRONTEND_ROOT / "dist"
_LOGGER = logging.getLogger("revvity.single_app")


def _maybe_build_frontend() -> None:
    if os.getenv("AUTO_BUILD_FRONTEND", "true").lower() == "false":
        _LOGGER.info("Skipping frontend build because AUTO_BUILD_FRONTEND=false")
        return

    if not FRONTEND_ROOT.exists():
        _LOGGER.warning("Frontend directory %s missing; cannot build assets.", FRONTEND_ROOT)
        return

    need_build = False
    if not FRONTEND_DIST.exists() or not any(FRONTEND_DIST.iterdir()):
        need_build = True
    else:
        try:
            dist_mtime = max((p.stat().st_mtime for p in FRONTEND_DIST.rglob("*")), default=0)
            src_mtime = max((p.stat().st_mtime for p in FRONTEND_ROOT.joinpath("src").rglob("*")), default=0)
            lock_file = FRONTEND_ROOT / "package-lock.json"
            lock_mtime = lock_file.stat().st_mtime if lock_file.exists() else 0
            if src_mtime > dist_mtime or lock_mtime > dist_mtime:
                need_build = True
        except OSError:
            need_build = True

    if not need_build:
        _LOGGER.info("Frontend assets up to date; skipping build.")
        return

    install_cmd = ["npm", "--prefix", str(FRONTEND_ROOT), "install"]
    build_cmd = ["npm", "--prefix", str(FRONTEND_ROOT), "run", "build"]

    try:
        _LOGGER.info("Installing frontend dependencies…")
        subprocess.run(install_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        _LOGGER.warning("Failed to install frontend dependencies: %s", exc)

    try:
        _LOGGER.info("Building frontend assets via npm run build…")
        subprocess.run(build_cmd, check=True)
        _LOGGER.info("Frontend assets built successfully.")
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        _LOGGER.error("Unable to build frontend assets automatically: %s", exc)


_maybe_build_frontend()


def _load_json(path: Path):
    return json.loads(path.read_text())


def _load_csv(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


@app.get("/api/flows")
def list_flows():
    return _load_json(DATA / "flows.json")


@app.get("/api/flows/{flow_id}/candidates")
def get_candidates(flow_id: str):
    return _load_csv(DATA / f"{flow_id}/candidates.csv")


@app.get("/api/flows/{flow_id}/scores")
def get_scores(flow_id: str):
    return _load_json(DATA / f"{flow_id}/scores.json")


@app.get("/api/flows/{flow_id}/heatmap")
def get_heatmap(flow_id: str):
    return _load_json(DATA / f"{flow_id}/heatmap.json")


@app.get("/api/flows/{flow_id}/rationale")
def get_rationale(flow_id: str):
    return _load_json(DATA / f"{flow_id}/rationale.json")


@app.get("/api/flows/{flow_id}/raw/{name}")
def get_raw(flow_id: str, name: str):
    path = DATA / f"{flow_id}/{name}"
    if not path.exists():
        return {"error": "not_found"}
    if path.suffix == ".json":
        return _load_json(path)
    if path.suffix == ".csv":
        return _load_csv(path)
    return {"error": "unsupported"}


def _env_flag(key: str, default: str = "false") -> bool:
    return os.getenv(key, default).lower() == "true"


def _flow_exists(flow_id: str) -> bool:
    return (DATA / flow_id).exists()


def _find_candidate(flow_id: str, candidate_id: str) -> Optional[Dict[str, Any]]:
    rows = _load_csv(DATA / f"{flow_id}/candidates.csv")
    for row in rows:
        if row["id"] == candidate_id:
            return row
    return None


def _heatmap_lookup(flow_id: str, candidate_id: str, ph: float, temp: float) -> Dict[str, Any]:
    heat = _load_json(DATA / f"{flow_id}/heatmap.json")
    temps: List[float] = heat["temps"]
    phs: List[float] = heat["phs"]
    candidate = next((c for c in heat["candidates"] if c["id"] == candidate_id), None)
    if candidate is None:
        raise KeyError(f"Candidate {candidate_id} not present in heatmap")
    values: List[List[float]] = candidate["values"]
    try:
        t_index = temps.index(temp)
        p_index = phs.index(ph)
    except ValueError:
        # If the requested point is not on the grid, use the closest indices.
        t_index = min(range(len(temps)), key=lambda i: abs(temps[i] - temp))
        p_index = min(range(len(phs)), key=lambda i: abs(phs[i] - ph))
    base_value = values[t_index][p_index]
    return {"value": base_value, "temp_index": t_index, "ph_index": p_index, "temps": temps, "phs": phs}


def _protein_path(flow_id: str) -> Path:
    flow_target = DATA / flow_id / "ngl" / "target.pdb"
    if flow_target.exists():
        return flow_target
    placeholder = DATA / "common" / "placeholder_target.pdb"
    if placeholder.exists():
        return placeholder
    raise FileNotFoundError("No protein target available")


class SimulationRequest(BaseModel):
    flow_id: str
    candidate_id: str
    ph: float
    temp: float
    force_rdkit: bool = True  # Default to True to force RDKit usage


@app.get("/api/flows/{flow_id}/preflight")
def get_preflight(flow_id: str):
    rdkit_active = has_rdkit()
    propka_flag = _env_flag("USE_REAL_PROPka")
    propka_active = propka_flag and has_propka()
    docking_flag = _env_flag("USE_REAL_DOCKING")
    docking_active = docking_flag and rdkit_active

    labels = []
    if rdkit_active:
        labels.append("RDKit ✔")
    else:
        labels.append("RDKit ⚠︎ mocked")
    labels.append("PROPKA ✔" if propka_active else ("PROPKA ⚠︎ mock" if propka_flag else "PROPKA ⏻ off"))
    labels.append("Docking ✔" if docking_active else ("Docking ⚠︎ stub" if docking_flag else "Docking ⏻ mock"))

    if propka_active and not propka_flag:
        propka_summary = "Mocked PROPKA"
    elif propka_active:
        propka_summary = "Real PROPKA"
    elif propka_flag and not propka_active:
        propka_summary = "Requested PROPKA but binary missing"
    else:
        propka_summary = "PROPKA mocked"

    summary = "Mocked ChemOps"
    if rdkit_active:
        summary = "RDKit enabled"
    if docking_active:
        summary += " + Docking stub"
    summary += f" | {propka_summary}"

    return {
        "flow_id": flow_id,
        "rdkit": rdkit_active,
        "propka_requested": propka_flag,
        "propka_active": propka_active,
        "docking_requested": docking_flag,
        "docking_active": docking_active,
        "labels": labels,
        "summary": summary,
    }


@app.post("/api/simulate")
def simulate_cell(payload: SimulationRequest):
    print(f"\n\n=== SIMULATE ENDPOINT CALLED with payload: {payload} ===")
    if not _flow_exists(payload.flow_id):
        raise HTTPException(status_code=404, detail="Flow not found")

    candidate = _find_candidate(payload.flow_id, payload.candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Candidate not found")
    
    # Check if we should use RDKit or JSON data
    if payload.force_rdkit:
        print("Force RDKit flag is set to True - will prioritize RDKit calculations")
    else:
        print("Force RDKit flag is set to False - will use JSON data if available")

    # Always get the base value from JSON as a fallback
    heat_info = _heatmap_lookup(payload.flow_id, payload.candidate_id, payload.ph, payload.temp)
    base_value = float(heat_info["value"])

    smiles = candidate.get("smiles")
    print(f"SMILES string: {smiles}")
    ligand = None
    protonated = None
    
    if smiles:
        print(f"Processing SMILES with RDKit")
        # Direct approach from simple_rdkit_analysis.py
        try:
            from rdkit import Chem
            ligand = Chem.MolFromSmiles(smiles)
            
            if ligand:
                print(f"Successfully parsed SMILES with RDKit directly")
                try:
                    from rdkit.Chem import AllChem
                    # Add hydrogens and generate 3D coordinates
                    mol3d = Chem.AddHs(ligand)
                    params = AllChem.ETKDGv3()
                    params.randomSeed = 0xC0FFEE
                    embed_result = AllChem.EmbedMolecule(mol3d, params)
                    
                    if embed_result == -1:
                        print("Warning: Could not embed molecule, using 2D structure")
                        protonated = ligand
                    else:
                        AllChem.UFFOptimizeMolecule(mol3d, maxIters=200)
                        # Adjust protonation based on pH
                        ph = float(payload.ph)
                        if ph < 6.5:
                            protonated = Chem.AddHs(mol3d, explicitOnly=True)
                        elif ph > 8.5:
                            protonated = Chem.RemoveHs(mol3d)
                        else:
                            protonated = mol3d
                        print(f"Successfully generated 3D structure and adjusted protonation")
                except Exception as e:
                    print(f"Error in 3D generation or protonation: {e}")
                    protonated = ligand  # Fall back to 2D structure
            else:
                print(f"Failed to parse SMILES directly with RDKit")
                # Try the regular approach as fallback
                ligand = load_smiles(smiles)
                if ligand:
                    protonated = protonate_for_ph(embed_3d(ligand), payload.ph)
                    print(f"Successfully processed SMILES with regular approach")
                else:
                    print(f"Failed to load SMILES with any method, using fallback")
        except Exception as e:
            print(f"Error processing SMILES with RDKit: {e}")
    else:
        print(f"No SMILES string found for candidate {payload.candidate_id}")

    protein_path = _protein_path(payload.flow_id)
    try:
        docking_result = dock(
            protonated,
            protein_path,
            center=(0.0, 0.0, 0.0),
            size=(20.0, 20.0, 20.0),
            flow_id=payload.flow_id,
            candidate_id=payload.candidate_id,
        )
    except RuntimeError:
        docking_result = {"pose_pdbqt": "REMARK fallback", "score": -7.2, "source": "mock"}
    dock_score = float(docking_result.get("score", -7.2))

    # ALWAYS attempt to use RDKit directly for analysis
    rdkit_analysis = None
    rdkit_heatmap = None
    
    # Force RDKit usage by directly importing and using it here
    print("\n[simulate_cell] Attempting direct RDKit analysis...")
    try:
        try:
            # Direct approach from simple_rdkit_analysis.py
            from rdkit.Chem import Descriptors, rdMolDescriptors, Lipinski
            import numpy as np
            
            # Calculate basic properties
            properties = {
                "formula": rdMolDescriptors.CalcMolFormula(ligand),
                "exact_mass": Descriptors.ExactMolWt(ligand),
                "mol_weight": Descriptors.MolWt(ligand),
                "logp": Descriptors.MolLogP(ligand),
                "h_donors": Lipinski.NumHDonors(ligand),
                "h_acceptors": Lipinski.NumHAcceptors(ligand),
                "rot_bonds": Descriptors.NumRotatableBonds(ligand),
                "heavy_atoms": ligand.GetNumHeavyAtoms(),
                "ring_count": rdMolDescriptors.CalcNumRings(ligand),
                "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(ligand),
                "formal_charge": Chem.GetFormalCharge(ligand),
                "tpsa": rdMolDescriptors.CalcTPSA(ligand),
            }
            
            # Calculate stability metrics directly
            # Temperature sensitivity calculation
            rot_bonds = Descriptors.NumRotatableBonds(ligand)
            h_donors = Lipinski.NumHDonors(ligand)
            h_acceptors = Lipinski.NumHAcceptors(ligand)
            aromatic_rings = rdMolDescriptors.CalcNumAromaticRings(ligand)
            
            temp_sensitivity = 0.05 + (rot_bonds * 0.02) - (h_donors * 0.01) - (h_acceptors * 0.005) - (aromatic_rings * 0.03)
            temp_sensitivity = max(0.01, min(0.09, temp_sensitivity))
            
            # pH sensitivity calculation
            pattern_acid = Chem.MolFromSmarts("C(=O)[OH]")
            pattern_base = Chem.MolFromSmarts("N[!$(N=*)]")
            acidic_groups = len(ligand.GetSubstructMatches(pattern_acid)) if pattern_acid else 0
            basic_groups = len(ligand.GetSubstructMatches(pattern_base)) if pattern_base else 0
            
            ph_sensitivity = 0.02 + (acidic_groups * 0.02) + (basic_groups * 0.015)
            ph_sensitivity = max(0.01, min(0.08, ph_sensitivity))
            
            # Estimated stability calculation
            stability = 0.85
            stability -= temp_sensitivity * 1.5
            stability -= ph_sensitivity * 1.2
            
            if properties["aromatic_rings"] > 0:
                stability += 0.05
            if properties["rot_bonds"] > 5:
                stability -= 0.03
            if properties["formal_charge"] != 0:
                stability -= 0.02 * abs(properties["formal_charge"])
                
            stability = max(0.0, min(1.0, stability))
            
            # Create analysis dictionary
            rdkit_analysis = {
                "properties": properties,
                "stability": {
                    "temp_sensitivity": temp_sensitivity,
                    "ph_sensitivity": ph_sensitivity,
                    "estimated_stability": stability
                }
            }
            
            # Generate heatmap data directly
            temps = heat_info["temps"]
            phs = heat_info["phs"]
            
            # Generate heatmap data
            rdkit_heatmap = []
            for temp_idx, temp in enumerate(temps):
                row = []
                for ph_idx, ph in enumerate(phs):
                    # Temperature effect increases with temperature
                    temp_effect = temp_sensitivity * (1.0 + (temp - temps[0]) / (temps[-1] - temps[0]))
                    
                    # pH effect is strongest at extremes
                    ph_center = (phs[0] + phs[-1]) / 2
                    ph_range = phs[-1] - phs[0]
                    ph_effect = ph_sensitivity * (1.0 + 2.0 * abs(ph - ph_center) / ph_range)
                    
                    # Calculate stability
                    cell_stability = 0.9  # Base stability
                    cell_stability -= temp_effect * 0.5  # Temperature effect
                    cell_stability -= ph_effect * 0.3  # pH effect
                    
                    # Add some molecule-specific adjustments
                    if properties["aromatic_rings"] > 0:
                        cell_stability += 0.03  # Aromatic rings enhance stability
                    
                    if properties["rot_bonds"] > 5:
                        cell_stability -= 0.02  # Many rotatable bonds reduce stability
                    
                    # Clamp to 0-1 range and add a small random variation
                    try:
                        cell_stability = max(0.5, min(0.95, cell_stability + np.random.normal(0, 0.01)))
                    except:
                        cell_stability = max(0.5, min(0.95, cell_stability))
                        
                    row.append(round(cell_stability, 2))
                
                rdkit_heatmap.append(row)
            
            # Get the specific cell value from the heatmap
            t_index = heat_info["temp_index"]
            p_index = heat_info["ph_index"]
            rdkit_value = rdkit_heatmap[t_index][p_index]
            
            print(f"RDKit analysis successful: {properties['formula']}")
            print(f"RDKit heatmap value at T={payload.temp}, pH={payload.ph}: {rdkit_value}")
            
        except Exception as e:
            print(f"Error in RDKit analysis: {e}")
            # Fallback to using the functions from smiles.py
            try:
                rdkit_analysis = analyze_molecule(ligand)
                temps = heat_info["temps"]
                phs = heat_info["phs"]
                rdkit_heatmap = generate_heatmap_data(ligand, temps, phs)
                t_index = heat_info["temp_index"]
                p_index = heat_info["ph_index"]
                rdkit_value = rdkit_heatmap[t_index][p_index]
                print(f"Fallback RDKit analysis successful")
            except Exception as e2:
                print(f"Fallback RDKit analysis failed: {e2}")
    except Exception as main_error:
        print(f"[simulate_cell] Main RDKit analysis attempt failed: {main_error}")
        
        # Try one more direct approach with the SMILES string
        if smiles:
            print("[simulate_cell] Attempting direct SMILES processing as last resort...")
            try:
                from rdkit import Chem
                from rdkit.Chem import Descriptors, rdMolDescriptors, Lipinski
                import numpy as np
                
                # Force SMILES parsing
                direct_mol = Chem.MolFromSmiles(smiles)
                if direct_mol:
                    print(f"[simulate_cell] Successfully parsed SMILES directly: {smiles}")
                    
                    # Calculate basic properties
                    formula = rdMolDescriptors.CalcMolFormula(direct_mol)
                    mol_weight = Descriptors.MolWt(direct_mol)
                    print(f"[simulate_cell] Direct analysis: Formula={formula}, MW={mol_weight}")
                    
                    # Set flag to indicate we have some RDKit data
                    rdkit_analysis = {"properties": {"formula": formula, "mol_weight": mol_weight}}
                else:
                    print(f"[simulate_cell] Failed to parse SMILES directly: {smiles}")
            except Exception as e:
                print(f"[simulate_cell] Direct SMILES processing failed: {e}")
        
        print("[simulate_cell] Falling back to heuristic calculations")
    
    # Quick heuristic features based on temperature / pH drift.
    temp_penalty = abs(payload.temp - heat_info["temps"][heat_info["temp_index"]]) / max(heat_info["temps"])
    ph_penalty = abs(payload.ph - heat_info["phs"][heat_info["ph_index"]]) / max(heat_info["phs"])
    rmsd = round(0.6 + temp_penalty * 1.4 + ph_penalty * 0.6, 2)
    hbonds = max(1, int(base_value * 5))

    proxy_value = mmgbsa_like({"dock_score": dock_score, "rmsd": rmsd, "hbonds": hbonds})
    
    # Blend the base value with the proxy value and RDKit value if available
    if rdkit_analysis and rdkit_heatmap:
        rdkit_value = rdkit_heatmap[heat_info["temp_index"]][heat_info["ph_index"]]
        
        if payload.force_rdkit:
            # When force_rdkit is True, heavily prioritize RDKit data
            print(f"Using RDKit-prioritized blending: rdkit_value={rdkit_value}")
            blended = round(min(0.99, 0.1 * base_value + 0.1 * proxy_value + 0.8 * rdkit_value), 3)
        else:
            # Standard blending
            print(f"Using standard blending with RDKit: rdkit_value={rdkit_value}")
            blended = round(min(0.99, 0.3 * base_value + 0.3 * proxy_value + 0.4 * rdkit_value), 3)
    else:
        # Use original blending if RDKit is not available
        print("RDKit data not available, using original blending")
        blended = round(min(0.99, 0.6 * base_value + 0.4 * proxy_value), 3)

    # Prepare the response
    details = {
        "dock_score": dock_score,
        "rmsd": rmsd,
        "hbonds": hbonds,
        "source": docking_result.get("source", "mock"),
        "base_grid": base_value,
    }
    
    # Add RDKit analysis if available
    if rdkit_analysis:
        details["rdkit_analysis"] = {
            "properties": rdkit_analysis["properties"],
            "stability": rdkit_analysis["stability"],
        }
        
        # Add a sample of the heatmap (just the row and column for the current temp/pH)
        if rdkit_heatmap:
            t_index = heat_info["temp_index"]
            p_index = heat_info["ph_index"]
            details["rdkit_heatmap"] = {
                "row": rdkit_heatmap[t_index],  # Values across pH at current temp
                "column": [row[p_index] for row in rdkit_heatmap],  # Values across temp at current pH
                "current_value": rdkit_heatmap[t_index][p_index],
            }
    
    result = {
        "value": blended,
        "details": details,
        "using_rdkit": rdkit_analysis is not None,
    }
    
    print(f"Returning result: {result}")
    return result


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
else:
    _LOGGER.warning(
        "Frontend build directory %s missing. Run `npm install` and `npm run build` inside frontend/.",
        FRONTEND_DIST,
    )
