import numpy as np
import plotly.graph_objects as go
import streamlit as st

def create_real_3d_structure(smiles):
    """
    Generate chemically accurate 3D molecular structure using RDKit
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.Chem import rdMolDescriptors
        
        # 1. Parse SMILES into molecule object
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid SMILES string")
        
        # 2. Add hydrogens (essential for realistic structure)
        mol = Chem.AddHs(mol)
        
        # 3. Generate 3D coordinates using ETKDG algorithm
        embed_result = AllChem.EmbedMolecule(
            mol, 
            randomSeed=42,                    # Reproducible results
            useExpTorsionAnglePrefs=True,     # Use experimental torsion data
            useBasicKnowledge=True,           # Use chemical knowledge
            enforceChirality=True,            # Maintain stereochemistry
            useRandomCoords=False,            # Don't use random starting coords
            maxAttempts=100                   # Try multiple conformations
        )
        
        if embed_result != 0:
            # If embedding fails, try without experimental preferences
            AllChem.EmbedMolecule(mol, randomSeed=42, maxAttempts=1000)
        
        # 4. Optimize geometry using MMFF94 force field
        try:
            # Try MMFF94 first (more accurate)
            optimize_result = AllChem.MMFFOptimizeMolecule(
                mol, 
                maxIters=1000,
                mmffVariant='MMFF94s'
            )
        except:
            # Fall back to UFF if MMFF94 fails
            AllChem.UFFOptimizeMolecule(mol, maxIters=1000)
        
        # 5. Extract atomic coordinates and properties
        conf = mol.GetConformer()
        atoms = []
        positions = []
        atom_properties = []
        
        for atom in mol.GetAtoms():
            atoms.append(atom.GetSymbol())
            pos = conf.GetAtomPosition(atom.GetIdx())
            positions.append([pos.x, pos.y, pos.z])
            
            # Store additional atom properties
            atom_properties.append({
                'symbol': atom.GetSymbol(),
                'atomic_num': atom.GetAtomicNum(),
                'formal_charge': atom.GetFormalCharge(),
                'hybridization': str(atom.GetHybridization()),
                'is_aromatic': atom.GetIsAromatic()
            })
        
        positions = np.array(positions)
        
        # 6. Extract bond information with types
        bonds = []
        for bond in mol.GetBonds():
            begin_idx = bond.GetBeginAtomIdx()
            end_idx = bond.GetEndAtomIdx()
            bond_type = bond.GetBondType()
            bond_order = bond.GetBondTypeAsDouble()
            is_aromatic = bond.GetIsAromatic()
            
            bonds.append({
                'begin': begin_idx,
                'end': end_idx,
                'type': str(bond_type),
                'order': bond_order,
                'aromatic': is_aromatic
            })
        
        # 7. Calculate molecular properties
        molecular_props = {
            'molecular_weight': rdMolDescriptors.CalcExactMolWt(mol),
            'formula': rdMolDescriptors.CalcMolFormula(mol),
            'num_atoms': mol.GetNumAtoms(),
            'num_bonds': mol.GetNumBonds(),
            'num_rings': rdMolDescriptors.CalcNumRings(mol)
        }
        
        return {
            'atoms': atoms,
            'positions': positions,
            'bonds': bonds,
            'atom_properties': atom_properties,
            'molecular_props': molecular_props,
            'molecule': mol,
            'valid': True,
            'method': 'RDKit'
        }
        
    except ImportError:
        return {'valid': False, 'error': 'RDKit not installed', 'method': 'fallback'}
    except Exception as e:
        return {'valid': False, 'error': str(e), 'method': 'fallback'}

def get_atom_color(atom_symbol):
    """
    Professional CPK color scheme for atoms
    """
    colors = {
        'H': '#FFFFFF',    # White
        'C': '#909090',    # Gray  
        'N': '#3050F8',    # Blue
        'O': '#FF0D0D',    # Red
        'S': '#FFFF30',    # Yellow
        'P': '#FF8000',    # Orange
        'F': '#90E050',    # Light Green
        'Cl': '#1FF01F',   # Green
        'Br': '#A62929',   # Brown
        'I': '#940094',    # Purple
        'He': '#D9FFFF',   # Cyan
        'Li': '#CC80FF',   # Violet
        'B': '#FFB5B5',    # Pink
        'Ne': '#B3E3F5',   # Light Blue
        'Na': '#AB5CF2',   # Blue Violet
        'Mg': '#8AFF00',   # Green
        'Al': '#BFA6A6',   # Dark Gray
        'Si': '#F0C8A0',   # Golden
        'Ar': '#80D1E3',   # Cyan
        'K': '#8F40D4',    # Violet
        'Ca': '#3DFF00',   # Green
    }
    return colors.get(atom_symbol, '#FF69B4')  # Pink for unknown

def get_atom_size(atom_symbol, base_size=1.0):
    """
    Realistic atom sizes based on van der Waals radii
    """
    sizes = {
        'H': 8 * base_size,
        'C': 12 * base_size,
        'N': 11 * base_size, 
        'O': 10 * base_size,
        'S': 16 * base_size,
        'P': 15 * base_size,
        'F': 9 * base_size,
        'Cl': 14 * base_size,
        'Br': 16 * base_size,
        'I': 18 * base_size
    }
    return sizes.get(atom_symbol, 12 * base_size)

def validate_3d_structure(structure_data):
    """
    Validate the quality of 3D molecular structure
    """
    if not structure_data['valid']:
        return {'valid': False, 'errors': [structure_data.get('error', 'Unknown error')]}
    
    positions = structure_data['positions']
    bonds = structure_data['bonds']
    
    validation_results = {
        'valid': True,
        'warnings': [],
        'bond_lengths': [],
        'bond_angles': [],
        'quality_score': 0
    }
    
    # Check bond lengths
    for bond in bonds:
        pos1 = positions[bond['begin']]
        pos2 = positions[bond['end']]
        distance = np.linalg.norm(pos1 - pos2)
        validation_results['bond_lengths'].append(distance)
        
        # Typical bond length ranges (Angstroms)
        if bond['order'] == 1.0:  # Single bond
            if distance < 0.8 or distance > 2.2:
                validation_results['warnings'].append(f"Unusual single bond length: {distance:.2f} Å")
        elif bond['order'] == 2.0:  # Double bond
            if distance < 1.0 or distance > 1.6:
                validation_results['warnings'].append(f"Unusual double bond length: {distance:.2f} Å")
    
    # Calculate quality score
    avg_bond_length = np.mean(validation_results['bond_lengths'])
    if 1.2 <= avg_bond_length <= 1.8:
        validation_results['quality_score'] += 50
    
    if len(validation_results['warnings']) == 0:
        validation_results['quality_score'] += 30
    
    if structure_data['method'] == 'RDKit':
        validation_results['quality_score'] += 20
    
    return validation_results

def create_enhanced_3d_plot(smiles, atom_size=1.2, bond_width=6, show_hydrogens=True, background='Dark'):
    """
    Create enhanced 3D molecular plot with real chemistry
    """
    # Try to get real 3D structure
    structure = create_real_3d_structure(smiles)
    
    if structure['valid']:
        # Use REAL chemically accurate coordinates
        atoms = structure['atoms']
        positions = structure['positions']
        bonds = structure['bonds']
        
        # Filter hydrogens if requested
        if not show_hydrogens:
            non_h_indices = [i for i, atom in enumerate(atoms) if atom != 'H']
            atoms = [atoms[i] for i in non_h_indices]
            positions = positions[non_h_indices]
            
            # Update bond indices
            filtered_bonds = []
            index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(non_h_indices)}
            
            for bond in bonds:
                if bond['begin'] in index_map and bond['end'] in index_map:
                    filtered_bonds.append({
                        'begin': index_map[bond['begin']],
                        'end': index_map[bond['end']],
                        'type': bond['type'],
                        'order': bond['order'],
                        'aromatic': bond['aromatic']
                    })
            bonds = filtered_bonds
        
        method_text = "✅ Real 3D Structure (RDKit)"
        
    else:
        # Fallback to simplified method
        st.warning(f"⚠️ Using simplified 3D: {structure.get('error', 'RDKit unavailable')}")
        return create_fallback_3d_plot(smiles, atom_size, bond_width, background)
    
    # Create the plot
    fig = go.Figure()
    
    # Add atoms
    colors = [get_atom_color(atom) for atom in atoms]
    sizes = [get_atom_size(atom, atom_size) for atom in atoms]
    
    fig.add_trace(go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        mode='markers',
        marker=dict(
            size=sizes,
            color=colors,
            opacity=0.95,
            line=dict(width=1, color='black')
        ),
        text=atoms,
        name="Atoms",
        hovertemplate="<b>%{text}</b><br>" +
                     "Position: (%{x:.2f}, %{y:.2f}, %{z:.2f})<br>" +
                     "<extra></extra>",
        showlegend=False
    ))
    
    # Add bonds with proper styling
    for bond in bonds:
        begin_pos = positions[bond['begin']]
        end_pos = positions[bond['end']]
        
        # Bond styling based on type
        if bond['aromatic']:
            bond_color = '#FF6B6B'  # Red for aromatic
            line_width = bond_width + 2
        elif bond['order'] == 2.0:
            bond_color = '#4ECDC4'  # Teal for double
            line_width = bond_width + 1
        elif bond['order'] == 3.0:
            bond_color = '#45B7D1'  # Blue for triple
            line_width = bond_width + 2
        else:
            bond_color = '#404040'  # Gray for single
            line_width = bond_width
        
        fig.add_trace(go.Scatter3d(
            x=[begin_pos[0], end_pos[0], None],
            y=[begin_pos[1], end_pos[1], None],
            z=[begin_pos[2], end_pos[2], None],
            mode='lines',
            line=dict(color=bond_color, width=line_width),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    # Professional layout
    bg_colors = {
        "Dark": "rgba(30,30,30,1)",
        "Light": "rgba(240,240,240,1)",
        "Black": "rgba(0,0,0,1)", 
        "White": "rgba(255,255,255,1)"
    }
    
    fig.update_layout(
        title=f"Real 3D Structure: {len(atoms)} atoms, {len(bonds)} bonds",
        scene=dict(
            xaxis_title="X (Å)",
            yaxis_title="Y (Å)",
            zaxis_title="Z (Å)",
            bgcolor=bg_colors.get(background, "rgba(30,30,30,1)"),
            aspectmode='cube',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
        ),
        width=900,
        height=650,
        margin=dict(l=0, r=0, b=0, t=50),
        paper_bgcolor=bg_colors.get(background, "rgba(30,30,30,1)")
    )
    
    return fig, structure

def create_fallback_3d_plot(smiles, atom_size, bond_width, background):
    """
    Fallback method when RDKit is not available
    """
    # Your existing simplified method here
    st.info("💡 Install RDKit for chemically accurate 3D structures: pip install rdkit")
    
    # Simple atom parsing
    atoms = []
    for char in smiles:
        if char.isupper():
            atoms.append(char)
    
    if not atoms:
        atoms = ['C', 'C', 'O']
    
    # Random coordinates with constraints
    n_atoms = len(atoms)
    np.random.seed(hash(smiles) % 1000)
    positions = np.random.normal(0, 1.5, (n_atoms, 3))
    
    # Create simple plot
    fig = go.Figure()
    
    colors = [get_atom_color(atom) for atom in atoms]
    sizes = [get_atom_size(atom, atom_size) for atom in atoms]
    
    fig.add_trace(go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1], 
        z=positions[:, 2],
        mode='markers',
        marker=dict(size=sizes, color=colors, opacity=0.9),
        text=atoms,
        name="Atoms"
    ))
    
    # Simple bonds
    for i in range(len(atoms)-1):
        fig.add_trace(go.Scatter3d(
            x=[positions[i, 0], positions[i+1, 0], None],
            y=[positions[i, 1], positions[i+1, 1], None],
            z=[positions[i, 2], positions[i+1, 2], None],
            mode='lines',
            line=dict(color='gray', width=bond_width),
            showlegend=False
        ))
    
    bg_colors = {
        "Dark": "rgba(30,30,30,1)",
        "Light": "rgba(240,240,240,1)",
        "Black": "rgba(0,0,0,1)",
        "White": "rgba(255,255,255,1)"
    }
    
    fig.update_layout(
        title="Simplified 3D Structure (Install RDKit for accuracy)",
        scene=dict(
            bgcolor=bg_colors.get(background, "rgba(30,30,30,1)"),
            aspectmode='cube'
        ),
        width=900,
        height=650,
        paper_bgcolor=bg_colors.get(background, "rgba(30,30,30,1)")
    )
    
    return fig, {'valid': False, 'method': 'simplified'}