# novel_compounds.py
import numpy as np
import pandas as pd
import random
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from itertools import combinations
import networkx as nx

def generate_smiles_variations(base_smiles, num_variations=10):
    """
    Generate SMILES variations using rule-based modifications
    """
    variations = []
    
    # Common functional groups and modifications
    functional_groups = {
        'methyl': 'C',
        'ethyl': 'CC', 
        'hydroxyl': 'O',
        'amino': 'N',
        'carboxyl': 'C(=O)O',
        'phenyl': 'c1ccccc1',
        'fluorine': 'F',
        'chlorine': 'Cl',
        'methoxy': 'OC'
    }
    
    # Ring systems to add
    rings = ['C1CCC1', 'C1CCCC1', 'C1CCCCC1', 'c1ccccc1', 'c1ccncc1']
    
    # Generate variations
    for i in range(num_variations):
        modified_smiles = base_smiles
        
        # Random modifications
        modification_type = random.choice(['add_group', 'add_ring', 'substitute'])
        
        if modification_type == 'add_group':
            group = random.choice(list(functional_groups.values()))
            # Simple concatenation (not chemically rigorous but demonstrates concept)
            modified_smiles = base_smiles + group
            
        elif modification_type == 'add_ring':
            ring = random.choice(rings)
            modified_smiles = base_smiles + ring
            
        elif modification_type == 'substitute':
            # Simple substitution examples
            substitutions = [
                ('C', 'N'), ('C', 'O'), ('CC', 'CCC'), 
                ('c', 'n'), ('O', 'S'), ('F', 'Cl')
            ]
            old, new = random.choice(substitutions)
            if old in modified_smiles:
                modified_smiles = modified_smiles.replace(old, new, 1)
        
        if modified_smiles and modified_smiles != base_smiles:
            variations.append(modified_smiles)
    
    return list(set(variations))  # Remove duplicates

def generate_fragments():
    """
    Generate common pharmaceutical fragments
    """
    fragments = {
        'Aromatic Rings': [
            'c1ccccc1',  # Benzene
            'c1ccncc1',  # Pyridine
            'c1ccc2ccccc2c1',  # Naphthalene
            'c1ccc2[nH]ccc2c1',  # Indole
            'c1cnc2ccccc2c1',  # Quinoline
        ],
        'Aliphatic Chains': [
            'C',         # Methyl
            'CC',        # Ethyl
            'CCC',       # Propyl
            'CCCC',      # Butyl
            'C(C)C',     # Isopropyl
        ],
        'Functional Groups': [
            'C(=O)O',    # Carboxylic acid
            'C(=O)N',    # Amide
            'S(=O)(=O)', # Sulfonyl
            'C(=O)',     # Ketone
            'N',         # Amino
            'O',         # Hydroxyl
        ],
        'Heterocycles': [
            'C1CCNCC1',  # Piperidine
            'C1CCOCC1',  # Morpholine
            'c1ncccc1',  # Pyridine
            'c1nnnn1',   # Tetrazole
            'C1CNC1',    # Azetidine
        ]
    }
    return fragments

def calculate_drug_score(smiles):
    """
    Calculate a simplified drug-likeness score
    """
    try:
        # Basic molecular analysis
        carbon_count = smiles.count('C') + smiles.count('c')
        nitrogen_count = smiles.count('N') + smiles.count('n')
        oxygen_count = smiles.count('O') + smiles.count('o')
        ring_count = smiles.count('1') + smiles.count('2')
        
        # Estimate molecular weight (very simplified)
        estimated_mw = carbon_count * 12 + nitrogen_count * 14 + oxygen_count * 16
        
        # Drug-likeness factors
        mw_score = 1.0 if 150 <= estimated_mw <= 500 else 0.5
        complexity_score = min(1.0, len(smiles) / 50)  # Prefer moderate complexity
        heteroatom_score = min(1.0, (nitrogen_count + oxygen_count) / 5)  # Some heteroatoms good
        ring_score = min(1.0, ring_count / 3)  # Some rings preferred
        
        # Overall score
        drug_score = (mw_score + complexity_score + heteroatom_score + ring_score) / 4
        
        return {
            'drug_score': drug_score,
            'estimated_mw': estimated_mw,
            'carbon_count': carbon_count,
            'nitrogen_count': nitrogen_count,
            'oxygen_count': oxygen_count,
            'ring_count': ring_count,
            'complexity': len(smiles)
        }
    except:
        return {
            'drug_score': 0.0,
            'estimated_mw': 0,
            'carbon_count': 0,
            'nitrogen_count': 0,
            'oxygen_count': 0,
            'ring_count': 0,
            'complexity': 0
        }

def optimize_for_property(base_smiles, target_property, iterations=20):
    """
    Simple property-based optimization using genetic algorithm concepts
    """
    current_smiles = base_smiles
    current_score = calculate_drug_score(current_smiles)
    
    optimization_history = [{
        'iteration': 0,
        'smiles': current_smiles,
        'score': current_score['drug_score'],
        'property_value': current_score.get(target_property, 0)
    }]
    
    for i in range(1, iterations + 1):
        # Generate variations
        variations = generate_smiles_variations(current_smiles, 5)
        
        if not variations:
            continue
            
        # Evaluate variations
        best_variation = current_smiles
        best_score = current_score['drug_score']
        
        for variation in variations:
            var_score = calculate_drug_score(variation)
            
            # Optimization criteria based on target property
            if target_property == 'drug_score':
                if var_score['drug_score'] > best_score:
                    best_variation = variation
                    best_score = var_score['drug_score']
                    current_score = var_score
            elif target_property == 'complexity':
                target_complexity = 30  # Target complexity
                if abs(var_score['complexity'] - target_complexity) < abs(current_score['complexity'] - target_complexity):
                    best_variation = variation
                    best_score = var_score['drug_score']
                    current_score = var_score
        
        # Update current best
        if best_variation != current_smiles:
            current_smiles = best_variation
        
        # Record history
        optimization_history.append({
            'iteration': i,
            'smiles': current_smiles,
            'score': current_score['drug_score'],
            'property_value': current_score.get(target_property, 0)
        })
    
    return current_smiles, optimization_history

def generate_focused_library(seed_compounds, library_size=50):
    """
    Generate a focused compound library around seed compounds
    """
    library = []
    
    for seed in seed_compounds:
        # Generate variations of each seed
        variations = generate_smiles_variations(seed, library_size // len(seed_compounds))
        
        for variation in variations:
            properties = calculate_drug_score(variation)
            
            library.append({
                'smiles': variation,
                'seed_compound': seed,
                'drug_score': properties['drug_score'],
                'estimated_mw': properties['estimated_mw'],
                'complexity': properties['complexity'],
                'heteroatoms': properties['nitrogen_count'] + properties['oxygen_count']
            })
    
    # Sort by drug score
    library.sort(key=lambda x: x['drug_score'], reverse=True)
    
    return library[:library_size]

def create_chemical_space_plot(compounds_data):
    """
    Create a 2D chemical space visualization
    """
    fig = go.Figure()
    
    # Extract data for plotting
    mw_values = [comp['estimated_mw'] for comp in compounds_data]
    complexity_values = [comp['complexity'] for comp in compounds_data]
    drug_scores = [comp['drug_score'] for comp in compounds_data]
    smiles_list = [comp['smiles'] for comp in compounds_data]
    
    # Create scatter plot
    fig.add_trace(go.Scatter(
        x=mw_values,
        y=complexity_values,
        mode='markers',
        marker=dict(
            size=10,
            color=drug_scores,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Drug Score"),
            opacity=0.7
        ),
        text=smiles_list,
        hovertemplate="<b>MW:</b> %{x}<br>" +
                     "<b>Complexity:</b> %{y}<br>" +
                     "<b>SMILES:</b> %{text}<br>" +
                     "<extra></extra>",
        name="Generated Compounds"
    ))
    
    fig.update_layout(
        title="AI-Generated Compound Chemical Space",
        xaxis_title="Estimated Molecular Weight (Da)",
        yaxis_title="Structural Complexity",
        width=800,
        height=600,
        showlegend=False
    )
    
    return fig

def scaffold_hopping(base_scaffold, num_hops=10):
    """
    Generate scaffold variations (simplified approach)
    """
    # Common scaffold transformations
    scaffold_replacements = {
        'c1ccccc1': ['c1ccncc1', 'c1ncccc1', 'C1CCCCC1'],  # Benzene to pyridine/cyclohexane
        'c1ccncc1': ['c1ccccc1', 'c1nccnc1', 'C1CCNCC1'],  # Pyridine variations
        'C1CCCCC1': ['c1ccccc1', 'C1CCNCC1', 'C1CCOCC1'],  # Cyclohexane variations
    }
    
    hops = []
    for original, replacements in scaffold_replacements.items():
        if original in base_scaffold:
            for replacement in replacements:
                hopped = base_scaffold.replace(original, replacement, 1)
                if hopped != base_scaffold:
                    hops.append(hopped)
    
    return hops[:num_hops]

def bioisostere_replacement(smiles):
    """
    Suggest bioisosteric replacements
    """
    bioisosteres = {
        'C(=O)O': ['C(=O)NH2', 'S(=O)(=O)NH2', 'C(=NOH)'],  # Carboxylic acid
        'C(=O)': ['S(=O)', 'C(=S)', 'C=N'],  # Ketone
        'NH2': ['OH', 'SH', 'NHCH3'],  # Amino group
        'F': ['Cl', 'OH', 'CH3'],  # Fluorine
        'c1ccccc1': ['c1ccncc1', 'c1ncccc1'],  # Benzene ring
    }
    
    replacements = []
    for original, alternatives in bioisosteres.items():
        if original in smiles:
            for alt in alternatives:
                replaced = smiles.replace(original, alt, 1)
                if replaced != smiles:
                    properties = calculate_drug_score(replaced)
                    replacements.append({
                        'smiles': replaced,
                        'replacement': f"{original} → {alt}",
                        'drug_score': properties['drug_score']
                    })
    
    return replacements
def analyze_molecular_fusion_feasibility(smiles_list):
    """
    Analyze if multiple SMILES can be combined into novel compounds
    """
    fusion_results = {
        'feasible_direct': [],
        'feasible_with_linkers': [],
        'fragment_combinations': [],
        'incompatible_pairs': [],
        'fusion_score': 0.0
    }
    
    if len(smiles_list) < 2:
        return fusion_results
    
    # Clean and validate SMILES
    valid_smiles = []
    for smiles in smiles_list:
        smiles = smiles.strip()
        if smiles and len(smiles) >= 2 and not any(x in smiles.upper() for x in ['RESULT:', 'SMILES:', 'INPUT']):
            valid_smiles.append(smiles)
    
    if len(valid_smiles) < 2:
        return fusion_results
    
    # Analyze each SMILES
    molecular_data = []
    for i, smiles in enumerate(valid_smiles):
        try:
            props = calculate_drug_score(smiles)
            molecular_data.append({
                'id': i,
                'smiles': smiles,
                'complexity': props.get('complexity', len(smiles)),
                'heteroatoms': props.get('heteroatoms', 0),
                'estimated_mw': props.get('estimated_mw', 200),
                'drug_score': props.get('drug_score', 0.5)
            })
        except:
            # Add default data for problematic SMILES
            molecular_data.append({
                'id': i,
                'smiles': smiles,
                'complexity': len(smiles),
                'heteroatoms': smiles.count('N') + smiles.count('O'),
                'estimated_mw': len(smiles) * 10,  # Rough estimate
                'drug_score': 0.5
            })
    
    # Try direct fusions
    from itertools import combinations
    for combo in combinations(molecular_data, 2):
        mol1, mol2 = combo
        
        # Simple concatenation
        direct_fusion = mol1['smiles'] + mol2['smiles']
        
        try:
            direct_props = calculate_drug_score(direct_fusion)
            direct_score = direct_props.get('drug_score', 0.0)
            direct_mw = direct_props.get('estimated_mw', len(direct_fusion) * 10)
        except:
            direct_score = 0.3
            direct_mw = len(direct_fusion) * 10
        
        # Add to results if reasonable
        if direct_score > 0.2 and direct_mw < 1000 and len(direct_fusion) < 100:
            fusion_results['feasible_direct'].append({
                'smiles': direct_fusion,
                'components': [mol1['smiles'], mol2['smiles']],
                'fusion_type': 'Direct',
                'drug_score': direct_score,
                'estimated_mw': direct_mw
            })
        
        # Try with linkers
        linkers = ['C', 'CC', 'O', 'N']
        for linker in linkers:
            linked_fusion = mol1['smiles'] + linker + mol2['smiles']
            
            try:
                linked_props = calculate_drug_score(linked_fusion)
                linked_score = linked_props.get('drug_score', 0.0)
                linked_mw = linked_props.get('estimated_mw', len(linked_fusion) * 10)
            except:
                linked_score = 0.4
                linked_mw = len(linked_fusion) * 10
            
            if linked_score > 0.3 and linked_mw < 800 and len(linked_fusion) < 80:
                fusion_results['feasible_with_linkers'].append({
                    'smiles': linked_fusion,
                    'components': [mol1['smiles'], mol2['smiles']],
                    'linker': linker,
                    'fusion_type': 'Linked',
                    'drug_score': linked_score,
                    'estimated_mw': linked_mw
                })
        
        # Check incompatibility
        combined_mw = mol1['estimated_mw'] + mol2['estimated_mw']
        if combined_mw > 1000:
            fusion_results['incompatible_pairs'].append({
                'mol1': mol1['smiles'],
                'mol2': mol2['smiles'],
                'reason': f'Combined MW too high: {combined_mw:.0f} Da',
                'combined_mw': combined_mw
            })
    
    # Calculate fusion score
    total_feasible = len(fusion_results['feasible_direct']) + len(fusion_results['feasible_with_linkers'])
    total_attempts = len(list(combinations(molecular_data, 2)))
    fusion_results['fusion_score'] = total_feasible / max(total_attempts, 1)
    
    return fusion_results

def generate_alternative_compounds_from_multiple(smiles_list, num_alternatives=20):
    """
    Generate alternative compounds when fusion isn't possible
    """
    alternatives = []
    
    if not smiles_list:
        return alternatives
    
    # Generate variations from each input
    for base_smiles in smiles_list:
        try:
            variations = generate_smiles_variations(base_smiles, num_alternatives // len(smiles_list))
            
            for var in variations[:5]:  # Limit per input
                try:
                    props = calculate_drug_score(var)
                    alternatives.append({
                        'smiles': var,
                        'source_base': base_smiles,
                        'drug_score': props.get('drug_score', 0.5),
                        'estimated_mw': props.get('estimated_mw', len(var) * 10),
                        'generation_type': 'Pattern Variation'
                    })
                except:
                    # Add with basic scoring
                    alternatives.append({
                        'smiles': var,
                        'source_base': base_smiles,
                        'drug_score': 0.5,
                        'estimated_mw': len(var) * 10,
                        'generation_type': 'Pattern Variation'
                    })
        except:
            continue
    
    # Simple fragment combinations
    all_fragments = []
    for smiles in smiles_list:
        fragments = extract_molecular_fragments(smiles)
        all_fragments.extend(fragments[:3])  # Limit fragments per molecule
    
    # Combine fragments
    from itertools import combinations
    for combo in combinations(set(all_fragments), 2):
        combined = ''.join(combo)
        if len(combined) < 50:  # Keep reasonable size
            try:
                props = calculate_drug_score(combined)
                alternatives.append({
                    'smiles': combined,
                    'source_fragments': combo,
                    'drug_score': props.get('drug_score', 0.4),
                    'estimated_mw': props.get('estimated_mw', len(combined) * 10),
                    'generation_type': 'Fragment Combination'
                })
            except:
                alternatives.append({
                    'smiles': combined,
                    'source_fragments': combo,
                    'drug_score': 0.4,
                    'estimated_mw': len(combined) * 10,
                    'generation_type': 'Fragment Combination'
                })
    
    # Sort and return best alternatives
    alternatives.sort(key=lambda x: x['drug_score'], reverse=True)
    return alternatives[:num_alternatives]

def extract_molecular_fragments(smiles):
    """
    Extract basic molecular fragments
    """
    fragments = []
    
    # Basic patterns
    if 'C1=CC=CC=C1' in smiles:  # Benzene
        fragments.append('C1=CC=CC=C1')
    if 'C1=CC=NC=C1' in smiles:  # Pyridine
        fragments.append('C1=CC=NC=C1')
    
    # Simple functional groups
    basic_fragments = ['C', 'CC', 'CCC', 'O', 'N', 'C=O', 'C(=O)O']
    for frag in basic_fragments:
        if frag in smiles:
            fragments.append(frag)
    
    return fragments[:5]  # Limit number of fragments

