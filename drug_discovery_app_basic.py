import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="🧬 AI Drug Discovery Platform",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("🧬 AI-Powered Drug Discovery Platform")
st.markdown("### 🔬 Predict toxicity and analyze molecules using Graph Neural Networks")

# Load your model results
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("test_predictions_probs.csv")
        return df
    except:
        st.error("Please run your GNN model first to generate test_predictions_probs.csv")
        return None

df = load_data()

if df is not None:
    # Sidebar for navigation
    st.sidebar.title("🔬 Navigation")
    page = st.sidebar.selectbox(
        "Choose Analysis Type:",
        ["🏠 Dashboard", "🧪 Molecule Analyzer", "📊 Dataset Explorer", "🎯 Risk Predictor"]
    )
    
    # Calculate AUCs for all tasks
    @st.cache_data
    def calculate_aucs():
        task_aucs = []
        for i in range(12):
            task_col = f'task_{i}'
            true_col = f'true_task_{i}'
            if task_col in df.columns and true_col in df.columns:
                valid_mask = ~np.isnan(df[true_col])
                if valid_mask.sum() > 5:
                    try:
                        auc = roc_auc_score(df[true_col][valid_mask], df[task_col][valid_mask])
                        task_aucs.append(auc)
                    except:
                        task_aucs.append(0.5)
                else:
                    task_aucs.append(0.5)
            else:
                task_aucs.append(0.5)
        return task_aucs
    
    task_aucs = calculate_aucs()
    mean_auc = np.mean(task_aucs)
    
    # Main dashboard
    if page == "🏠 Dashboard":
        st.header("📊 Model Performance Dashboard")
        
        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("🎯 Mean AUC Score", f"{mean_auc:.3f}", f"+{(mean_auc-0.5)*100:.1f}%")
        with col2:
            st.metric("🧪 Molecules Tested", f"{len(df):,}")
        with col3:
            st.metric("🔬 Toxicity Tests", "12")
        with col4:
            best_auc = max(task_aucs)
            st.metric("⭐ Best Performance", f"{best_auc:.3f}")
        
        # Performance visualization
        st.subheader("📈 Per-Task Performance")
        
        fig = px.bar(
            x=[f'Task {i+1}' for i in range(len(task_aucs))],
            y=task_aucs,
            title="AUC Scores Across Toxicity Tests",
            color=task_aucs,
            color_continuous_scale="viridis",
            labels={'x': 'Toxicity Test', 'y': 'AUC Score'}
        )
        fig.update_layout(height=500)
        fig.add_hline(y=0.8, line_dash="dash", line_color="green", 
                      annotation_text="Excellent (0.8)")
        fig.add_hline(y=0.7, line_dash="dash", line_color="orange", 
                      annotation_text="Good (0.7)")
        st.plotly_chart(fig, use_container_width=True)
        
        # Success message
        if mean_auc > 0.8:
            st.success(f"🎉 Outstanding Performance! Your model achieves {mean_auc:.1%} accuracy - this is research-level quality!")
        elif mean_auc > 0.7:
            st.info(f"👍 Great Performance! Your model achieves {mean_auc:.1%} accuracy - very good for drug discovery!")
        else:
            st.warning(f"📈 Room for improvement. Current accuracy: {mean_auc:.1%}")
    
    elif page == "🧪 Molecule Analyzer":
        st.header("🧪 Individual Molecule Analysis")
        
        # Molecule selector
        molecule_idx = st.slider("Select Molecule to Analyze:", 0, len(df)-1, 0)
        
        # Get molecule data
        mol_data = df.iloc[molecule_idx]
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("🔬 Toxicity Profile")
            
            # Create toxicity radar chart
            toxicity_scores = [mol_data[f'task_{i}'] for i in range(12)]
            categories = [
                'Nuclear Receptor 1', 'Nuclear Receptor 2', 'Aryl Hydrocarbon', 'Aromatase',
                'Estrogen Receptor', 'ER Binding', 'PPAR-gamma', 'Antioxidant Response',
                'DNA Damage', 'Heat Shock', 'Mitochondrial', 'p53 Pathway'
            ]
            
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=toxicity_scores,
                theta=categories,
                fill='toself',
                name='Toxicity Score',
                line_color='red',
                fillcolor='rgba(255,0,0,0.1)'
            ))
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 1])
                ),
                showlegend=False,
                title=f"Molecule #{molecule_idx} Toxicity Profile",
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("⚠️ Risk Assessment")
            
            avg_toxicity = np.mean(toxicity_scores)
            max_toxicity = max(toxicity_scores)
            
            # Risk level
            if avg_toxicity < 0.1:
                st.success(f"✅ *LOW RISK COMPOUND*")
                st.success(f"Average Toxicity: {avg_toxicity:.3f}")
                st.info("💊 Suitable for drug development")
            elif avg_toxicity < 0.3:
                st.warning(f"⚠️ *MODERATE RISK COMPOUND*")
                st.warning(f"Average Toxicity: {avg_toxicity:.3f}")
                st.info("🔬 Requires further testing")
            else:
                st.error(f"🚨 *HIGH RISK COMPOUND*")
                st.error(f"Average Toxicity: {avg_toxicity:.3f}")
                st.info("❌ Not suitable for drug development")
            
            # Highest risk areas
            st.subheader("🎯 Key Risk Areas")
            risk_data = list(zip(categories, toxicity_scores))
            risk_data.sort(key=lambda x: x[1], reverse=True)
            
            for i, (category, score) in enumerate(risk_data[:3]):
                if score > 0.5:
                    st.write(f"🔴 *{category}*: {score:.3f}")
                elif score > 0.2:
                    st.write(f"🟡 *{category}*: {score:.3f}")
                else:
                    st.write(f"🟢 *{category}*: {score:.3f}")
    
    elif page == "📊 Dataset Explorer":
        st.header("📊 Dataset Analysis")
        
        # Overall statistics
        col1, col2, col3 = st.columns(3)
        
        # Calculate statistics
        avg_toxicities = []
        for idx in range(len(df)):
            scores = [df[f'task_{i}'].iloc[idx] for i in range(12)]
            avg_toxicities.append(np.mean(scores))
        
        safe_molecules = sum(1 for avg in avg_toxicities if avg < 0.1)
        moderate_molecules = sum(1 for avg in avg_toxicities if 0.1 <= avg < 0.3)
        risky_molecules = sum(1 for avg in avg_toxicities if avg >= 0.3)
        
        with col1:
            st.metric("🟢 Safe Compounds", safe_molecules, f"{safe_molecules/len(df)*100:.1f}%")
        with col2:
            st.metric("🟡 Moderate Risk", moderate_molecules, f"{moderate_molecules/len(df)*100:.1f}%")
        with col3:
            st.metric("🔴 High Risk", risky_molecules, f"{risky_molecules/len(df)*100:.1f}%")
        
        # Distribution visualization
        fig = px.histogram(
            x=avg_toxicities,
            nbins=30,
            title="Distribution of Average Toxicity Scores",
            labels={'x': 'Average Toxicity Score', 'y': 'Number of Molecules'},
            color_discrete_sequence=['skyblue']
        )
        fig.add_vline(x=0.1, line_dash="dash", line_color="green", annotation_text="Safe Threshold")
        fig.add_vline(x=0.3, line_dash="dash", line_color="red", annotation_text="High Risk Threshold")
        st.plotly_chart(fig, use_container_width=True)
        
        # Top performers
        st.subheader("🏆 Best & Worst Performers")
        
        df_with_avg = df.copy()
        df_with_avg['avg_toxicity'] = avg_toxicities
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("🟢 *Safest Molecules*")
            safest = df_with_avg.nsmallest(10, 'avg_toxicity')[['avg_toxicity']]
            safest.index.name = 'Molecule ID'
            safest.columns = ['Avg Toxicity']
            st.dataframe(safest.style.format({'Avg Toxicity': '{:.4f}'}))
        
        with col2:
            st.write("🔴 *Highest Risk Molecules*")
            riskiest = df_with_avg.nlargest(10, 'avg_toxicity')[['avg_toxicity']]
            riskiest.index.name = 'Molecule ID'
            riskiest.columns = ['Avg Toxicity']
            st.dataframe(riskiest.style.format({'Avg Toxicity': '{:.4f}'}))
    
    elif page == "🎯 Risk Predictor":
        st.header("🎯 Custom Risk Assessment")
        st.write("Upload molecule data or enter custom values for toxicity prediction")
        
        # Input section
        st.subheader("📝 Input Custom Molecule Data")
        
        # For now, let's use sliders for each toxicity test
        st.write("Adjust the toxicity scores for each test (0 = safe, 1 = toxic):")
        
        custom_scores = []
        test_names = [
            'Nuclear Receptor 1', 'Nuclear Receptor 2', 'Aryl Hydrocarbon', 'Aromatase',
            'Estrogen Receptor', 'ER Binding', 'PPAR-gamma', 'Antioxidant Response',
            'DNA Damage', 'Heat Shock', 'Mitochondrial', 'p53 Pathway'
        ]
        
        for i, name in enumerate(test_names):
            score = st.slider(f"{name}", 0.0, 1.0, 0.1, 0.01, key=f"custom_{i}")
            custom_scores.append(score)
        
        # Analysis
        avg_custom = np.mean(custom_scores)
        
        if st.button("🔍 Analyze Custom Molecule"):
            col1, col2 = st.columns(2)
            
            with col1:
                # Radar chart for custom molecule
                fig = go.Figure()
                fig.add_trace(go.Scatterpolar(
                    r=custom_scores,
                    theta=test_names,
                    fill='toself',
                    name='Custom Molecule',
                    line_color='blue',
                    fillcolor='rgba(0,0,255,0.1)'
                ))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    title="Custom Molecule Toxicity Profile"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Risk assessment
                if avg_custom < 0.1:
                    st.success("✅ *LOW RISK* - Suitable for drug development")
                elif avg_custom < 0.3:
                    st.warning("⚠️ *MODERATE RISK* - Requires additional testing")
                else:
                    st.error("🚨 *HIGH RISK* - Not recommended for development")
                
                st.metric("Average Toxicity", f"{avg_custom:.3f}")
                st.metric("Max Risk Test", f"{max(custom_scores):.3f}")

# Instructions
st.sidebar.markdown("---")
st.sidebar.markdown("### 📋 Instructions:")
st.sidebar.markdown("1. 🏠 View model performance")
st.sidebar.markdown("2. 🧪 Analyze individual molecules")
st.sidebar.markdown("3. 📊 Explore dataset patterns")
st.sidebar.markdown("4. 🎯 Test custom molecules")

st.sidebar.markdown("### 🔄 Next Phase:")
st.sidebar.markdown("- SMILES input support")
st.sidebar.markdown("- Molecule drawing interface")
st.sidebar.markdown("- Novel compound generation")