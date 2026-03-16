import streamlit as st
import joblib
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, Crippen, AllChem, DataStructs, Draw
import numpy as np
import os
import pubchempy as pcp

# ================== LOAD MODELS ==================
REG_MODEL_PATH = "random_forest_pIC50_regressor.pkl"
CLF_MODEL_PATH = "Randomforest _model.pkl"

reg_model = joblib.load(REG_MODEL_PATH)
clf_model = joblib.load(CLF_MODEL_PATH)

# ================== HELPERS ==================
def smiles_to_fingerprint(smiles, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    arr = np.zeros((1,))
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def get_compound_name(smiles):
    """Fetch compound name from PubChem if available, else return formula"""
    try:
        c = pcp.get_compounds(smiles, 'smiles')
        if c and c[0].iupac_name:
            return c[0].iupac_name.capitalize()
        elif c and c[0].synonyms:
            return c[0].synonyms[0]
        else:
            mol = Chem.MolFromSmiles(smiles)
            return Chem.MolToFormula(mol) if mol else "Unknown Compound"
    except:
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToFormula(mol) if mol else "Unknown Compound"

def draw_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return Draw.MolToImage(mol, size=(300, 300))
    return None

def calculate_druglikeness_violations(mol):
    """Stricter version of Lipinski + TPSA & rotatable bonds"""
    mol_weight = Descriptors.MolWt(mol)
    logP = Crippen.MolLogP(mol)
    HBA = Lipinski.NumHAcceptors(mol)
    HBD = Lipinski.NumHDonors(mol)
    TPSA = Descriptors.TPSA(mol)
    rot_bonds = Lipinski.NumRotatableBonds(mol)

    violations = sum([
        mol_weight > 500,
        logP > 5,
        HBA > 10,
        HBD > 5,
        TPSA > 140,
        rot_bonds > 10
    ])
    return violations, mol_weight, logP, HBA, HBD, TPSA, rot_bonds

def interpret_results(pIC50, violations):
    """Stricter potency & drug-likeness interpretation"""
    if pIC50 >= 7 and violations == 0:
        return "🟢 Highly potent and drug-like — strong lead candidate."
    elif 6 <= pIC50 < 7 and violations <= 1:
        return "🟡 Potent but may need slight optimization."
    elif pIC50 < 6 and violations == 0:
        return "⚠️ Low potency but drug-like — may require structural modification."
    elif violations > 0 and pIC50 >= 6:
        return "⚠️ Potent but violates drug-likeness — optimization needed."
    else:
        return "🔴 Low potency and not drug-like — unlikely to be a good lead."

def predict_properties(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, None, None, None, None, None, None, None, None

    fp = smiles_to_fingerprint(smiles, n_bits=2048)
    if fp is None:
        return None, None, None, None, None, None, None, None, None, None
    X = fp.reshape(1, -1)

    pIC50 = reg_model.predict(X)[0]
    activity = clf_model.predict(X)[0]

    violations, mol_weight, logP, HBA, HBD, TPSA, rot_bonds = calculate_druglikeness_violations(mol)

    return pIC50, activity, violations, mol_weight, logP, HBA, HBD, TPSA, rot_bonds, smiles

def save_result(compound_name, smiles, pIC50, activity, violations, mol_weight, logP, HBA, HBD, TPSA, rot_bonds):
    result_file = "compound_history.csv"
    new_data = pd.DataFrame([{
        "Compound_Name": compound_name,
        "SMILES": smiles,
        "Predicted_pIC50": pIC50,
        "Predicted_Activity": activity,
        "Druglikeness_Violations": violations,
        "Mol_Weight": mol_weight,
        "LogP": logP,
        "HBA": HBA,
        "HBD": HBD,
        "TPSA": TPSA,
        "Rotatable_Bonds": rot_bonds
    }])
    if os.path.exists(result_file):
        old_data = pd.read_csv(result_file)
        final_data = pd.concat([old_data, new_data], ignore_index=True)
    else:
        final_data = new_data
    final_data.to_csv(result_file, index=False)

# ================== STREAMLIT UI ==================
st.set_page_config(page_title="🌿 Phytochemical Predictor", layout="wide")
st.sidebar.title("🌱 Navigation")
page = st.sidebar.radio("Go to", ["🔬 Single Prediction", "📂 Batch Screening", "📜 History"])

st.title("🌿 Phytochemical Bioactivity & Drug-Likeness Predictor")
st.markdown("Predict **bioactivity (pIC50)**, **activity class**, and **drug-likeness** of phytochemicals with stricter interpretation and visualization.")

# ---------------- SINGLE PREDICTION ----------------
if page == "🔬 Single Prediction":
    col1, col2 = st.columns([1,2])
    with col1:
        st.subheader("Input Compound")
        smiles_input = st.text_input("Enter SMILES string", "CCCCCCCC")  # default octane (bad drug)
        if st.button("🔍 Predict"):
            if smiles_input.strip() == "":
                st.warning("Please enter a SMILES string.")
            else:
                compound_name = get_compound_name(smiles_input)
                pIC50, activity, violations, mol_weight, logP, HBA, HBD, TPSA, rot_bonds, smiles = predict_properties(smiles_input)
                if pIC50 is None:
                    st.error("❌ Invalid SMILES string.")
                else:
                    save_result(compound_name, smiles, pIC50, activity, violations, mol_weight, logP, HBA, HBD, TPSA, rot_bonds)
                    with col2:
                        st.subheader("🔎 Prediction Results")
                        st.success(f"**Compound:** {compound_name}")
                        img = draw_molecule(smiles_input)
                        if img:
                            st.image(img, caption=compound_name, use_column_width=False)

                        st.metric("Predicted pIC50", f"{pIC50:.3f}")
                        st.metric("Predicted Activity", activity)
                        st.metric("Drug-likeness Violations", violations)

                        st.write("**Descriptors**")
                        st.write(f"- Molecular Weight: {mol_weight:.2f}")
                        st.write(f"- LogP: {logP:.2f}")
                        st.write(f"- HBA: {HBA}")
                        st.write(f"- HBD: {HBD}")
                        st.write(f"- TPSA: {TPSA:.2f}")
                        st.write(f"- Rotatable Bonds: {rot_bonds}")

                        # --- Interpretation ---
                        st.markdown("### 🧠 Interpretation")
                        st.info(interpret_results(pIC50, violations))

# ---------------- BATCH SCREENING ----------------
elif page == "📂 Batch Screening":
    st.subheader("Upload CSV with SMILES for batch screening")
    uploaded_file = st.file_uploader("Upload CSV (must contain 'SMILES' column)", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        results = []
        for _, row in df.iterrows():
            smiles = row["SMILES"]
            compound_name = get_compound_name(smiles)
            pIC50, activity, violations, mol_weight, logP, HBA, HBD, TPSA, rot_bonds, smiles = predict_properties(smiles)
            if pIC50:
                results.append([compound_name, smiles, pIC50, activity, violations, mol_weight, logP, HBA, HBD, TPSA, rot_bonds])
        results_df = pd.DataFrame(results, columns=["Compound_Name","SMILES","Predicted_pIC50","Predicted_Activity",
                                                    "Druglikeness_Violations","Mol_Weight","LogP","HBA","HBD","TPSA","Rotatable_Bonds"])
        st.dataframe(results_df)
        for _, row in results_df.iterrows():
            save_result(row["Compound_Name"], row["SMILES"], row["Predicted_pIC50"], row["Predicted_Activity"],
                        row["Druglikeness_Violations"], row["Mol_Weight"], row["LogP"], row["HBA"], row["HBD"], row["TPSA"], row["Rotatable_Bonds"])
        st.download_button("📥 Download Results", results_df.to_csv(index=False), "batch_screening_results.csv", "text/csv")

# ---------------- HISTORY ----------------
elif page == "📜 History":
    st.subheader("📜 Compound Prediction History")
    if os.path.exists("compound_history.csv"):
        history = pd.read_csv("compound_history.csv")
        st.dataframe(history)
        st.download_button("📥 Download History", history.to_csv(index=False), "compound_history.csv", "text/csv")
    else:
        st.info("No history available yet.")

st.markdown("---")
st.markdown("Made with ❤️ by [AKINYANMODI OLUWASEUN IFS/20/4959]")
st.markdown("Data and models are for educational purposes only. Not for clinical use.")