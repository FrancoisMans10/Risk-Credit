# ============================================================================
# APPLICATION STREAMLIT - ANALYSE DE PRÊTS BANCAIRES AVEC GMM
# Projet: Machine Learning en Finance
# Auteur: FRANCOIS MANSARE & MARCELLIN SOUKROUMDE
# ============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, 
                           accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, roc_curve)
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
import warnings
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="Bank Loan Analysis - GMM",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS professionnel avec thème bleu
st.markdown("""
    <style>
    /* Fond général gris clair élégant */
    .main {
        background: linear-gradient(135deg, #f0f4f8 0%, #e6f0ff 100%);
    }
    
    .stApp {
        background: linear-gradient(135deg, #f0f4f8 0%, #e6f0ff 100%);
    }
    
    /* Block containers */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        background-color: transparent;
    }
    
    /* Titres avec thème bleu */
    h1 {
        color: #1e3a8a !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-weight: 800;
        border-bottom: 4px solid #2563eb;
        padding-bottom: 15px;
        margin-bottom: 30px;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
    }
    
    h2 {
        color: #1e40af !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-weight: 700;
        margin-top: 40px;
        margin-bottom: 20px;
        border-left: 6px solid #3b82f6;
        padding-left: 15px;
        background-color: rgba(219, 234, 254, 0.3);
        padding: 12px 15px;
        border-radius: 0 8px 8px 0;
        box-shadow: 0 2px 6px rgba(37, 99, 235, 0.1);
    }
    
    h3 {
        color: #1d4ed8 !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-weight: 600;
        margin-top: 25px;
        margin-bottom: 15px;
        padding-left: 8px;
        border-left: 3px solid #60a5fa;
        background-color: rgba(219, 234, 254, 0.2);
        padding: 8px 12px;
        border-radius: 0 4px 4px 0;
    }
    
    /* Sidebar avec style moderne bleu */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #f0f9ff 100%);
        border-right: 2px solid #bfdbfe;
    }
    
    section[data-testid="stSidebar"] > div {
        background-color: transparent;
    }
    
    /* Métriques avec style carte bleue */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #ffffff 0%, #eff6ff 100%);
        padding: 22px;
        border-radius: 12px;
        border: 2px solid #dbeafe;
        box-shadow: 0 4px 8px rgba(37, 99, 235, 0.1), 0 2px 4px rgba(37, 99, 235, 0.06);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 16px rgba(37, 99, 235, 0.12), 0 4px 8px rgba(37, 99, 235, 0.08);
        border-color: #3b82f6;
    }
    
    div[data-testid="stMetric"] label {
        color: #374151;
        font-weight: 700;
        font-size: 14px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #1d4ed8;
        font-size: 34px;
        font-weight: 800;
    }
    
    /* DataFrames stylisés */
    .dataframe {
        background-color: white;
        border: 2px solid #dbeafe;
        border-radius: 10px;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.05);
    }
    
    .dataframe thead tr th {
        background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%);
        color: white !important;
        font-weight: 700;
        padding: 14px;
        font-size: 14px;
    }
    
    .dataframe tbody tr:hover {
        background-color: #f0f9ff !important;
    }
    
    .dataframe tbody td {
        color: #1f2937 !important;
        font-weight: 500;
        padding: 12px !important;
    }
    
    /* Boutons modernes bleus */
    .stButton>button {
        background: linear-gradient(135deg, #1d4ed8 0%, #3b82f6 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 14px 32px;
        font-weight: 700;
        font-size: 16px;
        box-shadow: 0 4px 8px rgba(29, 78, 216, 0.3);
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #1e40af 0%, #2563eb 100%);
        box-shadow: 0 6px 16px rgba(29, 78, 216, 0.4);
        transform: translateY(-2px);
        color: white !important;
    }
    
    /* Tabs stylisés bleus */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: rgba(255, 255, 255, 0.8);
        padding: 8px;
        border-radius: 10px;
        border: 1px solid #dbeafe;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: white;
        border-radius: 8px;
        padding: 12px 28px;
        font-weight: 700;
        color: #4b5563;
        border: 2px solid #dbeafe;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #eff6ff;
        border-color: #93c5fd;
        color: #1d4ed8;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #1d4ed8 0%, #3b82f6 100%);
        color: white !important;
        border-color: #1d4ed8;
        box-shadow: 0 4px 8px rgba(29, 78, 216, 0.2);
    }
    
    /* Messages d'alerte stylisés */
    .stSuccess {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        border-left: 6px solid #059669;
        padding: 18px;
        border-radius: 8px;
        box-shadow: 0 4px 8px rgba(5, 150, 105, 0.15);
        color: #064e3b !important;
        font-weight: 600;
    }
    
    .stWarning {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        border-left: 6px solid #d97706;
        padding: 18px;
        border-radius: 8px;
        box-shadow: 0 4px 8px rgba(217, 119, 6, 0.15);
        color: #78350f !important;
        font-weight: 600;
    }
    
    .stInfo {
        background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
        border-left: 6px solid #2563eb;
        padding: 18px;
        border-radius: 8px;
        box-shadow: 0 4px 8px rgba(37, 99, 235, 0.15);
        color: #1e3a8a !important;
        font-weight: 600;
    }
    
    .stError {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        border-left: 6px solid #dc2626;
        padding: 18px;
        border-radius: 8px;
        box-shadow: 0 4px 8px rgba(220, 38, 38, 0.15);
        color: #7f1d1d !important;
        font-weight: 600;
    }
    
    /* File uploader */
    .stFileUploader {
        background-color: white;
        padding: 24px;
        border-radius: 12px;
        border: 3px dashed #93c5fd;
        box-shadow: 0 4px 8px rgba(37, 99, 235, 0.05);
        transition: all 0.3s ease;
    }
    
    .stFileUploader:hover {
        border-color: #3b82f6;
        background-color: #f0f9ff;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: white;
        border-radius: 8px;
        border: 2px solid #dbeafe;
        font-weight: 700;
        color: #1f2937;
        font-size: 16px;
    }
    
    .streamlit-expanderHeader:hover {
        background-color: #f8fafc;
        border-color: #93c5fd;
    }
    
    /* Text */
    .stMarkdown p, .stMarkdown li {
        color: #374151 !important;
        line-height: 1.6;
    }
    
    .stMarkdown strong {
        color: #1e3a8a !important;
    }
    
    /* Amélioration des selects et dropdowns */
    .stSelectbox, .stMultiselect {
        background-color: white;
        border-radius: 6px;
    }
    
    /* Sliders */
    .stSlider [data-testid="stThumbValue"] {
        color: #1d4ed8 !important;
        font-weight: 700;
    }
    
    /* Texte dans la sidebar */
    .css-1d391kg p, .css-1d391kg li {
        color: #1f2937 !important;
    }
    
    /* Cards effect */
    div[data-testid="column"] {
        background-color: transparent;
        padding: 12px;
    }
    
    /* Progress bar bleue */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #1d4ed8 0%, #3b82f6 100%);
        box-shadow: 0 2px 4px rgba(29, 78, 216, 0.3);
    }
    
    /* Spinner bleu */
    .stSpinner > div {
        border-top-color: #3b82f6;
        border-width: 3px;
    }
    
    /* Divider */
    hr {
        margin: 40px 0;
        border: 0;
        border-top: 3px solid #bfdbfe;
        opacity: 0.8;
    }
    
    /* Titre WORKFLOW DU PROJET dans la sidebar */
    section[data-testid="stSidebar"] h2 {
        color: #1e3a8a !important;
        font-size: 1.5rem;
        border-left: 6px solid #3b82f6;
        padding: 10px 15px;
        margin-top: 20px;
        margin-bottom: 15px;
        background: linear-gradient(90deg, rgba(59, 130, 246, 0.1) 0%, rgba(59, 130, 246, 0.05) 100%) !important;
    }
    
    /* Sous-titres des étapes dans la sidebar */
    section[data-testid="stSidebar"] h3 {
        color: #374151 !important;
        font-size: 1.2rem;
        margin-top: 15px;
        margin-bottom: 10px;
        padding: 8px 12px;
        background: rgba(255, 255, 255, 0.9) !important;
        border-left: 4px solid #60a5fa;
    }
    
    /* Correction pour le texte de la page d'accueil */
    .stMarkdown h3:contains("Objectif du Projet"),
    .stMarkdown h3:contains("Workflow de l'Application"),
    .stMarkdown h3:contains("Pour Commencer") {
        color: #1e3a8a !important;
        background: linear-gradient(90deg, rgba(59, 130, 246, 0.1) 0%, rgba(59, 130, 246, 0.05) 100%) !important;
        padding: 12px 16px !important;
        border-radius: 8px !important;
        border-left: 4px solid #3b82f6 !important;
        margin-top: 25px !important;
        margin-bottom: 15px !important;
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================================================
# FONCTIONS AUXILIAIRES
# ============================================================================

def manual_smote(X, y, target_ratio=1.0, random_state=42):
    """Implémentation manuelle de SMOTE pour équilibrer les classes"""
    np.random.seed(random_state)
    class_0 = X[y == 0]
    class_1 = X[y == 1]
    n_majority = len(class_0)
    n_minority = len(class_1)
    n_synthetic = int(n_majority * target_ratio) - n_minority
    
    if n_synthetic <= 0:
        return X, y
    
    synthetic_samples = []
    for _ in range(n_synthetic):
        idx = np.random.choice(len(class_1), 2, replace=True)
        sample1 = class_1[idx[0]]
        sample2 = class_1[idx[1]]
        alpha = np.random.random()
        synthetic = alpha * sample1 + (1 - alpha) * sample2
        synthetic_samples.append(synthetic)
    
    X_resampled = np.vstack([X, np.array(synthetic_samples)])
    y_resampled = np.concatenate([y, np.ones(n_synthetic)])
    
    return X_resampled, y_resampled

def preprocess_input_data(input_df, scaler):
    """Prétraite les données d'entrée comme les données d'entraînement"""
    input_scaled = scaler.transform(input_df)
    return input_scaled

# ============================================================================
# INITIALISATION SESSION STATE
# ============================================================================

if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'preprocessing_done' not in st.session_state:
    st.session_state.preprocessing_done = False
if 'gmm_trained' not in st.session_state:
    st.session_state.gmm_trained = False
if 'df' not in st.session_state:
    st.session_state.df = None
if 'feature_importance' not in st.session_state:
    st.session_state.feature_importance = None
if 'model_interpretation' not in st.session_state:
    st.session_state.model_interpretation = None

# ============================================================================
# FONCTIONS D'AFFICHAGE DES ONGLETS
# ============================================================================

def show_data_exploration():
    """Onglet 1: Exploration des données"""
    st.header("Exploration des Données")
    
    df = st.session_state.df
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Nombre de Clients", f"{len(df):,}")
    with col2:
        st.metric("Nombre de Variables", df.shape[1])
    with col3:
        st.metric("Valeurs Manquantes", df.isnull().sum().sum())
    with col4:
        acceptance_rate = (df['Personal Loan'].sum() / len(df)) * 100
        st.metric("Taux d'Acceptation", f"{acceptance_rate:.1f}%")
    
    st.markdown("---")
    
    st.subheader("Aperçu du Dataset")
    st.dataframe(df.head(20), use_container_width=True, height=400)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribution de la Variable Cible")
        target_counts = df['Personal Loan'].value_counts()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.bar(['Refus (0)', 'Acceptation (1)'], target_counts.values, 
                     color=['#3b82f6', '#ef4444'], edgecolor='white', linewidth=2)
        ax.set_ylabel('Nombre de Clients', fontsize=12, fontweight='bold')
        ax.set_title('Distribution de Personal Loan', fontsize=14, fontweight='bold', pad=15)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_facecolor('#f8f9fc')
        fig.patch.set_facecolor('#f8f9fc')
        
        for bar, val in zip(bars, target_counts.values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 50,
                   f'{val:,}\n({val/len(df)*100:.1f}%)',
                   ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.subheader("Statistiques Descriptives")
        st.dataframe(df.describe().round(2), use_container_width=True, height=400)

def show_eda():
    """Onglet 2: Analyse exploratoire approfondie"""
    st.header("Analyse Exploratoire Approfondie")
    
    df = st.session_state.df
    
    st.subheader("Analyse des Corrélations")
    
    correlations = df.corr()['Personal Loan'].sort_values(ascending=False)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("Variables les Plus Corrélées:")
        corr_df = pd.DataFrame({
            'Variable': correlations[1:8].index,
            'Corrélation': correlations[1:8].values
        })
        st.dataframe(corr_df.style.format({'Corrélation': '{:.4f}'}), 
                    use_container_width=True, height=300)
    
    with col2:
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#f8f9fc')
        ax.set_facecolor('#ffffff')
        colors = ['#10b981' if x > 0 else '#ef4444' for x in correlations[1:].values]
        correlations[1:].plot(kind='barh', ax=ax, color=colors, edgecolor='white', linewidth=1.5)
        ax.set_xlabel('Coefficient de Corrélation', fontsize=12, fontweight='bold')
        ax.set_title('Corrélations avec Personal Loan', fontsize=14, fontweight='bold', pad=15)
        ax.axvline(x=0, color='#1a202c', linewidth=1.5)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        plt.tight_layout()
        st.pyplot(fig)
    
    st.markdown("---")
    
    st.subheader("Distributions par Catégorie")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.patch.set_facecolor('#f8f9fc')
    
    # Income
    df.boxplot(column='Income', by='Personal Loan', ax=axes[0, 0])
    axes[0, 0].set_title('Revenu vs Personal Loan', fontsize=12, fontweight='bold', pad=10)
    axes[0, 0].set_xlabel('Personal Loan')
    axes[0, 0].set_ylabel('Revenu (K$)')
    axes[0, 0].set_facecolor('#ffffff')
    plt.sca(axes[0, 0])
    plt.xticks([1, 2], ['Non', 'Oui'])
    
    # CCAvg
    df.boxplot(column='CCAvg', by='Personal Loan', ax=axes[0, 1])
    axes[0, 1].set_title('Dépenses Carte de Crédit vs Personal Loan', fontsize=12, fontweight='bold', pad=10)
    axes[0, 1].set_xlabel('Personal Loan')
    axes[0, 1].set_ylabel('CCAvg (K$)')
    axes[0, 1].set_facecolor('#ffffff')
    plt.sca(axes[0, 1])
    plt.xticks([1, 2], ['Non', 'Oui'])
    
    # Age
    df.boxplot(column='Age', by='Personal Loan', ax=axes[0, 2])
    axes[0, 2].set_title('Âge vs Personal Loan', fontsize=12, fontweight='bold', pad=10)
    axes[0, 2].set_xlabel('Personal Loan')
    axes[0, 2].set_ylabel('Âge')
    axes[0, 2].set_facecolor('#ffffff')
    plt.sca(axes[0, 2])
    plt.xticks([1, 2], ['Non', 'Oui'])
    
    # Education
    pd.crosstab(df['Education'], df['Personal Loan']).plot(
        kind='bar', ax=axes[1, 0], color=['#3b82f6', '#ef4444'], edgecolor='white', linewidth=1.5
    )
    axes[1, 0].set_title('Niveau Éducation vs Personal Loan', fontsize=12, fontweight='bold', pad=10)
    axes[1, 0].set_xlabel('Niveau Éducation')
    axes[1, 0].set_ylabel('Nombre de Clients')
    axes[1, 0].legend(['Non', 'Oui'], title='Personal Loan')
    axes[1, 0].set_xticklabels(['1', '2', '3'], rotation=0)
    axes[1, 0].set_facecolor('#ffffff')
    
    # Family
    pd.crosstab(df['Family'], df['Personal Loan']).plot(
        kind='bar', ax=axes[1, 1], color=['#3b82f6', '#ef4444'], edgecolor='white', linewidth=1.5
    )
    axes[1, 1].set_title('Taille Famille vs Personal Loan', fontsize=12, fontweight='bold', pad=10)
    axes[1, 1].set_xlabel('Taille de la Famille')
    axes[1, 1].set_ylabel('Nombre de Clients')
    axes[1, 1].legend(['Non', 'Oui'], title='Personal Loan')
    axes[1, 1].set_facecolor('#ffffff')
    
    # CD Account
    pd.crosstab(df['CD Account'], df['Personal Loan']).plot(
        kind='bar', ax=axes[1, 2], color=['#3b82f6', '#ef4444'], edgecolor='white', linewidth=1.5
    )
    axes[1, 2].set_title('CD Account vs Personal Loan', fontsize=12, fontweight='bold', pad=10)
    axes[1, 2].set_xlabel('CD Account')
    axes[1, 2].set_ylabel('Nombre de Clients')
    axes[1, 2].legend(['Non', 'Oui'], title='Personal Loan')
    axes[1, 2].set_xticklabels(['Non', 'Oui'], rotation=0)
    axes[1, 2].set_facecolor('#ffffff')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("---")
    
    st.subheader("Matrice de Corrélation Complète")
    
    fig, ax = plt.subplots(figsize=(14, 11))
    fig.patch.set_facecolor('#f8f9fc')
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
               fmt='.2f', square=True, linewidths=1.5, ax=ax, 
               cbar_kws={"shrink": 0.8}, annot_kws={'size': 9})
    ax.set_title('Matrice de Corrélation', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    st.pyplot(fig)

def show_gmm_results():
    """Onglet 3: Résultats du modèle GMM"""
    st.header("Résultats du Modèle GMM")
    
    if not st.session_state.gmm_trained:
        st.warning("Veuillez d'abord entraîner le modèle GMM dans la barre latérale.")
        return
    
    y_test = st.session_state.y_test
    y_pred_gmm = st.session_state.y_pred_gmm
    y_prob_gmm = st.session_state.y_prob_gmm
    
    # Métriques
    acc_gmm = accuracy_score(y_test, y_pred_gmm)
    prec_gmm = precision_score(y_test, y_pred_gmm)
    rec_gmm = recall_score(y_test, y_pred_gmm)
    f1_gmm = f1_score(y_test, y_pred_gmm)
    auc_gmm = roc_auc_score(y_test, y_prob_gmm)
    
    st.subheader("Principe du Gaussian Mixture Model")
    st.markdown("""
    Le GMM est un modèle probabiliste génératif qui modélise les données comme un mélange de distributions gaussiennes.
    
    **Approche utilisée:**
    - Entraînement d'un GMM pour la classe 0 (refus de prêt)
    - Entraînement d'un GMM pour la classe 1 (acceptation de prêt)
    - Classification basée sur la comparaison des vraisemblances (likelihoods)
    """)
    
    st.markdown("---")
    
    st.subheader("Métriques de Performance")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Accuracy", f"{acc_gmm:.4f}")
    with col2:
        st.metric("Precision", f"{prec_gmm:.4f}")
    with col3:
        st.metric("Recall", f"{rec_gmm:.4f}")
    with col4:
        st.metric("F1-Score", f"{f1_gmm:.4f}")
    with col5:
        st.metric("AUC", f"{auc_gmm:.4f}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Matrice de Confusion")
        cm_gmm = confusion_matrix(y_test, y_pred_gmm)
        
        fig, ax = plt.subplots(figsize=(8, 7))
        fig.patch.set_facecolor('#f8f9fc')
        sns.heatmap(cm_gmm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   square=True, linewidths=3, linecolor='white',
                   cbar_kws={"shrink": 0.8}, 
                   annot_kws={'size': 18, 'weight': 'bold'})
        ax.set_title(f'Matrice de Confusion - GMM\nF1-Score: {f1_gmm:.4f}', 
                    fontsize=14, fontweight='bold', pad=15)
        ax.set_ylabel('Vraie Classe', fontsize=13, fontweight='bold')
        ax.set_xlabel('Classe Prédite', fontsize=13, fontweight='bold')
        ax.set_xticklabels(['Refus (0)', 'Acceptation (1)'], fontsize=11)
        ax.set_yticklabels(['Refus (0)', 'Acceptation (1)'], fontsize=11)
        plt.tight_layout()
        st.pyplot(fig)
        
        st.markdown(f"""
        **Interprétation:**
        - True Negatives (TN): {cm_gmm[0,0]}
        - False Positives (FP): {cm_gmm[0,1]}
        - False Negatives (FN): {cm_gmm[1,0]}
        - True Positives (TP): {cm_gmm[1,1]}
        """)
    
    with col2:
        st.subheader("Courbe ROC")
        fpr_gmm, tpr_gmm, _ = roc_curve(y_test, y_prob_gmm)
        
        fig, ax = plt.subplots(figsize=(8, 7))
        fig.patch.set_facecolor('#f8f9fc')
        ax.set_facecolor('#ffffff')
        ax.plot(fpr_gmm, tpr_gmm, linewidth=3, label=f'GMM (AUC = {auc_gmm:.4f})', 
               color='#3b82f6', marker='o', markersize=4, markevery=50)
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Aléatoire (AUC = 0.50)', alpha=0.4)
        ax.fill_between(fpr_gmm, tpr_gmm, alpha=0.15, color='#3b82f6')
        ax.set_xlabel('Taux de Faux Positifs (FPR)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Taux de Vrais Positifs (TPR)', fontsize=13, fontweight='bold')
        ax.set_title('Courbe ROC - GMM', fontsize=14, fontweight='bold', pad=15)
        ax.legend(loc='lower right', fontsize=11, frameon=True, shadow=True)
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        plt.tight_layout()
        st.pyplot(fig)
    
    st.markdown("---")
    
    st.subheader("Rapport de Classification Détaillé")
    report = classification_report(y_test, y_pred_gmm, 
                                   target_names=['Refus de Prêt', 'Acceptation de Prêt'], 
                                   output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.format('{:.4f}'), use_container_width=True, height=250)

def show_model_comparison():
    """Onglet 4: Comparaison de modèles"""
    st.header("Comparaison de Modèles")
    
    if not st.session_state.gmm_trained:
        st.warning("Veuillez d'abord entraîner le modèle GMM.")
        return
    
    st.subheader("Sélection des Modèles à Comparer")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        compare_lr = st.checkbox("Logistic Regression", value=True)
        compare_rf = st.checkbox("Random Forest", value=True)
    
    with col2:
        compare_gb = st.checkbox("Gradient Boosting", value=True)
        compare_svm = st.checkbox("Support Vector Machine", value=True)
    
    with col3:
        compare_nb = st.checkbox("Naive Bayes", value=True)
        compare_dt = st.checkbox("Decision Tree", value=True)
    
    if st.button("Lancer la Comparaison", key='compare_btn'):
        with st.spinner("Entraînement des modèles sélectionnés..."):
            X_train_balanced = st.session_state.X_train_balanced
            y_train_balanced = st.session_state.y_train_balanced
            X_test_scaled = st.session_state.X_test_scaled
            y_test = st.session_state.y_test
            
            all_results = {}
            
            # GMM (déjà entraîné)
            all_results['GMM'] = {
                'accuracy': accuracy_score(y_test, st.session_state.y_pred_gmm),
                'precision': precision_score(y_test, st.session_state.y_pred_gmm),
                'recall': recall_score(y_test, st.session_state.y_pred_gmm),
                'f1': f1_score(y_test, st.session_state.y_pred_gmm),
                'auc': roc_auc_score(y_test, st.session_state.y_prob_gmm),
                'y_pred': st.session_state.y_pred_gmm,
                'y_prob': st.session_state.y_prob_gmm
            }
            
            # Entraîner les modèles sélectionnés
            models_to_train = {}
            
            if compare_lr:
                models_to_train['Logistic Regression'] = LogisticRegression(random_state=42, max_iter=1000)
            if compare_rf:
                models_to_train['Random Forest'] = RandomForestClassifier(n_estimators=100, random_state=42)
            if compare_gb:
                models_to_train['Gradient Boosting'] = GradientBoostingClassifier(n_estimators=100, random_state=42)
            if compare_svm:
                models_to_train['SVM'] = SVC(kernel='rbf', probability=True, random_state=42)
            if compare_nb:
                models_to_train['Naive Bayes'] = GaussianNB()
            if compare_dt:
                models_to_train['Decision Tree'] = DecisionTreeClassifier(random_state=42, max_depth=10)
            
            progress_bar = st.progress(0)
            total_models = len(models_to_train)
            
            for idx, (name, model) in enumerate(models_to_train.items()):
                model.fit(X_train_balanced, y_train_balanced)
                y_pred = model.predict(X_test_scaled)
                y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else y_pred
                
                all_results[name] = {
                    'accuracy': accuracy_score(y_test, y_pred),
                    'precision': precision_score(y_test, y_pred),
                    'recall': recall_score(y_test, y_pred),
                    'f1': f1_score(y_test, y_pred),
                    'auc': roc_auc_score(y_test, y_prob),
                    'y_pred': y_pred,
                    'y_prob': y_prob
                }
                
                progress_bar.progress((idx + 1) / total_models)
            
            st.session_state.comparison_results = all_results
        
        st.success("Comparaison terminée!")
    
    if 'comparison_results' in st.session_state:
        all_results = st.session_state.comparison_results
        y_test = st.session_state.y_test
        
        # Tableau comparatif
        comparison_data = []
        for model_name, results in all_results.items():
            comparison_data.append({
                'Modèle': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1'],
                'AUC': results['auc']
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('F1-Score', ascending=False).reset_index(drop=True)
        df_comparison.insert(0, 'Rang', range(1, len(df_comparison) + 1))
        
        st.markdown("---")
        st.subheader("Tableau Comparatif des Performances")
        
        # Highlight GMM row
        def highlight_gmm(row):
            if row['Modèle'] == 'GMM':
                return ['background-color: #fef3c7; font-weight: bold'] * len(row)
            return [''] * len(row)
        
        styled_df = df_comparison.style.apply(highlight_gmm, axis=1).format({
            'Accuracy': '{:.4f}',
            'Precision': '{:.4f}',
            'Recall': '{:.4f}',
            'F1-Score': '{:.4f}',
            'AUC': '{:.4f}'
        })
        
        st.dataframe(styled_df, use_container_width=True, height=400)
        
        gmm_rank = df_comparison[df_comparison['Modèle'] == 'GMM']['Rang'].values[0]
        st.info(f"Position du GMM: {gmm_rank} sur {len(df_comparison)} modèles")
        
        st.markdown("---")
        
        # Visualisations comparatives
        st.subheader("Visualisations Comparatives")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(10, 8))
            fig.patch.set_facecolor('#f8f9fc')
            ax.set_facecolor('#ffffff')
            colors = ['#f59e0b' if model == 'GMM' else '#3b82f6' for model in df_comparison['Modèle']]
            bars = ax.barh(df_comparison['Modèle'], df_comparison['F1-Score'], 
                          color=colors, edgecolor='white', linewidth=2)
            ax.set_xlabel('F1-Score', fontsize=13, fontweight='bold')
            ax.set_title('F1-Score par Modèle', fontsize=15, fontweight='bold', pad=15)
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            ax.set_xlim([0.5, 1.0])
            
            for i, (bar, val) in enumerate(zip(bars, df_comparison['F1-Score'])):
                ax.text(val - 0.02, i, f'{val:.4f}', va='center', ha='right', 
                       fontweight='bold', fontsize=10, color='white')
            
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(10, 8))
            fig.patch.set_facecolor('#f8f9fc')
            ax.set_facecolor('#ffffff')
            
            for model_name, results in all_results.items():
                fpr, tpr, _ = roc_curve(y_test, results['y_prob'])
                
                if model_name == 'GMM':
                    ax.plot(fpr, tpr, label=f'{model_name} (AUC={results["auc"]:.4f})',
                           linewidth=3, linestyle='--', color='#f59e0b')
                else:
                    ax.plot(fpr, tpr, label=f'{model_name} (AUC={results["auc"]:.4f})',
                           linewidth=2, alpha=0.7)
            
            ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Aléatoire', alpha=0.3)
            ax.set_xlabel('Taux de Faux Positifs', fontsize=13, fontweight='bold')
            ax.set_ylabel('Taux de Vrais Positifs', fontsize=13, fontweight='bold')
            ax.set_title('Courbes ROC - Comparaison', fontsize=15, fontweight='bold', pad=15)
            ax.legend(loc='lower right', fontsize=9)
            ax.grid(True, alpha=0.2, linestyle='--')
            plt.tight_layout()
            st.pyplot(fig)
        
        st.markdown("---")
        
        # Matrices de confusion
        st.subheader("Matrices de Confusion")
        
        n_models = len(all_results)
        n_cols = 3
        n_rows = (n_models + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        fig.patch.set_facecolor('#f8f9fc')
        axes = axes.flatten() if n_models > 1 else [axes]
        
        for idx, (model_name, results) in enumerate(all_results.items()):
            cm = confusion_matrix(y_test, results['y_pred'])
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       square=True, linewidths=2, linecolor='white',
                       cbar=False, annot_kws={'size': 14, 'weight': 'bold'})
            
            title_color = '#f59e0b' if model_name == 'GMM' else '#3b82f6'
            axes[idx].set_title(f'{model_name}\nF1={results["f1"]:.4f}', 
                              fontsize=13, fontweight='bold', color=title_color, pad=10)
            axes[idx].set_ylabel('Vraie Classe', fontsize=10)
            axes[idx].set_xlabel('Classe Prédite', fontsize=10)
        
        for idx in range(len(all_results), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        st.pyplot(fig)

def show_final_report():
    """Onglet 5: Rapport final"""
    st.header("Rapport Final")
    
    if not st.session_state.gmm_trained:
        st.warning("Veuillez entraîner le GMM et effectuer une comparaison avant de générer le rapport.")
        return
    
    if 'comparison_results' not in st.session_state:
        st.warning("Veuillez effectuer une comparaison de modèles avant de générer le rapport.")
        return
    
    all_results = st.session_state.comparison_results
    y_test = st.session_state.y_test
    
    # Calculer les statistiques
    comparison_data = []
    for model_name, results in all_results.items():
        comparison_data.append({
            'Modèle': model_name,
            'F1-Score': results['f1'],
            'Accuracy': results['accuracy'],
            'AUC': results['auc']
        })
    
    df_comparison = pd.DataFrame(comparison_data).sort_values('F1-Score', ascending=False).reset_index(drop=True)
    
    best_model = df_comparison.iloc[0]
    gmm_row = df_comparison[df_comparison['Modèle'] == 'GMM'].iloc[0]
    gmm_rank = df_comparison[df_comparison['Modèle'] == 'GMM'].index[0] + 1
    
    st.subheader("Résumé Exécutif")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### Meilleur Modèle")
        st.success(f"**{best_model['Modèle']}**")
        st.write(f"F1-Score: **{best_model['F1-Score']:.4f}**")
        st.write(f"Accuracy: **{best_model['Accuracy']:.4f}**")
        st.write(f"AUC: **{best_model['AUC']:.4f}**")
    
    with col2:
        st.markdown("### Modèle GMM")
        st.warning(f"**Rang: {gmm_rank}/{len(df_comparison)}**")
        st.write(f"F1-Score: **{gmm_row['F1-Score']:.4f}**")
        st.write(f"Accuracy: **{gmm_row['Accuracy']:.4f}**")
        st.write(f"AUC: **{gmm_row['AUC']:.4f}**")
    
    with col3:
        st.markdown("### Dataset")
        df = st.session_state.df
        st.info(f"**{len(df):,} Clients**")
        st.write(f"Acceptation: **{(df['Personal Loan'].sum()/len(df)*100):.1f}%**")
        st.write(f"Variables: **{df.shape[1]}**")
    
    st.markdown("---")
    
    st.subheader("Conclusions Principales")
    
    st.markdown(f"""
    ### Performance Globale
    
    Sur {len(df_comparison)} modèles testés, les résultats montrent que:
    
    - **Modèle le plus performant:** {best_model['Modèle']} avec un F1-Score de {best_model['F1-Score']:.4f}
    - **Position du GMM:** {gmm_rank}ème position avec un F1-Score de {gmm_row['F1-Score']:.4f}
    - **Écart avec le meilleur:** {(best_model['F1-Score'] - gmm_row['F1-Score']):.4f} points de F1-Score
    
    ### Analyse du GMM
    
    **Points Forts:**
    - Approche probabiliste claire et interprétable
    - Modélisation explicite des distributions de classes
    - AUC élevé ({gmm_row['AUC']:.4f}) indiquant une bonne capacité discriminante
    - Recommandé pour l'interprétabilité et l'analyse de la distribution des données
    
    **Limitations:**
    - Performance inférieure aux modèles ensemblistes (Random Forest, Gradient Boosting)
    - Hypothèse de distribution gaussienne potentiellement limitante
    - Approche générative vs discriminative moins adaptée à la classification pure
    
    ### Recommandations
    
    **Pour la Production:**
    - Utiliser {best_model['Modèle']} pour maximiser la performance prédictive
    - Implémenter une validation régulière des performances
    - Surveiller les métriques de Precision et Recall selon les objectifs métier
    
    **Pour l'Analyse:**
    - Le GMM reste pertinent pour comprendre la structure des données
    - Utile pour la détection d'anomalies et l'analyse de clusters
    - Recommandé dans un contexte pédagogique pour comprendre les approches probabilistes
    
    **Améliorations Futures:**
    - Optimisation des hyperparamètres via GridSearch
    - Feature Engineering pour créer de nouvelles variables pertinentes
    - Ensemble methods combinant plusieurs modèles
    - Analyse coûts-bénéfices pour optimiser selon les objectifs business
    """)
    
    st.markdown("---")
    
    st.subheader("Tableau Récapitulatif Final")
    st.dataframe(df_comparison.style.format({
        'F1-Score': '{:.4f}',
        'Accuracy': '{:.4f}',
        'AUC': '{:.4f}'
    }), use_container_width=True, height=400)
    
    st.markdown("---")
    
    # Bouton d'export
    if st.button("Télécharger le Rapport (CSV)", key='download_report'):
        csv = df_comparison.to_csv(index=False)
        st.download_button(
            label="Télécharger",
            data=csv,
            file_name='rapport_comparaison_modeles.csv',
            mime='text/csv'
        )

def show_prediction_interface():
    """Onglet 6: Prédiction d'éligibilité au crédit"""
    st.header("Prédiction d'Éligibilité au Crédit")
    
    if not st.session_state.gmm_trained:
        st.warning("Veuillez d'abord entraîner le modèle GMM pour utiliser cette fonctionnalité.")
        return
    
    st.markdown("""
    ### Utilisation du modèle GMM pour la prédiction
    Cette prédiction utilise les poids des composantes gaussiennes du modèle GMM entraîné pour calculer la probabilité d'acceptation.
    
    **Principe :** Le modèle compare la vraisemblance de vos données par rapport aux distributions des clients acceptés (classe 1) et refusés (classe 0).
    """)
    
    # Récupérer les modèles GMM
    gmm_0 = st.session_state.gmm_0
    gmm_1 = st.session_state.gmm_1
    
    with st.expander("Configuration du modèle GMM utilisé"):
        st.write(f"**GMM Classe 0 (Refus) :** {gmm_0.n_components} composantes")
        st.write(f"**GMM Classe 1 (Acceptation) :** {gmm_1.n_components} composantes")
        
        col_w1, col_w2 = st.columns(2)
        with col_w1:
            st.write("**Poids des composantes - Classe 0 :**")
            for i, weight in enumerate(gmm_0.weights_):
                st.write(f"  Composante {i+1}: {weight:.3f}")
        
        with col_w2:
            st.write("**Poids des composantes - Classe 1 :**")
            for i, weight in enumerate(gmm_1.weights_):
                st.write(f"  Composante {i+1}: {weight:.3f}")
    
    st.markdown("---")
    
    # Formulaire de saisie
    st.subheader("Informations du Client")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Démographiques")
        age = st.slider("Âge", 18, 80, 35, key='pred_age')
        experience = st.slider("Expérience professionnelle (années)", 0, 40, 10, key='pred_exp')
        education = st.selectbox("Niveau d'Éducation", 
                               options=[1, 2, 3],
                               format_func=lambda x: {1: "Undergrad", 2: "Graduate", 3: "Professional"}[x],
                               key='pred_edu')
        family = st.slider("Taille de la Famille", 1, 10, 2, key='pred_fam')
    
    with col2:
        st.markdown("#### Financières")
        income = st.number_input("Revenu Annuel (K$)", min_value=0.0, max_value=1000.0, value=50.0, step=1.0, key='pred_inc')
        ccavg = st.number_input("Dépenses Moyennes Carte de Crédit (K$)", min_value=0.0, max_value=20.0, value=2.0, step=0.1, key='pred_cc')
        mortgage = st.number_input("Hypothèque (K$)", min_value=0.0, max_value=1000.0, value=0.0, step=10.0, key='pred_mort')
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("#### Comptes Bancaires")
        securities_account = st.selectbox("Compte de Titres", options=[0, 1], 
                                         format_func=lambda x: "Oui" if x == 1 else "Non",
                                         key='pred_sec')
        cd_account = st.selectbox("Compte de Dépôt à Terme", options=[0, 1],
                                 format_func=lambda x: "Oui" if x == 1 else "Non",
                                 key='pred_cd')
    
    with col4:
        st.markdown("#### Habitudes Bancaires")
        online = st.selectbox("Utilise les services en ligne", options=[0, 1],
                            format_func=lambda x: "Oui" if x == 1 else "Non",
                            key='pred_onl')
        creditcard = st.selectbox("Carte de Crédit de la banque", options=[0, 1],
                                 format_func=lambda x: "Oui" if x == 1 else "Non",
                                 key='pred_ccard')
    
    st.markdown("---")
    
    # Bouton de prédiction
    if st.button("Prédire l'éligibilité avec le modèle GMM", type="primary", use_container_width=True):
        with st.spinner("Calcul des vraisemblances avec les composantes GMM..."):
            # Créer un DataFrame avec les données d'entrée
            input_data = pd.DataFrame({
                'Age': [age],
                'Experience': [experience],
                'Income': [income],
                'Family': [family],
                'CCAvg': [ccavg],
                'Education': [education],
                'Mortgage': [mortgage],
                'Securities Account': [securities_account],
                'CD Account': [cd_account],
                'Online': [online],
                'CreditCard': [creditcard]
            })
            
            # Récupérer le scaler
            scaler = st.session_state.scaler
            
            # Standardiser les données d'entrée
            input_scaled = scaler.transform(input_data)
            
            # Calculer les log-vraisemblances avec TOUTES LES COMPOSANTES GMM
            log_likelihood_0 = gmm_0.score_samples(input_scaled)
            log_likelihood_1 = gmm_1.score_samples(input_scaled)
            
            # Calculer les vraisemblances
            likelihood_0 = np.exp(log_likelihood_0)
            likelihood_1 = np.exp(log_likelihood_1)
            total_likelihood = likelihood_0 + likelihood_1
            
            # Probabilités normalisées
            prob_acceptance = likelihood_1 / total_likelihood
            prob_rejection = likelihood_0 / total_likelihood
            
            # Décision basée sur le seuil de 0.5
            prediction = 1 if prob_acceptance[0] > 0.5 else 0
            
            # Calculer la contribution de chaque composante GMM
            component_likelihoods_0 = []
            component_likelihoods_1 = []
            
            for i in range(gmm_0.n_components):
                weight = gmm_0.weights_[i]
                mean = gmm_0.means_[i]
                cov = gmm_0.covariances_[i]
                
                diff = input_scaled - mean
                inv_cov = np.linalg.inv(cov + np.eye(cov.shape[0]) * 1e-6)
                exponent = -0.5 * np.sum(diff @ inv_cov * diff, axis=1)
                norm_factor = 1 / np.sqrt((2 * np.pi) ** len(mean) * np.linalg.det(cov + np.eye(cov.shape[0]) * 1e-6))
                component_likelihood = weight * norm_factor * np.exp(exponent)
                component_likelihoods_0.append(component_likelihood[0])
            
            for i in range(gmm_1.n_components):
                weight = gmm_1.weights_[i]
                mean = gmm_1.means_[i]
                cov = gmm_1.covariances_[i]
                
                diff = input_scaled - mean
                inv_cov = np.linalg.inv(cov + np.eye(cov.shape[0]) * 1e-6)
                exponent = -0.5 * np.sum(diff @ inv_cov * diff, axis=1)
                norm_factor = 1 / np.sqrt((2 * np.pi) ** len(mean) * np.linalg.det(cov + np.eye(cov.shape[0]) * 1e-6))
                component_likelihood = weight * norm_factor * np.exp(exponent)
                component_likelihoods_1.append(component_likelihood[0])
            
            # Normaliser les contributions des composantes
            total_0 = sum(component_likelihoods_0)
            total_1 = sum(component_likelihoods_1)
            
            if total_0 > 0:
                component_contributions_0 = [c/total_0 for c in component_likelihoods_0]
            else:
                component_contributions_0 = [0] * len(component_likelihoods_0)
            
            if total_1 > 0:
                component_contributions_1 = [c/total_1 for c in component_likelihoods_1]
            else:
                component_contributions_1 = [0] * len(component_likelihoods_1)
            
            # Afficher les résultats
            st.divider()
            st.subheader("Résultats de la Prédiction GMM")
            
            # Métriques principales
            col_metrics1, col_metrics2, col_metrics3 = st.columns(3)
            
            with col_metrics1:
                if prediction == 1:
                    st.success("CREDIT ACCORDÉ")
                    st.metric("Probabilité d'acceptation", f"{prob_acceptance[0]:.2%}")
                else:
                    st.error("CREDIT REFUSÉ")
                    st.metric("Probabilité de refus", f"{prob_rejection[0]:.2%}")
            
            with col_metrics2:
                st.info("Log-vraisemblances")
                st.metric("Classe 1 (Acceptation)", f"{log_likelihood_1[0]:.2f}")
                st.metric("Classe 0 (Refus)", f"{log_likelihood_0[0]:.2f}")
            
            with col_metrics3:
                st.info("Rapport de vraisemblance")
                likelihood_ratio = likelihood_1[0] / (likelihood_0[0] + 1e-10)
                st.metric("Likelihood Ratio", f"{likelihood_ratio:.3f}")
                st.progress(min(prob_acceptance[0], 1.0))
            
            st.divider()
            
            # Section détaillée des composantes GMM
            st.subheader("Analyse par Composantes GMM")
            
            tab_comp1, tab_comp2 = st.tabs(["Composantes Classe 1 (Acceptation)", "Composantes Classe 0 (Refus)"])
            
            with tab_comp1:
                st.write(f"**{gmm_1.n_components} composantes pour les clients acceptés :**")
                
                # Créer un graphique des contributions
                fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
                fig1.patch.set_facecolor('#f8f9fc')
                
                # Graphique 1: Poids des composantes
                components = range(1, gmm_1.n_components + 1)
                ax1.bar(components, gmm_1.weights_, color='#3b82f6', edgecolor='white', linewidth=2)
                ax1.set_xlabel('Composante', fontweight='bold')
                ax1.set_ylabel('Poids', fontweight='bold')
                ax1.set_title('Poids des composantes GMM (entraînement)', fontweight='bold')
                ax1.grid(axis='y', alpha=0.3)
                
                # Ajouter les valeurs
                for i, weight in enumerate(gmm_1.weights_):
                    ax1.text(i + 1, weight + 0.01, f'{weight:.3f}', ha='center', fontweight='bold')
                
                # Graphique 2: Contribution pour ce client
                ax2.bar(components, component_contributions_1, color='#60a5fa', edgecolor='white', linewidth=2)
                ax2.set_xlabel('Composante', fontweight='bold')
                ax2.set_ylabel('Contribution', fontweight='bold')
                ax2.set_title('Contribution à la prédiction (ce client)', fontweight='bold')
                ax2.grid(axis='y', alpha=0.3)
                
                for i, contrib in enumerate(component_contributions_1):
                    ax2.text(i + 1, contrib + 0.01, f'{contrib:.2%}', ha='center', fontweight='bold')
                
                plt.tight_layout()
                st.pyplot(fig1)
            
            with tab_comp2:
                st.write(f"**{gmm_0.n_components} composantes pour les clients refusés :**")
                
                # Graphique similaire pour la classe 0
                fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
                fig2.patch.set_facecolor('#f8f9fc')
                
                components_0 = range(1, gmm_0.n_components + 1)
                ax1.bar(components_0, gmm_0.weights_, color='#ef4444', edgecolor='white', linewidth=2)
                ax1.set_xlabel('Composante', fontweight='bold')
                ax1.set_ylabel('Poids', fontweight='bold')
                ax1.set_title('Poids des composantes GMM (entraînement)', fontweight='bold')
                ax1.grid(axis='y', alpha=0.3)
                
                for i, weight in enumerate(gmm_0.weights_):
                    ax1.text(i + 1, weight + 0.01, f'{weight:.3f}', ha='center', fontweight='bold')
                
                ax2.bar(components_0, component_contributions_0, color='#f87171', edgecolor='white', linewidth=2)
                ax2.set_xlabel('Composante', fontweight='bold')
                ax2.set_ylabel('Contribution', fontweight='bold')
                ax2.set_title('Contribution à la prédiction (ce client)', fontweight='bold')
                ax2.grid(axis='y', alpha=0.3)
                
                for i, contrib in enumerate(component_contributions_0):
                    ax2.text(i + 1, contrib + 0.01, f'{contrib:.2%}', ha='center', fontweight='bold')
                
                plt.tight_layout()
                st.pyplot(fig2)
            
            st.divider()
            
            # Visualisation finale
            st.subheader("Visualisation de la décision GMM")
            
            fig_final, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            fig_final.patch.set_facecolor('#f8f9fc')
            
            # 1. Probabilités comparées
            labels_prob = ['P(Refus)', 'P(Acceptation)']
            probs = [prob_rejection[0], prob_acceptance[0]]
            colors_prob = ['#ef4444', '#3b82f6']
            ax1.bar(labels_prob, probs, color=colors_prob, edgecolor='white', linewidth=2)
            ax1.set_ylabel('Probabilité', fontweight='bold')
            ax1.set_title('Distribution de probabilité', fontweight='bold', fontsize=14)
            ax1.set_ylim([0, 1])
            ax1.grid(axis='y', alpha=0.3)
            
            for i, prob in enumerate(probs):
                ax1.text(i, prob + 0.02, f'{prob:.1%}', ha='center', fontweight='bold', fontsize=12)
            
            # 2. Log-vraisemblances
            labels_log = ['Log-V(Refus)', 'Log-V(Acceptation)']
            log_probs = [log_likelihood_0[0], log_likelihood_1[0]]
            colors_log = ['#f87171', '#60a5fa']
            ax2.bar(labels_log, log_probs, color=colors_log, edgecolor='white', linewidth=2)
            ax2.set_ylabel('Log-vraisemblance', fontweight='bold')
            ax2.set_title('Log-vraisemblances par classe', fontweight='bold', fontsize=14)
            ax2.grid(axis='y', alpha=0.3)
            
            for i, log_prob in enumerate(log_probs):
                ax2.text(i, log_prob + (0.1 if log_prob > 0 else -0.1), f'{log_prob:.2f}', 
                        ha='center', fontweight='bold', fontsize=12)
            
            # 3. Contribution des composantes classe 1
            comp_labels_1 = [f'C{i+1}' for i in range(gmm_1.n_components)]
            ax3.bar(comp_labels_1, component_contributions_1, color='#60a5fa', edgecolor='white', linewidth=2)
            ax3.set_xlabel('Composante', fontweight='bold')
            ax3.set_ylabel('Contribution', fontweight='bold')
            ax3.set_title('Contribution des composantes - Classe Acceptation', fontweight='bold', fontsize=14)
            ax3.grid(axis='y', alpha=0.3)
            
            for i, contrib in enumerate(component_contributions_1):
                ax3.text(i, contrib + 0.01, f'{contrib:.1%}', ha='center', fontweight='bold', fontsize=10)
            
            # 4. Contribution des composantes classe 0
            comp_labels_0 = [f'C{i+1}' for i in range(gmm_0.n_components)]
            ax4.bar(comp_labels_0, component_contributions_0, color='#f87171', edgecolor='white', linewidth=2)
            ax4.set_xlabel('Composante', fontweight='bold')
            ax4.set_ylabel('Contribution', fontweight='bold')
            ax4.set_title('Contribution des composantes - Classe Refus', fontweight='bold', fontsize=14)
            ax4.grid(axis='y', alpha=0.3)
            
            for i, contrib in enumerate(component_contributions_0):
                ax4.text(i, contrib + 0.01, f'{contrib:.1%}', ha='center', fontweight='bold', fontsize=10)
            
            plt.tight_layout()
            st.pyplot(fig_final)

# ============================================================================
# FONCTION PRINCIPALE
# ============================================================================

def main():
    """Fonction principale de l'application"""
    # En-tête principal avec style moderne
    st.title("Modélisation de Prêts Bancaires avec Gaussian Mixture Model")
    
    col1, col2, col3 = st.columns([2, 2, 2])
    with col1:
        st.markdown("**Auteur:** FRANCOIS MANSARE & MARCELLIN SOUKROUMDE")
    with col2:
        st.markdown("**Institution:** ENSIAS - Digital Engineering for Finance")
    with col3:
        st.markdown("**Année Académique:** 2025-2026")
    
    st.markdown("---")
    
    # Sidebar pour workflow
    with st.sidebar:
        st.header("WORKFLOW DU PROJET")
        st.markdown("---")
        
        # Étape 1: Chargement
        st.subheader("Étape 1: Chargement des Données")
        uploaded_file = st.file_uploader("Charger le fichier Excel", type=['xlsx'], key='file_uploader')
        
        if uploaded_file is not None and not st.session_state.data_loaded:
            if st.button("Charger les données", key='load_btn', use_container_width=True):
                with st.spinner("Chargement en cours..."):
                    st.session_state.df = pd.read_excel(uploaded_file, sheet_name='Data')
                    st.session_state.data_loaded = True
                st.success("Données chargées avec succès!")
                st.rerun()
        
        if st.session_state.data_loaded:
            st.success(f"Données chargées: {len(st.session_state.df)} lignes")
        
        st.markdown("---")
        
        # Étape 2: Prétraitement
        st.subheader("Étape 2: Prétraitement")
        if st.session_state.data_loaded and not st.session_state.preprocessing_done:
            use_smote = st.checkbox("Utiliser SMOTE pour équilibrage", value=True)
            if st.button("Lancer le prétraitement", key='preprocess_btn', use_container_width=True):
                with st.spinner("Prétraitement en cours..."):
                    df = st.session_state.df
                    X = df.drop(['ID', 'ZIP Code', 'Personal Loan'], axis=1)
                    y = df['Personal Loan']
                    
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42, stratify=y
                    )
                    
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)
                    
                    if use_smote:
                        X_train_balanced, y_train_balanced = manual_smote(
                            X_train_scaled, y_train.values, target_ratio=1.0, random_state=42
                        )
                    else:
                        X_train_balanced = X_train_scaled
                        y_train_balanced = y_train.values
                    
                    st.session_state.X_train_balanced = X_train_balanced
                    st.session_state.X_test_scaled = X_test_scaled
                    st.session_state.y_train_balanced = y_train_balanced
                    st.session_state.y_test = y_test
                    st.session_state.scaler = scaler
                    st.session_state.preprocessing_done = True
                
                st.success("Prétraitement terminé!")
                st.rerun()
        
        if st.session_state.preprocessing_done:
            st.success("Prétraitement effectué")
        
        st.markdown("---")
        
        # Étape 3: GMM
        st.subheader("Étape 3: Entraînement GMM")
        if st.session_state.preprocessing_done and not st.session_state.gmm_trained:
            if st.button("Entraîner le modèle GMM", key='gmm_btn', use_container_width=True):
                with st.spinner("Entraînement du GMM..."):
                    X_train_balanced = st.session_state.X_train_balanced
                    y_train_balanced = st.session_state.y_train_balanced
                    X_test_scaled = st.session_state.X_test_scaled
                    
                    X_train_class_0 = X_train_balanced[y_train_balanced == 0]
                    X_train_class_1 = X_train_balanced[y_train_balanced == 1]
                    
                    gmm_0 = GaussianMixture(n_components=3, covariance_type='full', random_state=42, max_iter=100)
                    gmm_0.fit(X_train_class_0)
                    
                    gmm_1 = GaussianMixture(n_components=3, covariance_type='full', random_state=42, max_iter=100)
                    gmm_1.fit(X_train_class_1)
                    
                    log_likelihood_0 = gmm_0.score_samples(X_test_scaled)
                    log_likelihood_1 = gmm_1.score_samples(X_test_scaled)
                    
                    y_pred_gmm = (log_likelihood_1 > log_likelihood_0).astype(int)
                    
                    likelihood_0 = np.exp(log_likelihood_0)
                    likelihood_1 = np.exp(log_likelihood_1)
                    total_likelihood = likelihood_0 + likelihood_1
                    y_prob_gmm = likelihood_1 / total_likelihood
                    
                    st.session_state.y_pred_gmm = y_pred_gmm
                    st.session_state.y_prob_gmm = y_prob_gmm
                    st.session_state.gmm_0 = gmm_0
                    st.session_state.gmm_1 = gmm_1
                    st.session_state.gmm_trained = True
                
                st.success("GMM entraîné avec succès!")
                st.rerun()
        
        if st.session_state.gmm_trained:
            st.success("GMM entraîné")
        
        st.markdown("---")
        
        # Étape 4: Comparaison
        st.subheader("Étape 4: Comparaison")
        if st.session_state.gmm_trained:
            st.info("Allez à l'onglet Comparaison")
        
        st.markdown("---")
        
        # Étape 5: Prédiction
        st.subheader("Étape 5: Prédiction")
        if st.session_state.gmm_trained:
            st.info("Allez à l'onglet Prédiction")
        
        st.markdown("---")
        
        # Reset
        if st.button("Réinitialiser tout", key='reset_btn', use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
    
    # Contenu principal avec onglets
    if st.session_state.data_loaded:
        # 6 onglets
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "Exploration", 
            "Analyse", 
            "GMM", 
            "Comparaison",
            "Rapport",
            "Prédiction"
        ])
        
        with tab1:
            show_data_exploration()
        
        with tab2:
            show_eda()
        
        with tab3:
            show_gmm_results()
        
        with tab4:
            show_model_comparison()
        
        with tab5:
            show_final_report()
        
        with tab6:
            show_prediction_interface()
    
    else:
        # Page d'accueil si pas de données
        st.header("Bienvenue dans l'Application d'Analyse de Prêts Bancaires")
        
        st.markdown("""
        ### Objectif du Projet
        
        Cette application permet d'analyser et de prédire l'acceptation de prêts bancaires personnels 
        en utilisant le **Gaussian Mixture Model (GMM)** et en comparant ses performances avec d'autres 
        algorithmes de Machine Learning.
        
        ### Workflow de l'Application
        
        1. **Chargement des Données** - Importez votre fichier Excel contenant les données clients
        2. **Prétraitement** - Normalisation et équilibrage des classes avec SMOTE
        3. **Entraînement GMM** - Entraînement du modèle recommandé par le professeur
        4. **Comparaison** - Sélectionnez et comparez avec d'autres modèles
        5. **Rapport Final** - Synthèse des résultats
        6. **Prédiction d'Éligibilité** - Nouveau : Testez l'éligibilité de nouveaux clients
        
        ### Pour Commencer
        
        Veuillez charger votre fichier de données dans la barre latérale.
        """)
        
        st.markdown("---")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **Modèles Disponibles:**
            - Gaussian Mixture Model
            - Logistic Regression
            - Random Forest
            - Gradient Boosting
            - Support Vector Machine
            - Naive Bayes
            - Decision Tree
            """)
        
        with col2:
            st.markdown("""
            **Métriques Évaluées:**
            - Accuracy
            - Precision
            - Recall
            - F1-Score
            - AUC-ROC
            - Matrice de Confusion
            """)
        
        with col3:
            st.markdown("""
            **Nouveauté:**
            - Prédiction en temps réel
            - Analyse par composantes GMM
            - Explications détaillées
            - Recommandations personnalisées
            """)

# ============================================================================
# EXÉCUTION DE L'APPLICATION
# ============================================================================

if __name__ == "__main__":
    main()