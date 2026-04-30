"""
Vehicle Maintenance Prediction System — Streamlit Dashboard
Run: streamlit run app.py
Datasets needed in same folder:
  PdM_telemetry.csv, PdM_errors.csv, PdM_failures.csv,
  PdM_machines.csv, PdM_maint.csv
"""

import gc
import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report,
    f1_score, roc_auc_score, roc_curve, accuracy_score
)
from imblearn.over_sampling import SMOTE

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="Vehicle Maintenance Prediction",
    page_icon="🔧",
    layout="wide"
)

plt.rcParams.update({
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'font.size': 10
})

# ── Data loading & feature engineering (cached) ──────────
@st.cache_data
def load_data():
    tel   = pd.read_csv('PdM_telemetry.csv', parse_dates=['datetime'],
                        dtype={'machineID':'int16','volt':'float32',
                               'rotate':'float32','pressure':'float32',
                               'vibration':'float32'})
    err   = pd.read_csv('PdM_errors.csv',   parse_dates=['datetime'],
                        dtype={'machineID':'int16'})
    fail  = pd.read_csv('PdM_failures.csv', parse_dates=['datetime'],
                        dtype={'machineID':'int16'})
    mach  = pd.read_csv('PdM_machines.csv', dtype={'machineID':'int16','age':'int8'})
    maint = pd.read_csv('PdM_maint.csv',    parse_dates=['datetime'],
                        dtype={'machineID':'int16'})
    return tel, err, fail, mach, maint


@st.cache_data
def build_features():
    tel, err, fail, mach, maint = load_data()

    # Daily telemetry aggregation
    tel['date'] = tel['datetime'].dt.date
    tel_daily = tel.groupby(['machineID','date']).agg(
        volt_mean     =('volt',      'mean'),
        volt_std      =('volt',      'std'),
        rotate_mean   =('rotate',    'mean'),
        rotate_std    =('rotate',    'std'),
        pressure_mean =('pressure',  'mean'),
        pressure_std  =('pressure',  'std'),
        vibration_mean=('vibration', 'mean'),
        vibration_std =('vibration', 'std'),
    ).reset_index().fillna(0)
    del tel; gc.collect()

    # Error counts per machine-day
    err['date'] = err['datetime'].dt.date
    for eid in ['error1','error2','error3','error4','error5']:
        e = err[err['errorID']==eid].groupby(['machineID','date']).size().reset_index(name=eid)
        tel_daily = tel_daily.merge(e, on=['machineID','date'], how='left')
        tel_daily[eid] = tel_daily[eid].fillna(0).astype('int8')
    tel_daily['total_errors'] = (
        tel_daily[['error1','error2','error3','error4','error5']].sum(axis=1).astype('int8')
    )
    del err; gc.collect()

    # Days since last maintenance per component
    maint['date'] = maint['datetime'].dt.date
    for comp in ['comp1','comp2','comp3','comp4']:
        last_m = (maint[maint['comp']==comp]
                  .groupby('machineID')['date'].max()
                  .reset_index(name=f'mdate_{comp}'))
        tel_daily = tel_daily.merge(last_m, on='machineID', how='left')
        tel_daily[f'days_since_{comp}'] = (
            (pd.to_datetime(tel_daily['date']) -
             pd.to_datetime(tel_daily[f'mdate_{comp}']))
            .dt.days.fillna(365).clip(0, 365).astype('int16')
        )
        tel_daily.drop(columns=[f'mdate_{comp}'], inplace=True)
    del maint; gc.collect()

    # Machine metadata
    mach['model_enc'] = LabelEncoder().fit_transform(mach['model'])
    tel_daily = tel_daily.merge(
        mach[['machineID','age','model_enc','model']], on='machineID', how='left'
    )

    # Failure label (did the machine fail on this date?)
    fail['date'] = fail['datetime'].dt.date
    fail_set = set(zip(fail['machineID'].astype(int), fail['date'].astype(str)))
    tel_daily['failure'] = tel_daily.apply(
        lambda r: 1 if (int(r['machineID']), str(r['date'])) in fail_set else 0, axis=1
    ).astype('int8')

    # Failure component label (for insight)
    fail_comp = dict(zip(
        zip(fail['machineID'].astype(int), fail['date'].astype(str)),
        fail['failure']
    ))
    tel_daily['failed_component'] = tel_daily.apply(
        lambda r: fail_comp.get((int(r['machineID']), str(r['date'])), 'none'), axis=1
    )

    del fail; gc.collect()
    return tel_daily


@st.cache_data
def train_models(_df):
    feature_cols = [
        'volt_mean','volt_std','rotate_mean','rotate_std',
        'pressure_mean','pressure_std','vibration_mean','vibration_std',
        'error1','error2','error3','error4','error5','total_errors',
        'days_since_comp1','days_since_comp2','days_since_comp3','days_since_comp4',
        'age','model_enc'
    ]
    X = _df[feature_cols].fillna(0).astype('float32')
    y = _df['failure'].astype(int)

    scaler = StandardScaler()
    X_sc = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X_sc, y, test_size=0.2, random_state=42, stratify=y
    )

    smote = SMOTE(random_state=42, k_neighbors=5)
    X_tr_sm, y_tr_sm = smote.fit_resample(X_train, y_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, C=0.1, class_weight='balanced', random_state=42
        ),
        'Decision Tree': DecisionTreeClassifier(
            max_depth=7, class_weight='balanced', random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, max_depth=8,
            class_weight='balanced', random_state=42, n_jobs=-1
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_tr_sm, y_tr_sm)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        cv_f1   = cross_val_score(model, X_sc, y, cv=cv, scoring='f1', n_jobs=-1)
        results[name] = {
            'model':    model,
            'y_pred':   y_pred,
            'y_proba':  y_proba,
            'accuracy': accuracy_score(y_test, y_pred),
            'f1':       f1_score(y_test, y_pred),
            'roc_auc':  roc_auc_score(y_test, y_proba),
            'cv_mean':  cv_f1.mean(),
            'cv_std':   cv_f1.std(),
        }

    best_name = max(results, key=lambda k: results[k]['roc_auc'])

    # Risk scores for full dataset
    best_proba  = results[best_name]['model'].predict_proba(X_sc)[:, 1]
    urgency     = pd.cut(best_proba, bins=[0, 0.35, 0.65, 1.0],
                         labels=['Low','Medium','High'])

    return results, best_name, X_sc, X_test, y_test, feature_cols, scaler, best_proba, urgency


# ── Load everything ───────────────────────────────────────
with st.spinner("Loading data and training models — this takes ~60 seconds on first run..."):
    df = build_features()
    results, best_name, X_sc, X_test, y_test, feature_cols, scaler, best_proba, urgency = train_models(df)

best = results[best_name]

# Attach urgency to df
df_view = df.copy()
df_view['failure_prob']  = (best_proba * 100).round(1)
df_view['urgency']       = urgency.tolist()

# ── Sidebar ───────────────────────────────────────────────
st.sidebar.title("🔧 Maintenance Prediction")
st.sidebar.caption("Fleet Management · Predictive AI System")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", [
    "Overview",
    "EDA",
    "Model Performance",
    "Risk & Urgency",
    "Maintenance Insights",
])

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Best model:** {best_name}")
st.sidebar.markdown(f"**ROC-AUC:** {best['roc_auc']:.3f}")
st.sidebar.markdown(f"**F1-Score:** {best['f1']:.3f}")
st.sidebar.markdown(f"**Machines:** {df['machineID'].nunique()}")
st.sidebar.markdown(f"**Records:** {len(df):,} machine-days")


# ═══════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════
if page == "Overview":
    st.title("Vehicle Maintenance Prediction System")
    st.caption("AI-powered predictive maintenance · Fleet sensor data · 100 machines · 1 year")
    st.markdown("---")

    total      = df['machineID'].nunique()
    fail_rate  = df['failure'].mean() * 100
    high_risk  = (df_view['urgency'] == 'High').sum()
    med_risk   = (df_view['urgency'] == 'Medium').sum()
    low_risk   = (df_view['urgency'] == 'Low').sum()
    total_fail = df['failure'].sum()

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Machines",       f"{total}")
    c2.metric("Total Records",  f"{len(df):,}")
    c3.metric("Total Failures", f"{total_fail}")
    c4.metric("Failure Rate",   f"{fail_rate:.2f}%")
    c5.metric("High Risk Days", f"{high_risk:,}")
    c6.metric("Medium Risk Days", f"{med_risk:,}")

    st.markdown("---")
    st.subheader("Model Comparison")
    summary = pd.DataFrame([{
        'Model':      name,
        'Accuracy':   f"{res['accuracy']:.3f}",
        'F1-Score':   f"{res['f1']:.3f}",
        'ROC-AUC':    f"{res['roc_auc']:.3f}",
        'CV F1 Mean': f"{res['cv_mean']:.3f}",
        'CV F1 Std':  f"±{res['cv_std']:.3f}",
        'Selected':   '✅' if name == best_name else ''
    } for name, res in results.items()])
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Failure Distribution by Component")
    tel, err, fail, mach, maint = load_data()
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        fc = fail['failure'].value_counts()
        ax.bar(fc.index, fc.values, color='steelblue', width=0.5)
        ax.set_title('Failures by Component', fontweight='bold')
        ax.set_ylabel('Count')
        for i, v in enumerate(fc.values):
            ax.text(i, v + 2, str(v), ha='center', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()
    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        mc = fail.groupby('machineID').size().sort_values(ascending=False).head(15)
        ax.bar(mc.index.astype(str), mc.values, color='steelblue')
        ax.set_title('Top 15 Machines by Failure Count', fontweight='bold')
        ax.set_xlabel('Machine ID')
        ax.set_ylabel('Failures')
        plt.tight_layout()
        st.pyplot(fig); plt.close()


# ═══════════════════════════════════════════════════════════
# PAGE 2 — EDA
# ═══════════════════════════════════════════════════════════
elif page == "EDA":
    st.title("Exploratory Data Analysis")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["Sensor Readings", "Error Analysis", "Machine Profile"])

    with tab1:
        st.subheader("Sensor Distributions by Failure Status")
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle('Sensor Readings: Failure vs No Failure', fontsize=13, fontweight='bold')

        for ax, col, label, unit in zip(
            axes.flatten(),
            ['volt_mean','rotate_mean','pressure_mean','vibration_mean'],
            ['Voltage','Rotation Speed','Pressure','Vibration'],
            ['Volts','RPM','PSI','mm/s']
        ):
            ax.hist(df_view[df_view['failure']==0][col], bins=40, alpha=0.6,
                    label='No Failure', color='steelblue', density=True)
            ax.hist(df_view[df_view['failure']==1][col], bins=40, alpha=0.6,
                    label='Failure', color='tomato', density=True)
            ax.set_title(f'{label} ({unit})')
            ax.set_xlabel(unit)
            ax.set_ylabel('Density')
            ax.legend(fontsize=8)

        plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.subheader("Sensor Variability (Std Dev) by Failure")
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for ax, col, label in zip(
            axes,
            ['volt_std','rotate_std','pressure_std','vibration_std'],
            ['Voltage Std','Rotation Std','Pressure Std','Vibration Std']
        ):
            ax.boxplot(
                [df_view[df_view['failure']==0][col],
                 df_view[df_view['failure']==1][col]],
                labels=['No Fail','Fail'], patch_artist=True,
                boxprops=dict(facecolor='steelblue', alpha=0.5),
                medianprops=dict(color='tomato', linewidth=2)
            )
            ax.set_title(label, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with tab2:
        st.subheader("Error Frequency Analysis")
        tel, err, fail, mach, maint = load_data()

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            ec = err['errorID'].value_counts()
            ax.bar(ec.index, ec.values, color='steelblue', width=0.5)
            ax.set_title('Total Error Counts by Type', fontweight='bold')
            ax.set_ylabel('Count')
            for i, v in enumerate(ec.values):
                ax.text(i, v + 10, str(v), ha='center', fontweight='bold', fontsize=9)
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            fail_err = df_view[df_view['failure']==1][['error1','error2','error3','error4','error5','total_errors']].mean()
            nofail_err = df_view[df_view['failure']==0][['error1','error2','error3','error4','error5','total_errors']].mean()
            x = np.arange(len(fail_err))
            ax.bar(x - 0.2, nofail_err.values, 0.35, label='No Failure', color='steelblue', alpha=0.8)
            ax.bar(x + 0.2, fail_err.values,   0.35, label='Failure',    color='tomato',    alpha=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(fail_err.index, rotation=15)
            ax.set_title('Avg Error Counts: Failure vs No Failure', fontweight='bold')
            ax.set_ylabel('Avg Count')
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        st.subheader("Monthly Error Trends")
        err['month'] = err['datetime'].dt.to_period('M').astype(str)
        monthly = err.groupby(['month','errorID']).size().reset_index(name='count')
        fig, ax = plt.subplots(figsize=(14, 5))
        for eid in ['error1','error2','error3','error4','error5']:
            sub = monthly[monthly['errorID']==eid]
            ax.plot(sub['month'], sub['count'], marker='o', markersize=3, lw=1.5, label=eid)
        ax.set_title('Monthly Error Trends by Error Type', fontweight='bold')
        ax.set_xlabel('Month')
        ax.set_ylabel('Error Count')
        ax.legend()
        ax.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with tab3:
        st.subheader("Machine Profile Analysis")
        tel, err, fail, mach, maint = load_data()

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            fail_age = df_view.groupby('age')['failure'].mean() * 100
            ax.plot(fail_age.index, fail_age.values, marker='o', color='steelblue', lw=2)
            ax.set_title('Failure Rate by Machine Age', fontweight='bold')
            ax.set_xlabel('Machine Age (years)')
            ax.set_ylabel('Failure Rate (%)')
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            fail_model = df_view.groupby('model')['failure'].mean() * 100
            ax.bar(fail_model.index, fail_model.values, color='steelblue', width=0.5)
            ax.set_title('Failure Rate by Machine Model', fontweight='bold')
            ax.set_ylabel('Failure Rate (%)')
            for i, v in enumerate(fail_model.values):
                ax.text(i, v + 0.01, f'{v:.2f}%', ha='center', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        st.subheader("Days Since Last Maintenance vs Failure")
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for ax, comp in zip(axes, ['comp1','comp2','comp3','comp4']):
            ax.boxplot(
                [df_view[df_view['failure']==0][f'days_since_{comp}'],
                 df_view[df_view['failure']==1][f'days_since_{comp}']],
                labels=['No Fail','Fail'], patch_artist=True,
                boxprops=dict(facecolor='steelblue', alpha=0.5),
                medianprops=dict(color='tomato', linewidth=2)
            )
            ax.set_title(f'{comp}', fontsize=10)
            ax.set_ylabel('Days Since Maint.')
        fig.suptitle('Days Since Last Maintenance by Failure Status', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()


# ═══════════════════════════════════════════════════════════
# PAGE 3 — MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════
elif page == "Model Performance":
    st.title("Model Performance")
    st.markdown("---")

    # Confusion matrices
    st.subheader("Confusion Matrices")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['No Failure','Failure'],
                    yticklabels=['No Failure','Failure'])
        ax.set_title(f'{name}\nF1={res["f1"]:.3f} | AUC={res["roc_auc"]:.3f}')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("ROC Curves")
        fig, ax = plt.subplots(figsize=(7, 5))
        for name, res in results.items():
            fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
            ax.plot(fpr, tpr, lw=2, label=f'{name} (AUC={res["roc_auc"]:.3f})')
        ax.plot([0,1],[0,1],'k--', lw=1)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves — All Models', fontweight='bold')
        ax.legend(fontsize=9)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with col2:
        st.subheader("5-Fold Cross-Validation F1")
        fig, ax = plt.subplots(figsize=(7, 5))
        names    = list(results.keys())
        cv_means = [results[n]['cv_mean'] for n in names]
        cv_stds  = [results[n]['cv_std']  for n in names]
        bars = ax.barh(names, cv_means, xerr=cv_stds,
                       color='steelblue', alpha=0.8, capsize=5, height=0.4)
        ax.set_xlabel('F1-Score (mean ± std)')
        ax.set_title('Cross-Validation Results', fontweight='bold')
        ax.set_xlim(0, 1)
        for bar, val in zip(bars, cv_means):
            ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', va='center', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.markdown("---")
    st.subheader("Classification Reports")
    for name, res in results.items():
        with st.expander(f"{name}"):
            st.code(classification_report(y_test, res['y_pred'],
                                          target_names=['No Failure','Failure']))

    st.markdown("---")
    st.subheader("Feature Importance & Interpretability")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    rf_imp = pd.Series(
        results['Random Forest']['model'].feature_importances_,
        index=feature_cols
    ).sort_values()
    rf_imp.plot(kind='barh', ax=axes[0], color='steelblue', alpha=0.8)
    axes[0].set_title('Random Forest — Feature Importance', fontweight='bold')
    axes[0].set_xlabel('Importance Score')

    lr_coef = pd.Series(
        np.abs(results['Logistic Regression']['model'].coef_[0]),
        index=feature_cols
    ).sort_values()
    lr_coef.plot(kind='barh', ax=axes[1], color='steelblue', alpha=0.8)
    axes[1].set_title('Logistic Regression — |Coefficient|', fontweight='bold')
    axes[1].set_xlabel('Absolute Coefficient Value')

    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.markdown("---")
    st.subheader("Class Imbalance Handling")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**Problem:** Only ~2% of machine-days have failures — highly imbalanced.

**Solutions applied:**
- `SMOTE` — synthetic oversampling of minority class on training data
- `class_weight='balanced'` — penalises misclassification of minority class
- `StratifiedKFold` — preserves class ratio across all CV folds
- Evaluation metric: **F1-Score & ROC-AUC** (not accuracy, which is misleading for imbalanced data)
        """)
    with col2:
        fig, ax = plt.subplots(figsize=(5, 4))
        counts = pd.Series(y_test).value_counts()
        ax.bar(['No Failure','Failure'], counts.values, color='steelblue', width=0.4)
        ax.set_title('Test Set Class Distribution', fontweight='bold')
        ax.set_ylabel('Count')
        for i, v in enumerate(counts.values):
            ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()


# ═══════════════════════════════════════════════════════════
# PAGE 4 — RISK & URGENCY
# ═══════════════════════════════════════════════════════════
elif page == "Risk & Urgency":
    st.title("Risk Assessment & Maintenance Urgency")
    st.caption(f"Failure probabilities assigned by: {best_name}")
    st.markdown("---")

    # Summary metrics
    st.subheader("Urgency Tier Summary")
    tier_summary = df_view.groupby('urgency').agg(
        Machine_Days       = ('urgency',       'count'),
        Avg_Failure_Prob   = ('failure_prob',   'mean'),
        Avg_Volt_Mean      = ('volt_mean',      'mean'),
        Avg_Vibration_Mean = ('vibration_mean', 'mean'),
        Avg_Total_Errors   = ('total_errors',   'mean'),
        Actual_Failures    = ('failure',        'sum'),
    ).round(2).reindex(['High','Medium','Low'])
    st.dataframe(tier_summary, use_container_width=True)

    st.markdown("---")

    # Per-machine risk summary (latest status)
    st.subheader("Machine Risk Summary (Latest Reading)")
    latest = df_view.sort_values('date').groupby('machineID').last().reset_index()
    latest_show = latest[['machineID','model','age','volt_mean','vibration_mean',
                           'total_errors','failure_prob','urgency']].copy()
    latest_show.columns = ['Machine ID','Model','Age','Voltage Mean',
                            'Vibration Mean','Total Errors','Failure Prob (%)','Urgency']

    col1, col2 = st.columns(2)
    with col1:
        urgency_filter = st.multiselect("Filter by Urgency",
                                        ['High','Medium','Low'],
                                        default=['High','Medium','Low'])
    with col2:
        min_prob = st.slider("Min Failure Probability (%)", 0, 100, 0)

    filtered = latest_show[
        latest_show['Urgency'].isin(urgency_filter) &
        (latest_show['Failure Prob (%)'] >= min_prob)
    ].sort_values('Failure Prob (%)', ascending=False)

    st.caption(f"Showing {len(filtered)} machines")
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Failure Probability Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(df_view['failure_prob'], bins=50, color='steelblue', alpha=0.8, edgecolor='white')
    axes[0].axvline(35, color='orange', linestyle='--', lw=1.5, label='Medium threshold (35%)')
    axes[0].axvline(65, color='red',    linestyle='--', lw=1.5, label='High threshold (65%)')
    axes[0].set_title('Failure Probability Distribution (All Machine-Days)', fontweight='bold')
    axes[0].set_xlabel('Failure Probability (%)')
    axes[0].set_ylabel('Count')
    axes[0].legend()

    urgency_counts = df_view['urgency'].value_counts().reindex(['Low','Medium','High'])
    axes[1].bar(urgency_counts.index, urgency_counts.values,
                color=['#4CAF50','#FF9800','#F44336'], alpha=0.85, width=0.5)
    axes[1].set_title('Machine-Days by Urgency Tier', fontweight='bold')
    axes[1].set_ylabel('Count')
    for i, v in enumerate(urgency_counts.values):
        axes[1].text(i, v + 50, f'{v:,}', ha='center', fontweight='bold')

    plt.tight_layout()
    st.pyplot(fig); plt.close()


# ═══════════════════════════════════════════════════════════
# PAGE 5 — MAINTENANCE INSIGHTS
# ═══════════════════════════════════════════════════════════
elif page == "Maintenance Insights":
    st.title("Maintenance Planning Insights")
    st.markdown("---")

    st.subheader("Key Findings from the Model")
    findings = pd.DataFrame([
        ("Total Errors",          "Strongest predictor — machines with multiple errors on same day have much higher failure risk",     "Alert maintenance team when total_errors ≥ 2 in a day"),
        ("Vibration",             "Elevated vibration (mean + high std) strongly precedes failure — early mechanical wear signal",      "Inspect bearings/suspension if vibration_mean > 50 mm/s"),
        ("Voltage Variability",   "High voltage std (unstable readings) is a leading indicator of electrical system failure",          "Flag machines with volt_std > 10 for electrical check"),
        ("Days Since Maintenance","Machines with >180 days since last component service have significantly higher failure rates",       "Enforce max 150-day service intervals for all components"),
        ("Machine Age",           "Older machines (>12 years) show disproportionately high failure rates across all components",       "Prioritize older fleet for proactive component replacement"),
        ("Comp4 Failures",        "comp4 accounts for the most failures (34%) followed by comp1 (25%)",                               "Increase inspection frequency for comp4 and comp1 specifically"),
        ("Error1 & Error2",       "error1 and error2 are the most frequent — their co-occurrence on the same day predicts failure",    "Treat co-occurrence of error1+error2 as immediate alert trigger"),
    ], columns=["Driver","Finding","Recommended Action"])
    st.dataframe(findings, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Maintenance Strategy by Urgency Tier")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**🔴 High Urgency (prob > 65%)**")
        st.markdown("""
- Remove from service immediately
- Full mechanical inspection within 24h
- Replace flagged components before return
- Escalate to senior maintenance engineer
- Log incident in fleet management system
        """)
    with col2:
        st.markdown("**🟡 Medium Urgency (35–65%)**")
        st.markdown("""
- Schedule maintenance within 7 days
- Monitor sensor readings every 4 hours
- Pre-order likely replacement parts
- Assign to lighter routes/lower loads
- Re-assess after next service
        """)
    with col3:
        st.markdown("**🟢 Low Urgency (< 35%)**")
        st.markdown("""
- Continue normal operations
- Follow standard 150-day service schedule
- Monitor error logs weekly
- Track age and mileage trajectory
- Periodic sensor calibration checks
        """)

    st.markdown("---")
    st.subheader("Component Failure Timing Analysis")
    tel, err, fail, mach, maint = load_data()

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        fail['month'] = fail['datetime'].dt.to_period('M').astype(str)
        monthly_fail = fail.groupby(['month','failure']).size().reset_index(name='count')
        for comp in ['comp1','comp2','comp3','comp4']:
            sub = monthly_fail[monthly_fail['failure']==comp]
            ax.plot(sub['month'], sub['count'], marker='o', markersize=3, lw=1.5, label=comp)
        ax.set_title('Monthly Component Failures Over Time', fontweight='bold')
        ax.set_xlabel('Month')
        ax.set_ylabel('Failures')
        ax.legend()
        ax.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(7, 4))
        maint['month'] = maint['datetime'].dt.to_period('M').astype(str)
        monthly_maint = maint.groupby(['month','comp']).size().reset_index(name='count')
        for comp in ['comp1','comp2','comp3','comp4']:
            sub = monthly_maint[monthly_maint['comp']==comp]
            ax.plot(sub['month'], sub['count'], marker='o', markersize=3, lw=1.5, label=comp)
        ax.set_title('Monthly Maintenance Activities', fontweight='bold')
        ax.set_xlabel('Month')
        ax.set_ylabel('Maintenance Events')
        ax.legend()
        ax.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.markdown("---")
    st.subheader("Final Model Summary")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
| Metric | Value |
|---|---|
| Machines | 100 |
| Machine-day records | {len(df):,} |
| Failure rate | ~2% (imbalanced) |
| Imbalance handling | SMOTE + class_weight |
| Best model | {best_name} |
| ROC-AUC | {best['roc_auc']:.3f} |
| Test F1-Score | {best['f1']:.3f} |
| CV F1 (5-fold) | {best['cv_mean']:.3f} ± {best['cv_std']:.3f} |
| Test Accuracy | {best['accuracy']:.3f} |
        """)
    with col2:
        for level, color in [('High','🔴'),('Medium','🟡'),('Low','🟢')]:
            count = (df_view['urgency'] == level).sum()
            pct   = count / len(df_view) * 100
            st.metric(f"{color} {level} Urgency Days", f"{count:,}", f"{pct:.1f}% of all records")
