"""
Generate Comprehensive Visualizations for ADMET Results
Run this to create all graphs and tables as images
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import os

# Create results directory
os.makedirs('./results/visualizations', exist_ok=True)

# Data dari hasil training
classification_data = {
    'Dataset': ['BBBP', 'ClinTox (FDA)'],
    'ROC-AUC': [0.9167, 0.9098],
    'Accuracy': [0.8995, 0.9527],
    'F1-Score': [0.8910, 0.9467]
}

regression_data = {
    'Dataset': ['ESOL', 'Lipophilicity'],
    'RMSE': [1.1515, 0.8369],
    'MAE': [0.8845, 0.6475]
}

df_clf = pd.DataFrame(classification_data)
df_reg = pd.DataFrame(regression_data)

# ============================================================================
# 1. ROC-AUC COMPARISON CHART (Enhanced)
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 6))

colors = ['#4472C4', '#70AD47']
bars = ax.bar(df_clf['Dataset'], df_clf['ROC-AUC'], color=colors, width=0.6, edgecolor='black', linewidth=1.5)

# Add threshold lines
ax.axhline(y=0.7, color='red', linestyle='--', alpha=0.7, linewidth=2, label='Threshold 0.7')
ax.axhline(y=0.8, color='green', linestyle='--', alpha=0.7, linewidth=2, label='Threshold 0.8')

# Annotate values on bars
for bar, val in zip(bars, df_clf['ROC-AUC']):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{val:.3f}', ha='center', va='bottom', fontsize=14, fontweight='bold')

ax.set_ylim(0.5, 1.0)
ax.set_ylabel('ROC-AUC Score', fontsize=12, fontweight='bold')
ax.set_title('ROC-AUC Score per Dataset Klasifikasi\n(Model XGBoost)', fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', fontsize=10)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('./results/visualizations/01_ROC_AUC_Comparison.png', dpi=300, bbox_inches='tight')
print('[OK] Saved: 01_ROC_AUC_Comparison.png')
plt.close()

# ============================================================================
# 2. CLASSIFICATION METRICS TABLE (As Image)
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 3))
ax.axis('off')
ax.axis('tight')

# Create table
table_data = [
    ['Dataset', 'ROC-AUC', 'Accuracy', 'F1-Score'],
    ['BBBP', '0.9167', '0.8995', '0.8910'],
    ['ClinTox (FDA)', '0.9098', '0.9527', '0.9467']
]

table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                colWidths=[0.3, 0.2, 0.2, 0.2])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

# Style header row
for i in range(4):
    cell = table[(0, i)]
    cell.set_facecolor('#4472C4')
    cell.set_text_props(weight='bold', color='white')

# Style data rows
colors = ['#E7E6E6', '#D9E1F2']
for i in range(1, 3):
    for j in range(4):
        cell = table[(i, j)]
        cell.set_facecolor(colors[i-1])
        if j == 0:
            cell.set_text_props(weight='bold')

plt.title('Tabel 1: Hasil Evaluasi Model Klasifikasi ADMET', 
         fontsize=13, fontweight='bold', pad=20)
plt.savefig('./results/visualizations/02_Classification_Table.png', dpi=300, bbox_inches='tight')
print('[OK] Saved: 02_Classification_Table.png')
plt.close()

# ============================================================================
# 3. REGRESSION METRICS COMPARISON
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# RMSE Chart
colors_rmse = ['#ED7D31', '#FFC000']
bars1 = ax1.bar(df_reg['Dataset'], df_reg['RMSE'], color=colors_rmse, width=0.5, edgecolor='black', linewidth=1.5)
ax1.set_ylabel('RMSE', fontsize=12, fontweight='bold')
ax1.set_title('Root Mean Square Error (RMSE)', fontsize=12, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

for bar, val in zip(bars1, df_reg['RMSE']):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{val:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

# MAE Chart
colors_mae = ['#5B9BD5', '#A5A5A5']
bars2 = ax2.bar(df_reg['Dataset'], df_reg['MAE'], color=colors_mae, width=0.5, edgecolor='black', linewidth=1.5)
ax2.set_ylabel('MAE', fontsize=12, fontweight='bold')
ax2.set_title('Mean Absolute Error (MAE)', fontsize=12, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

for bar, val in zip(bars2, df_reg['MAE']):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{val:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

fig.suptitle('Model Regresi: Prediksi Solubility dan Lipophilicity\n(Metrik: RMSE dan MAE - Semakin kecil semakin baik)', 
            fontsize=13, fontweight='bold', y=1.02)

plt.tight_layout()
plt.savefig('./results/visualizations/03_Regression_Metrics.png', dpi=300, bbox_inches='tight')
print('[OK] Saved: 03_Regression_Metrics.png')
plt.close()

# ============================================================================
# 4. REGRESSION TABLE (As Image)
# ============================================================================
fig, ax = plt.subplots(figsize=(8, 2.5))
ax.axis('off')
ax.axis('tight')

# Create table
table_data = [
    ['Dataset', 'RMSE', 'MAE'],
    ['ESOL', '1.1515', '0.8845'],
    ['Lipophilicity', '0.8369', '0.6475']
]

table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                colWidths=[0.4, 0.3, 0.3])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

# Style header row
for i in range(3):
    cell = table[(0, i)]
    cell.set_facecolor('#70AD47')
    cell.set_text_props(weight='bold', color='white')

# Style data rows
colors = ['#E2EFDA', '#C6E0B4']
for i in range(1, 3):
    for j in range(3):
        cell = table[(i, j)]
        cell.set_facecolor(colors[i-1])
        if j == 0:
            cell.set_text_props(weight='bold')

plt.title('Tabel 2: Hasil Evaluasi Model Regresi ADMET', 
         fontsize=13, fontweight='bold', pad=20)
plt.savefig('./results/visualizations/04_Regression_Table.png', dpi=300, bbox_inches='tight')
print('[OK] Saved: 04_Regression_Table.png')
plt.close()

# ============================================================================
# 5. COMBINED DASHBOARD
# ============================================================================
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.3)

# Title
fig.suptitle('ADMET Prediction Model - Final Results Dashboard\n(Python 3.14 Compatible - No DeepChem)', 
            fontsize=16, fontweight='bold', y=0.98)

# Top: ROC-AUC
ax1 = fig.add_subplot(gs[0, :])
colors = ['#4472C4', '#70AD47']
bars = ax1.bar(df_clf['Dataset'], df_clf['ROC-AUC'], color=colors, width=0.5, edgecolor='black', linewidth=2)
ax1.axhline(y=0.7, color='red', linestyle='--', alpha=0.5, linewidth=2)
ax1.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, linewidth=2)
for bar, val in zip(bars, df_clf['ROC-AUC']):
    ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
            f'{val:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax1.set_ylim(0.5, 1.0)
ax1.set_ylabel('ROC-AUC', fontweight='bold')
ax1.set_title('Classification Performance (ROC-AUC)', fontweight='bold', pad=10)
ax1.grid(axis='y', alpha=0.3)

# Middle Left: Classification Table
ax2 = fig.add_subplot(gs[1, 0])
ax2.axis('off')
table_data_clf = [['Dataset', 'ROC-AUC', 'Acc', 'F1'],
                 ['BBBP', '0.917', '0.900', '0.891'],
                 ['ClinTox', '0.910', '0.953', '0.947']]
table2 = ax2.table(cellText=table_data_clf, cellLoc='center', loc='center')
table2.auto_set_font_size(False)
table2.set_fontsize(10)
table2.scale(1, 2)
for j in range(4):
    table2[(0, j)].set_facecolor('#4472C4')
    table2[(0, j)].set_text_props(weight='bold', color='white')
ax2.set_title('Classification Results', fontweight='bold', pad=10)

# Middle Right: Regression Chart
ax3 = fig.add_subplot(gs[1, 1])
x_pos = np.arange(len(df_reg['Dataset']))
width = 0.35
bars1 = ax3.bar(x_pos - width/2, df_reg['RMSE'], width, label='RMSE', color='#ED7D31', edgecolor='black')
bars2 = ax3.bar(x_pos + width/2, df_reg['MAE'], width, label='MAE', color='#5B9BD5', edgecolor='black')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(df_reg['Dataset'])
ax3.set_ylabel('Error Value', fontweight='bold')
ax3.set_title('Regression Performance (RMSE & MAE)', fontweight='bold', pad=10)
ax3.legend()
ax3.grid(axis='y', alpha=0.3)
ax3.set_title('Regression Metrics', fontweight='bold', pad=10)

# Bottom: Regression Table
ax4 = fig.add_subplot(gs[2, :])
ax4.axis('off')
table_data_reg = [['Dataset', 'RMSE', 'MAE', 'Interpretation'],
                 ['ESOL (Solubility)', '1.1515', '0.8845', 'Lower is better'],
                 ['Lipophilicity (logD)', '0.8369', '0.6475', 'Lower is better']]
table4 = ax4.table(cellText=table_data_reg, cellLoc='center', loc='center', colWidths=[0.3, 0.2, 0.2, 0.3])
table4.auto_set_font_size(False)
table4.set_fontsize(11)
table4.scale(1, 2)
for j in range(4):
    table4[(0, j)].set_facecolor('#70AD47')
    table4[(0, j)].set_text_props(weight='bold', color='white')
ax4.set_title('Regression Results Summary', fontweight='bold', pad=20)

plt.savefig('./results/visualizations/05_Complete_Dashboard.png', dpi=300, bbox_inches='tight')
print('[OK] Saved: 05_Complete_Dashboard.png')
plt.close()

# ============================================================================
# 6. SUMMARY INFOGRAPHIC
# ============================================================================
fig, ax = plt.subplots(figsize=(14, 8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# Title
ax.text(5, 9.5, 'ADMET Prediction Model', fontsize=24, fontweight='bold', 
       ha='center', va='center')
ax.text(5, 9.0, 'Hasil Akhir Training & Evaluasi', fontsize=16, 
       ha='center', va='center', style='italic')

# Box 1: Classification
box1 = mpatches.FancyBboxPatch((0.5, 6), 4, 2.5, boxstyle="round,pad=0.1", 
                               facecolor='#4472C4', edgecolor='black', linewidth=2)
ax.add_patch(box1)
ax.text(2.5, 7.8, 'CLASSIFICATION', fontsize=14, fontweight='bold', 
       ha='center', va='center', color='white')
ax.text(2.5, 7.2, 'BBBP', fontsize=12, fontweight='bold', ha='center', color='white')
ax.text(2.5, 6.8, 'ROC-AUC: 0.917', fontsize=11, ha='center', color='white')
ax.text(2.5, 6.4, 'ClinTox (FDA)', fontsize=12, fontweight='bold', ha='center', color='white')
ax.text(2.5, 6.0, 'ROC-AUC: 0.910', fontsize=11, ha='center', color='white')

# Box 2: Regression
box2 = mpatches.FancyBboxPatch((5.5, 6), 4, 2.5, boxstyle="round,pad=0.1", 
                               facecolor='#70AD47', edgecolor='black', linewidth=2)
ax.add_patch(box2)
ax.text(7.5, 7.8, 'REGRESSION', fontsize=14, fontweight='bold', 
       ha='center', va='center', color='white')
ax.text(7.5, 7.2, 'ESOL', fontsize=12, fontweight='bold', ha='center', color='white')
ax.text(7.5, 6.8, 'RMSE: 1.15 | MAE: 0.88', fontsize=10, ha='center', color='white')
ax.text(7.5, 6.4, 'Lipophilicity', fontsize=12, fontweight='bold', ha='center', color='white')
ax.text(7.5, 6.0, 'RMSE: 0.84 | MAE: 0.65', fontsize=10, ha='center', color='white')

# Box 3: Key Metrics
box3 = mpatches.FancyBboxPatch((1, 3), 8, 2.5, boxstyle="round,pad=0.1", 
                               facecolor='#FFC000', edgecolor='black', linewidth=2)
ax.add_patch(box3)
ax.text(5, 5.0, 'KEY ACHIEVEMENTS', fontsize=14, fontweight='bold', 
       ha='center', va='center')
ax.text(5, 4.4, '* ROC-AUC > 0.90 untuk semua model klasifikasi', fontsize=11, ha='center')
ax.text(5, 3.9, '* Compatible dengan Python 3.14 (No DeepChem)', fontsize=11, ha='center')
ax.text(5, 3.4, '* Menggunakan RDKit + XGBoost', fontsize=11, ha='center')

# Footer
ax.text(5, 1.5, 'Model Ready for Production', fontsize=14, fontweight='bold', 
       ha='center', va='center', color='darkgreen')
ax.text(5, 1.0, 'D:\\School\\Gemastik\\results\\', fontsize=10, 
       ha='center', va='center', style='italic', color='gray')

plt.savefig('./results/visualizations/06_Summary_Infographic.png', dpi=300, bbox_inches='tight')
print('[OK] Saved: 06_Summary_Infographic.png')
plt.close()

print('\n' + '='*60)
print('ALL VISUALIZATIONS CREATED SUCCESSFULLY!')
print('='*60)
print('\nFiles saved in: ./results/visualizations/')
print('\nGenerated files:')
print('  1. 01_ROC_AUC_Comparison.png - ROC-AUC bar chart')
print('  2. 02_Classification_Table.png - Classification metrics table')
print('  3. 03_Regression_Metrics.png - RMSE & MAE comparison')
print('  4. 04_Regression_Table.png - Regression metrics table')
print('  5. 05_Complete_Dashboard.png - Full dashboard view')
print('  6. 06_Summary_Infographic.png - Summary infographic')
print('='*60)
