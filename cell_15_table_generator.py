# CELL 15: Generate All Results as PNG Tables

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.table import Table
import numpy as np
import pandas as pd
import os

# Create directory for tables
os.makedirs('./results/tables_png', exist_ok=True)

# ============================================================================
# DATA (From Previous Cells)
# ============================================================================

# Classification Results
classification_data = {
    'Dataset/Task': ['BBBP', 'ClinTox (FDA)', 'Tox21-NR-AR', 'Tox21-NR-ER', 
                     'Tox21-NR-AhR', 'Tox21-SR-HSE', 'Tox21-SR-MMP'],
    'ROC-AUC': [0.9167, 0.9098, 0.6754, 0.6823, 0.8745, 0.7583, 0.8590],
    'Accuracy': [0.8995, 0.9527, 0.9670, 0.8871, 0.8992, 0.9505, 0.8812],
    'F1-Score': [0.8910, 0.9467, 0.9614, 0.8537, 0.8854, 0.9323, 0.8646]
}

# Regression Results
regression_data = {
    'Dataset/Task': ['ESOL', 'Lipophilicity'],
    'RMSE': [1.1515, 0.8369],
    'MAE': [0.8845, 0.6475]
}

# Binding Affinity Results
binding_data = {
    'Model': ['XGBoost', 'Random Forest', 'MLP'],
    'RMSE': [0.7329, 0.7355, 0.7183],
    'MAE': [0.5416, 0.5206, 0.5186],
    'R2': [0.7053, 0.7032, 0.7169],
    'Pearson R': [0.8425, 0.8395, 0.8601]
}

df_clf = pd.DataFrame(classification_data)
df_reg = pd.DataFrame(regression_data)
df_ba = pd.DataFrame(binding_data)

# ============================================================================
# TABLE 1: Classification Results
# ============================================================================
fig, ax = plt.subplots(figsize=(14, 5))
ax.axis('off')
ax.axis('tight')

# Title
ax.set_title('Tabel 1: Hasil Evaluasi Model Klasifikasi ADMET', 
             fontsize=16, fontweight='bold', pad=20)

# Create table data
table_data = [['Dataset/Task', 'ROC-AUC', 'Accuracy', 'F1-Score']]
for idx, row in df_clf.iterrows():
    table_data.append([
        row['Dataset/Task'],
        f"{row['ROC-AUC']:.4f}",
        f"{row['Accuracy']:.4f}",
        f"{row['F1-Score']:.4f}"
    ])

# Create table
table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                colWidths=[0.35, 0.2, 0.2, 0.2])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

# Style header
for j in range(4):
    cell = table[(0, j)]
    cell.set_facecolor('#4472C4')
    cell.set_text_props(weight='bold', color='white', fontsize=12)
    cell.set_height(0.08)

# Style rows
colors = ['#E7E6E6', '#D9E1F2']
for i in range(1, len(table_data)):
    for j in range(4):
        cell = table[(i, j)]
        cell.set_facecolor(colors[i % 2])
        if j == 0:
            cell.set_text_props(weight='bold')
        # Highlight good ROC-AUC (>0.85)
        if j == 1 and float(table_data[i][j]) >= 0.85:
            cell.set_facecolor('#90EE90')  # Light green

plt.savefig('./results/tables_png/Table1_Classification_Results.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print('[OK] Saved: Table1_Classification_Results.png')
plt.close()

# ============================================================================
# TABLE 2: Regression Results
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.axis('off')
ax.axis('tight')

ax.set_title('Tabel 2: Hasil Evaluasi Model Regresi ADMET', 
             fontsize=16, fontweight='bold', pad=20)

table_data = [['Dataset/Task', 'RMSE', 'MAE']]
for idx, row in df_reg.iterrows():
    table_data.append([
        row['Dataset/Task'],
        f"{row['RMSE']:.4f}",
        f"{row['MAE']:.4f}"
    ])

table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                colWidths=[0.4, 0.3, 0.3])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

for j in range(3):
    cell = table[(0, j)]
    cell.set_facecolor('#70AD47')
    cell.set_text_props(weight='bold', color='white', fontsize=12)

colors = ['#E2EFDA', '#C6E0B4']
for i in range(1, len(table_data)):
    for j in range(3):
        cell = table[(i, j)]
        cell.set_facecolor(colors[i % 2])
        if j == 0:
            cell.set_text_props(weight='bold')

plt.savefig('./results/tables_png/Table2_Regression_Results.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print('[OK] Saved: Table2_Regression_Results.png')
plt.close()

# ============================================================================
# TABLE 3: Binding Affinity Results
# ============================================================================
fig, ax = plt.subplots(figsize=(14, 4))
ax.axis('off')
ax.axis('tight')

ax.set_title('Tabel 3: Perbandingan Model Binding Affinity (BACE Dataset)', 
             fontsize=16, fontweight='bold', pad=20)

table_data = [['Model', 'RMSE', 'MAE', 'R2', 'Pearson R']]
for idx, row in df_ba.iterrows():
    table_data.append([
        row['Model'],
        f"{row['RMSE']:.4f}",
        f"{row['MAE']:.4f}",
        f"{row['R2']:.4f}",
        f"{row['Pearson R']:.4f}"
    ])

table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                colWidths=[0.25, 0.15, 0.15, 0.15, 0.15])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

# Header style
for j in range(5):
    cell = table[(0, j)]
    cell.set_facecolor('#ED7D31')
    cell.set_text_props(weight='bold', color='white', fontsize=12)

colors = ['#FCE4D6', '#F8CBAD']
for i in range(1, len(table_data)):
    for j in range(5):
        cell = table[(i, j)]
        cell.set_facecolor(colors[i % 2])
        if j == 0:
            cell.set_text_props(weight='bold')
        # Highlight best values
        if i > 0:
            if j in [1, 2]:  # RMSE, MAE - lower is better
                if float(table_data[i][j]) <= min([float(table_data[k][j]) for k in range(1, len(table_data))]):
                    cell.set_facecolor('#90EE90')
            elif j in [3, 4]:  # R2, Pearson - higher is better
                if float(table_data[i][j]) >= max([float(table_data[k][j]) for k in range(1, len(table_data))]):
                    cell.set_facecolor('#90EE90')

plt.savefig('./results/tables_png/Table3_Binding_Affinity_Results.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print('[OK] Saved: Table3_Binding_Affinity_Results.png')
plt.close()

# ============================================================================
# COMBINED SUMMARY TABLE
# ============================================================================
fig = plt.figure(figsize=(16, 10))

# Main title
fig.suptitle('ADMET Prediction Model - Complete Results Summary', 
             fontsize=20, fontweight='bold', y=0.98)

# Create 3 subplots vertically
gs = fig.add_gridspec(3, 1, hspace=0.4, height_ratios=[1.2, 0.8, 1])

# Table 1
ax1 = fig.add_subplot(gs[0])
ax1.axis('off')
table_data = [['Dataset/Task', 'ROC-AUC', 'Accuracy', 'F1-Score']]
for idx, row in df_clf.iterrows():
    table_data.append([
        row['Dataset/Task'],
        f"{row['ROC-AUC']:.4f}",
        f"{row['Accuracy']:.4f}",
        f"{row['F1-Score']:.4f}"
    ])
table1 = ax1.table(cellText=table_data, cellLoc='center', loc='center',
                   colWidths=[0.35, 0.2, 0.2, 0.2])
table1.auto_set_font_size(False)
table1.set_fontsize(9)
table1.scale(1, 1.8)
for j in range(4):
    table1[(0, j)].set_facecolor('#4472C4')
    table1[(0, j)].set_text_props(weight='bold', color='white')
ax1.set_title('Tabel 1: Klasifikasi Results (7 Tasks)', fontweight='bold', pad=10)

# Table 2
ax2 = fig.add_subplot(gs[1])
ax2.axis('off')
table_data = [['Dataset/Task', 'RMSE', 'MAE']]
for idx, row in df_reg.iterrows():
    table_data.append([
        row['Dataset/Task'],
        f"{row['RMSE']:.4f}",
        f"{row['MAE']:.4f}"
    ])
table2 = ax2.table(cellText=table_data, cellLoc='center', loc='center',
                   colWidths=[0.4, 0.3, 0.3])
table2.auto_set_font_size(False)
table2.set_fontsize(9)
table2.scale(1, 1.8)
for j in range(3):
    table2[(0, j)].set_facecolor('#70AD47')
    table2[(0, j)].set_text_props(weight='bold', color='white')
ax2.set_title('Tabel 2: Regresi Results (2 Tasks)', fontweight='bold', pad=10)

# Table 3
ax3 = fig.add_subplot(gs[2])
ax3.axis('off')
table_data = [['Model', 'RMSE', 'MAE', 'R2', 'Pearson R']]
for idx, row in df_ba.iterrows():
    table_data.append([
        row['Model'],
        f"{row['RMSE']:.4f}",
        f"{row['MAE']:.4f}",
        f"{row['R2']:.4f}",
        f"{row['Pearson R']:.4f}"
    ])
table3 = ax3.table(cellText=table_data, cellLoc='center', loc='center',
                   colWidths=[0.25, 0.15, 0.15, 0.15, 0.15])
table3.auto_set_font_size(False)
table3.set_fontsize(9)
table3.scale(1, 1.8)
for j in range(5):
    table3[(0, j)].set_facecolor('#ED7D31')
    table3[(0, j)].set_text_props(weight='bold', color='white')
ax3.set_title('Tabel 3: Binding Affinity Results (3 Models)', fontweight='bold', pad=10)

plt.savefig('./results/tables_png/Combined_All_Results.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print('[OK] Saved: Combined_All_Results.png')
plt.close()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print('\n' + '='*70)
print(' '*20 + 'ALL TABLES GENERATED SUCCESSFULLY!')
print('='*70)
print('\nFiles saved in: ./results/tables_png/')
print('\nGenerated PNG Tables:')
print('  1. Table1_Classification_Results.png')
print('  2. Table2_Regression_Results.png')
print('  3. Table3_Binding_Affinity_Results.png')
print('  4. Combined_All_Results.png')
print('\n' + '='*70)
print(' '*25 + 'CELL 15 COMPLETED!')
print('='*70)