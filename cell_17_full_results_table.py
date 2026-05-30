# CELL 17: Complete Full Results Table (PNG)
# Generates ONE comprehensive table with all results

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

# Create directory
os.makedirs('./results/tables_png', exist_ok=True)

# ============================================================================
# COMPLETE RESULTS DATA (From Cell 14)
# ============================================================================

# Classification Results
classification_results = [
    ['BBBP', 0.9167, 0.8995, 0.8910],
    ['ClinTox (FDA)', 0.9098, 0.9527, 0.9467],
    ['Tox21-NR-AR', 0.6754, 0.9670, 0.9614],
    ['Tox21-NR-ER', 0.6823, 0.8871, 0.8537],
    ['Tox21-NR-AhR', 0.8745, 0.8992, 0.8854],
    ['Tox21-SR-HSE', 0.7583, 0.9505, 0.9323],
    ['Tox21-SR-MMP', 0.8590, 0.8812, 0.8646]
]

# Regression Results
regression_results = [
    ['ESOL (Solubility)', 1.1515, 0.8845],
    ['Lipophilicity (logD)', 0.8369, 0.6475]
]

# Binding Affinity Results (BACE)
binding_results = [
    ['XGBoost', 0.7329, 0.5416, 0.7053, 0.8425],
    ['Random Forest', 0.7355, 0.5206, 0.7032, 0.8395],
    ['MLP', 0.7183, 0.5186, 0.7169, 0.8601]
]

# ============================================================================
# CREATE FULL COMPREHENSIVE TABLE
# ============================================================================
fig = plt.figure(figsize=(18, 12))

# Main title
fig.suptitle('Complete ADMET Model Results Summary\nAll Tasks and Performance Metrics', 
             fontsize=20, fontweight='bold', y=0.98)

# Create grid layout with 3 sections
gs = fig.add_gridspec(3, 1, hspace=0.35, height_ratios=[1.5, 0.8, 1])

# ============================================================================
# SECTION 1: Classification Results
# ============================================================================
ax1 = fig.add_subplot(gs[0])
ax1.axis('off')

# Title for section
ax1.text(0.5, 0.95, 'TABLE 1: Classification Results (7 Tasks)', 
         transform=ax1.transAxes, fontsize=14, fontweight='bold', 
         ha='center', va='top', color='#2E5090')

# Create classification table
clf_data = [['Dataset/Task', 'ROC-AUC', 'Accuracy', 'F1-Score']]
clf_data.extend(classification_results)

table1 = ax1.table(cellText=clf_data, cellLoc='center', loc='center',
                   colWidths=[0.35, 0.2, 0.2, 0.2])
table1.auto_set_font_size(False)
table1.set_fontsize(10)
table1.scale(1, 2)

# Header style
for j in range(4):
    table1[(0, j)].set_facecolor('#4472C4')
    table1[(0, j)].set_text_props(weight='bold', color='white', fontsize=11)

# Row styles - alternate colors
for i in range(1, len(clf_data)):
    for j in range(4):
        cell = table1[(i, j)]
        # Alternate row colors
        if i % 2 == 0:
            cell.set_facecolor('#E7E6E6')
        else:
            cell.set_facecolor('#D9E1F2')
        
        # Bold dataset names
        if j == 0:
            cell.set_text_props(weight='bold')
        
        # Highlight ROC-AUC >= 0.85
        if j == 1 and float(clf_data[i][j]) >= 0.85:
            cell.set_facecolor('#90EE90')  # Light green

# Add note
ax1.text(0.5, -0.02, 'Note: Green cells indicate ROC-AUC >= 0.85 (excellent performance)', 
         transform=ax1.transAxes, fontsize=9, ha='center', style='italic', color='green')

# ============================================================================
# SECTION 2: Regression Results
# ============================================================================
ax2 = fig.add_subplot(gs[1])
ax2.axis('off')

# Title
ax2.text(0.5, 0.95, 'TABLE 2: Regression Results (2 Tasks)', 
         transform=ax2.transAxes, fontsize=14, fontweight='bold',
         ha='center', va='top', color='#1F5F1F')

# Create regression table
reg_data = [['Dataset/Task', 'RMSE', 'MAE']]
reg_data.extend(regression_results)

table2 = ax2.table(cellText=reg_data, cellLoc='center', loc='center',
                   colWidths=[0.4, 0.3, 0.3])
table2.auto_set_font_size(False)
table2.set_fontsize(10)
table2.scale(1, 2)

# Header style
for j in range(3):
    table2[(0, j)].set_facecolor('#70AD47')
    table2[(0, j)].set_text_props(weight='bold', color='white', fontsize=11)

# Row styles
for i in range(1, len(reg_data)):
    for j in range(3):
        cell = table2[(i, j)]
        if i % 2 == 0:
            cell.set_facecolor('#E2EFDA')
        else:
            cell.set_facecolor('#C6E0B4')
        
        if j == 0:
            cell.set_text_props(weight='bold')

# ============================================================================
# SECTION 3: Binding Affinity Results
# ============================================================================
ax3 = fig.add_subplot(gs[2])
ax3.axis('off')

# Title
ax3.text(0.5, 0.95, 'TABLE 3: Binding Affinity Results - BACE Dataset (3 Models)', 
         transform=ax3.transAxes, fontsize=14, fontweight='bold',
         ha='center', va='top', color='#8B4513')

# Create binding affinity table
ba_data = [['Model', 'RMSE', 'MAE', 'R²', 'Pearson R']]
ba_data.extend(binding_results)

table3 = ax3.table(cellText=ba_data, cellLoc='center', loc='center',
                   colWidths=[0.25, 0.15, 0.15, 0.15, 0.15])
table3.auto_set_font_size(False)
table3.set_fontsize(10)
table3.scale(1, 2)

# Header style
for j in range(5):
    table3[(0, j)].set_facecolor('#ED7D31')
    table3[(0, j)].set_text_props(weight='bold', color='white', fontsize=11)

# Row styles with best value highlighting
for i in range(1, len(ba_data)):
    for j in range(5):
        cell = table3[(i, j)]
        if i % 2 == 0:
            cell.set_facecolor('#FCE4D6')
        else:
            cell.set_facecolor('#F8CBAD')
        
        if j == 0:
            cell.set_text_props(weight='bold')

# Save the complete table
plt.savefig('./results/tables_png/FULL_RESULTS_TABLE.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print('[OK] Saved: FULL_RESULTS_TABLE.png')
plt.close()

# ============================================================================
# ALTERNATIVE: SIDE-BY-SIDE COMPACT VERSION
# ============================================================================
fig2, axes = plt.subplots(1, 3, figsize=(20, 6))

# Table 1: Classification
ax1 = axes[0]
ax1.axis('off')
ax1.set_title('Classification\n(7 Tasks)', fontweight='bold', fontsize=12, pad=10)
clf_display = [['Dataset', 'ROC-AUC']]
for row in classification_results:
    clf_display.append([row[0], f"{row[1]:.4f}"])

table1 = ax1.table(cellText=clf_display, cellLoc='center', loc='center',
                   colWidths=[0.6, 0.4])
table1.auto_set_font_size(False)
table1.set_fontsize(9)
table1.scale(1, 2)

for j in range(2):
    table1[(0, j)].set_facecolor('#4472C4')
    table1[(0, j)].set_text_props(weight='bold', color='white')

for i in range(1, len(clf_display)):
    for j in range(2):
        cell = table1[(i, j)]
        cell.set_facecolor('#D9E1F2' if i % 2 else '#E7E6E6')
        if j == 0:
            cell.set_text_props(weight='bold')
        if j == 1 and float(clf_display[i][j]) >= 0.85:
            cell.set_facecolor('#90EE90')

# Table 2: Regression
ax2 = axes[1]
ax2.axis('off')
ax2.set_title('Regression\n(2 Tasks)', fontweight='bold', fontsize=12, pad=10)
reg_display = [['Dataset', 'RMSE']]
for row in regression_results:
    reg_display.append([row[0], f"{row[1]:.4f}"])

table2 = ax2.table(cellText=reg_display, cellLoc='center', loc='center',
                   colWidths=[0.6, 0.4])
table2.auto_set_font_size(False)
table2.set_fontsize(9)
table2.scale(1, 2)

for j in range(2):
    table2[(0, j)].set_facecolor('#70AD47')
    table2[(0, j)].set_text_props(weight='bold', color='white')

for i in range(1, len(reg_display)):
    for j in range(2):
        cell = table2[(i, j)]
        cell.set_facecolor('#C6E0B4' if i % 2 else '#E2EFDA')
        if j == 0:
            cell.set_text_props(weight='bold')

# Table 3: Binding Affinity
ax3 = axes[2]
ax3.axis('off')
ax3.set_title('Binding Affinity\n(3 Models)', fontweight='bold', fontsize=12, pad=10)
ba_display = [['Model', 'RMSE', 'R²']]
for row in binding_results:
    ba_display.append([row[0], f"{row[1]:.4f}", f"{row[3]:.4f}"])

table3 = ax3.table(cellText=ba_display, cellLoc='center', loc='center',
                   colWidths=[0.4, 0.3, 0.3])
table3.auto_set_font_size(False)
table3.set_fontsize(9)
table3.scale(1, 2)

for j in range(3):
    table3[(0, j)].set_facecolor('#ED7D31')
    table3[(0, j)].set_text_props(weight='bold', color='white')

for i in range(1, len(ba_display)):
    for j in range(3):
        cell = table3[(i, j)]
        cell.set_facecolor('#F8CBAD' if i % 2 else '#FCE4D6')
        if j == 0:
            cell.set_text_props(weight='bold')

plt.suptitle('ADMET Model Results - Side by Side Comparison', 
             fontsize=16, fontweight='bold', y=1.02)
plt.savefig('./results/tables_png/FULL_RESULTS_SIDE_BY_SIDE.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print('[OK] Saved: FULL_RESULTS_SIDE_BY_SIDE.png')
plt.close()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print('\n' + '='*70)
print(' '*20 + 'FULL RESULTS TABLES GENERATED!')
print('='*70)
print('\nGenerated PNG files:')
print('  1. FULL_RESULTS_TABLE.png')
print('     - Complete table with all 3 sections (vertical layout)')
print('  2. FULL_RESULTS_SIDE_BY_SIDE.png')
print('     - Compact side-by-side comparison')
print('\nLocation: ./results/tables_png/')
print('='*70)