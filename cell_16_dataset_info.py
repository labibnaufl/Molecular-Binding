# CELL 16: Dataset Information Table

import matplotlib.pyplot as plt
import pandas as pd
import os

# Create directory
os.makedirs('./results/tables_png', exist_ok=True)

# ============================================================================
# DATASET INFORMATION
# ============================================================================

dataset_info = {
    'Dataset': [
        'BBBP',
        'ClinTox (FDA)',
        'Tox21-NR-AR',
        'Tox21-NR-ER',
        'Tox21-NR-AhR',
        'Tox21-SR-HSE',
        'Tox21-SR-MMP',
        'ESOL',
        'Lipophilicity',
        'BACE'
    ],
    'Samples': [
        '2,050',
        '1,484',
        '7,831',
        '7,831',
        '7,831',
        '7,831',
        '7,831',
        '1,128',
        '4,200',
        '1,513'
    ],
    'Task Type': [
        'Binary Classification',
        'Binary Classification',
        'Binary Classification',
        'Binary Classification',
        'Binary Classification',
        'Binary Classification',
        'Binary Classification',
        'Regression',
        'Regression',
        'Regression'
    ],
    'Target/Label': [
        'Blood-Brain Barrier Penetration',
        'FDA Approval Status',
        'Nuclear Receptor - Androgen Receptor',
        'Nuclear Receptor - Estrogen Receptor',
        'Nuclear Receptor - Aryl Hydrocarbon',
        'Stress Response - Heat Shock',
        'Stress Response - Mitochondrial Membrane',
        'Aqueous Solubility (log mol/L)',
        'Distribution Coefficient (logD)',
        'Binding Affinity (pIC50)'
    ],
    'Description': [
        'Predicts blood-brain barrier penetration',
        'Predicts FDA drug approval',
        'Toxicity: Androgen receptor signaling',
        'Toxicity: Estrogen receptor signaling',
        'Toxicity: Aryl hydrocarbon receptor',
        'Toxicity: Heat shock response',
        'Toxicity: Mitochondrial damage',
        'Aqueous solubility prediction',
        'Lipophilicity measurement',
        'Protein-ligand binding affinity'
    ]
}

df_datasets = pd.DataFrame(dataset_info)

# ============================================================================
# CREATE DATASET INFORMATION TABLE
# ============================================================================
fig, ax = plt.subplots(figsize=(18, 8))
ax.axis('off')
ax.axis('tight')

# Title
ax.set_title('Dataset Information Summary - ADMET Prediction Model\n(Python 3.14 Compatible - No DeepChem)', 
             fontsize=16, fontweight='bold', pad=20)

# Create table
table_data = [['Dataset', 'Samples', 'Task Type', 'Target/Label', 'Description']]
for idx, row in df_datasets.iterrows():
    table_data.append([
        row['Dataset'],
        row['Samples'],
        row['Task Type'],
        row['Target/Label'],
        row['Description']
    ])

table = ax.table(cellText=table_data, cellLoc='left', loc='center',
                colWidths=[0.12, 0.08, 0.14, 0.26, 0.35])

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2.2)

# Style header
for j in range(5):
    cell = table[(0, j)]
    cell.set_facecolor('#2E5090')
    cell.set_text_props(weight='bold', color='white', fontsize=10)
    cell.set_height(0.06)

# Style rows with alternating colors
classification_color = ['#D6EAF8', '#AED6F1']  # Light blue
regression_color = ['#D5F5E3', '#ABEBC6']       # Light green

for i in range(1, len(table_data)):
    task_type = table_data[i][2]
    if 'Classification' in task_type:
        colors = classification_color
    else:
        colors = regression_color
    
    for j in range(5):
        cell = table[(i, j)]
        cell.set_facecolor(colors[i % 2])
        if j == 0:
            cell.set_text_props(weight='bold', fontsize=9)
        else:
            cell.set_text_props(fontsize=8)

# Add legend
legend_text = "■ Classification Tasks    ■ Regression Tasks"
ax.text(0.5, -0.02, legend_text, transform=ax.transAxes, 
        fontsize=10, ha='center', style='italic')

plt.savefig('./results/tables_png/Dataset_Information_Summary.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print('[OK] Saved: Dataset_Information_Summary.png')
plt.close()

# ============================================================================
# CREATE COMPACT DATASET STATISTICS TABLE
# ============================================================================
fig, ax = plt.subplots(figsize=(14, 6))
ax.axis('off')
ax.axis('tight')

# Title
ax.set_title('Dataset Statistics Summary', 
             fontsize=18, fontweight='bold', pad=20)

# Summary statistics
summary_data = [
    ['Category', 'Count', 'Total Samples', 'Datasets'],
    ['Classification', '7 tasks', '~33,000', 'BBBP, ClinTox, Tox21 (5 tasks)'],
    ['Regression', '3 tasks', '~6,841', 'ESOL, Lipophilicity, BACE'],
    ['Total', '10 tasks', '~39,841', 'All datasets combined']
]

table = ax.table(cellText=summary_data, cellLoc='center', loc='center',
                colWidths=[0.2, 0.15, 0.2, 0.4])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

# Style header
for j in range(4):
    cell = table[(0, j)]
    cell.set_facecolor('#8E44AD')
    cell.set_text_props(weight='bold', color='white', fontsize=11)

# Style rows
colors = ['#E8DAEF', '#D2B4DE']
for i in range(1, len(summary_data)):
    for j in range(4):
        cell = table[(i, j)]
        cell.set_facecolor(colors[i % 2])
        if j == 0:
            cell.set_text_props(weight='bold')

plt.savefig('./results/tables_png/Dataset_Statistics_Summary.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print('[OK] Saved: Dataset_Statistics_Summary.png')
plt.close()

# ============================================================================
# COMBINED DATASET OVERVIEW
# ============================================================================
fig = plt.figure(figsize=(16, 12))

# Main title
fig.suptitle('Complete Dataset Overview - ADMET Prediction Model', 
             fontsize=20, fontweight='bold', y=0.98)

# Create grid layout
gs = fig.add_gridspec(2, 1, hspace=0.3, height_ratios=[1.8, 1])

# Top: Detailed dataset information
ax1 = fig.add_subplot(gs[0])
ax1.axis('off')
table_data = [['Dataset', 'Samples', 'Task Type', 'Target/Label', 'Description']]
for idx, row in df_datasets.iterrows():
    table_data.append([
        row['Dataset'],
        row['Samples'],
        row['Task Type'],
        row['Target/Label'],
        row['Description']
    ])

table1 = ax1.table(cellText=table_data, cellLoc='left', loc='center',
                   colWidths=[0.12, 0.08, 0.14, 0.26, 0.35])
table1.auto_set_font_size(False)
table1.set_fontsize(8)
table1.scale(1, 1.8)

# Header style
for j in range(5):
    table1[(0, j)].set_facecolor('#2E5090')
    table1[(0, j)].set_text_props(weight='bold', color='white')

# Row colors
for i in range(1, len(table_data)):
    task_type = table_data[i][2]
    if 'Classification' in task_type:
        colors = ['#D6EAF8', '#AED6F1']
    else:
        colors = ['#D5F5E3', '#ABEBC6']
    for j in range(5):
        table1[(i, j)].set_facecolor(colors[i % 2])
        if j == 0:
            table1[(i, j)].set_text_props(weight='bold')

ax1.set_title('Detailed Dataset Information', fontweight='bold', pad=10, fontsize=14)

# Bottom: Summary statistics
ax2 = fig.add_subplot(gs[1])
ax2.axis('off')
summary_data = [
    ['Category', 'Count', 'Total Samples', 'Datasets Included'],
    ['Classification', '7 tasks', '~33,000 samples', 'BBBP, ClinTox, Tox21 (5 tasks)'],
    ['Regression', '3 tasks', '~6,841 samples', 'ESOL, Lipophilicity, BACE'],
    ['Total', '10 tasks', '~39,841 samples', 'All datasets from MoleculeNet']
]

table2 = ax2.table(cellText=summary_data, cellLoc='center', loc='center',
                   colWidths=[0.2, 0.15, 0.25, 0.35])
table2.auto_set_font_size(False)
table2.set_fontsize(9)
table2.scale(1, 1.8)

for j in range(4):
    table2[(0, j)].set_facecolor('#8E44AD')
    table2[(0, j)].set_text_props(weight='bold', color='white')

colors = ['#E8DAEF', '#D2B4DE']
for i in range(1, len(summary_data)):
    for j in range(4):
        table2[(i, j)].set_facecolor(colors[i % 2])
        if j == 0:
            table2[(i, j)].set_text_props(weight='bold')

ax2.set_title('Dataset Statistics Summary', fontweight='bold', pad=10, fontsize=14)

plt.savefig('./results/tables_png/Complete_Dataset_Overview.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print('[OK] Saved: Complete_Dataset_Overview.png')
plt.close()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print('\n' + '='*70)
print(' '*20 + 'DATASET TABLES GENERATED SUCCESSFULLY!')
print('='*70)
print('\nFiles saved in: ./results/tables_png/')
print('\nGenerated PNG Tables:')
print('  1. Dataset_Information_Summary.png')
print('  2. Dataset_Statistics_Summary.png')
print('  3. Complete_Dataset_Overview.png')
print('\n' + '='*70)
print(' '*25 + 'CELL 16 COMPLETED!')
print('='*70)