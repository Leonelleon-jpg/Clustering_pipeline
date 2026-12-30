import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.io import loadmat
from scipy.spatial.distance import pdist, squareform
import pandas as pd

def flatten_matlab_1d(obj):
    """Convert MATLAB object arrays like array(['GSM...'], dtype='<U10')
    into a plain Python string Index for pandas alignment.
    """
    out = []
    for item in np.ravel(obj):
        if isinstance(item, np.ndarray):
            if item.size == 0:
                out.append('')
            else:
                out.append(str(item.reshape(-1)[0]))
        elif isinstance(item, bytes):
            out.append(item.decode('utf-8'))
        else:
            out.append(str(item))
    return out

def flatten_reaction_names(obj):
    """Convert reaction names from MATLAB arrays to plain column labels."""
    out = []
    for item in np.ravel(obj):
        if isinstance(item, np.ndarray):
            if item.size == 0:
                out.append('')
            else:
                out.append(str(item.reshape(-1)[0]))
        elif isinstance(item, bytes):
            out.append(item.decode('utf-8'))
        else:
            out.append(str(item))
    return out

# ==============================================================================
# 1. DATA LOADING
# ==============================================================================
print("Loading metabolic data...")

# Keeping original file names and MATLAB keys as they correspond to your local files
data = loadmat('DatosClustering_Norma2_Diabético_todos.mat')
rxns_names = flatten_reaction_names(data['TodasLasReacciones'][:, 0])
mat_names = flatten_matlab_1d(data['nombresClustering'][0, :])
flux_matrix = pd.DataFrame(data['MatrizClustering'], columns=rxns_names, index=mat_names)

# ==============================================================================
# 2. STRUCTURAL CALCULATIONS (X and Y axes)
# ==============================================================================
presence_matrix = (flux_matrix.values != 0) & (~np.isnan(flux_matrix.values))
num_reactions = np.sum(presence_matrix, axis=1) # X axis

jaccard_distance = pdist(presence_matrix, metric='jaccard')
jaccard_similarity_matrix = 1.0 - squareform(jaccard_distance)

average_similarity = []
for i in range(jaccard_similarity_matrix.shape[0]):
    similarities_i = jaccard_similarity_matrix[i, :]
    mean_sim = np.mean(np.delete(similarities_i, i))
    average_similarity.append(mean_sim) # Y axis

# ==============================================================================
# 3. EXTRACTION OF MODELING DIMENSIONS (Color and Size)
# ==============================================================================

# SIZE Dimension: Total Metabolic Cost (Sum of absolute flux values)
total_metabolic_cost = flux_matrix.abs().sum(axis=1)

# COLOR Dimension: Phenotypic Performance (Test 5)
gluconeogenesis_reaction = 'EX_glc(e)' # Change to your actual target reaction ID
if gluconeogenesis_reaction in flux_matrix.columns:
    metabolic_marker = flux_matrix[gluconeogenesis_reaction].values
else:
    # Fallback to Average Flux per reaction if the specific marker is missing
    metabolic_marker = total_metabolic_cost / num_reactions 

# Create DataFrame for Seaborn plotting
df_plot = pd.DataFrame({
    'Coverage': num_reactions,
    'Similarity': average_similarity,
    'Marker_Flux': metabolic_marker,
    'Metabolic_Cost': total_metabolic_cost
})

# ==============================================================================
# 4. 4D VISUALIZATION
# ==============================================================================
sns.set_theme(style="whitegrid")
plt.figure(figsize=(11, 7))

# Create the scatter plot
scatter = sns.scatterplot(
    data=df_plot,
    x='Coverage', 
    y='Similarity',
    hue='Marker_Flux',      # COLOR = Glucose Production / ATP / FVA Range
    size='Metabolic_Cost',  # SIZE = Total sum of absolute fluxes
    sizes=(30, 350),        # Size range for the points
    palette="magma",        # Continuous palette (dark to bright)
    edgecolor="black",
    linewidth=0.5,
    alpha=0.85
)

# Adjust legends
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)

plt.title("Metabolic Models Evaluation: Structure, Efficiency, and Cost", 
        fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Number of Reactions (Model Coverage)", fontsize=12, fontweight='bold')
plt.ylabel("Average Structural Similarity (Jaccard Index)", fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('Metabolic_Validation_Plot.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'Metabolic_Validation_Plot.png'")
plt.show()