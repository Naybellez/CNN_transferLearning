from Plot_P4 import plot_boxplots, plot_boxplot2
#from openNsave_selectedColsPickle import all_df
import matplotlib.pyplot as plt
import pandas as pd 

# chance = 46 / 360 ≈ 0.1278, or about 12.78% rounding up to 13%
# if model always chooses the same direction and our data is not even (which it is not - see true label histogram)
# RANDOM CHANCE LEVEL IS: 0.3150 or 31.5%  rounded up to 32%

# theoretical chance = 47/360 = 0.1306 = 13%
path = "/media/noli/Expansion/P4_saves/lowerLR/R1/results_pkls/selected_cols/"
all_df = pd.read_pickle(path+"all_df2.pkl")
 
AlwaysGuessC_level = 32
theoretical_chance = 13

#save_loc = "/media/noli/Expansion/P4_saves/R1/results_pkls/Selected_cols/"
save_loc =path
#plot_boxplots(all_df, 'TESTAccBase', randomChanceLevel=random_chance_level)
#plot_boxplots(all_df, 'TESTAccPeakDist', randomChanceLevel=random_chance_level)
#print(all_df['model_name'].unique())

print("Investigating why so many datapoints")

print(f"Length of list in a single test_labels cell {len(all_df['test_labels'].iloc[0])}") # one row per prediction
all_df = all_df.drop_duplicates(subset=["model_name", "resolution", "seed"])
#print(all_df.head(11))
plot_boxplot2(all_df,'TESTAccBase', ChanceL1=AlwaysGuessC_level, ChanceL2=theoretical_chance)
plt.savefig(save_loc+"P4_1e5_BASEACC_box_TEST.png", dpi=500)
plt.show()
plot_boxplot2(all_df,'TESTAccPeakDist')
plt.savefig(save_loc+"P4_1e5_PEAKDIST_box_TEST.png",dpi=500)
plt.show()