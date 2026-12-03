import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Create historgram of labels (direciton learning task) to view distribution

local_path = "../././../"
all_df=pd.read_pickle(local_path+"/P4_saves/R1/results_pkls/Selected_cols/all_df2.pkl")

justLabels = all_df['test_labels']
print(justLabels[0])

max_labs = [np.array(i).argmax() for i in justLabels]
print(max_labs[0])

plt.hist(max_labs, bins=range(0, 360), edgecolor='black')
plt.savefig(local_path+"/P4_saves/R1/results_pkls/Selected_cols/TestLabelDistHist.png", dpi=500)
plt.show()