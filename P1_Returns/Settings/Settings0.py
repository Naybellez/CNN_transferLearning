import random
import os
from Dir_learning.P4_transferLearning.P1_Returns.src.modelCards import Cards, return_card

local_path = "../././" # Replace with local path
save_dir = local_path+"/Dir_learning/P4_transferLearning/P1_Returns/saves/"
datapath = local_path+"antvis/optics/AugmentedDS_IDSW/"

model_name = "2c2l" # Replace with name of model to train
epochs = 60 # number of training epochs
learning_rate = 1e-4
batchsize = 64 # 32 # change to 32 for 6c3l
output_linlay = 11 
loss_fn = ['MSE']
optim = 'adam'

project_name = f"P1R_{model_name}_{epochs}E_ 1e-4_{optim}"
full_path = save_dir+f"P1R/{model_name}/{project_name}"
if not os.path.exists(full_path):
    os.makedirs(full_path)
save_location = full_path



# create list of random seed values
seeds = []
while len(seeds) <= 10:
    seeds.append(random.randint(1000))

cards = Cards()
modelcards = cards.modelcards

# get resolution cards for looping
resolutioncards = cards.resolutioncards
resolutioncard_452 = return_card(resolutioncards, key='resolution', targetValue=[452, 144])[0]
resolutioncard_226 = return_card(resolutioncards, key='resolution', targetValue=[226, 72])[0]
resolutioncard_113 = return_card(resolutioncards, key='resolution', targetValue=[113, 36])[0]
resolutioncard_57 = return_card(resolutioncards, key='resolution', targetValue=[57, 18])[0]
resolutioncard_29 = return_card(resolutioncards, key='resolution', targetValue=[29, 9])[0]
# add to list for looping
all_recards = [resolutioncard_452,resolutioncard_226,resolutioncard_113,resolutioncard_57,resolutioncard_29]