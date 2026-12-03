# fucntions for compatibility with WANB - Reduced to only those functions in use
import torch.nn as nn

def set_lossfn(lf):
    print(f"set_lossfn    lf  {lf}")
    if isinstance(lf, list):
        lf = lf[0]
    if lf =='MSE':
        loss_fn = nn.MSELoss()
    elif lf == 'CrossEntropy':
        loss_fn = nn.CrossEntropyLoss()
    else:
        loss_fn = lf
    return loss_fn


def getAcc_fromdict(listdict):
    baseacc = []
    MSE = []
    MAE = []
    peak = []
    for item in listdict:
        baseacc.append(item['baseAcc'])
        MSE.append(item['MSE'])
        MAE.append(item['MAE'])
        peak.append(item['peakDist'])
    return baseacc, MSE, MAE, peak