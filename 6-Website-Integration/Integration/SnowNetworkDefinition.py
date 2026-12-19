#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 12/14/26
#Purpose: The pieces of the 1980 to 2020 snow network needed to run a saved checkpoint on the website: the hurdle architecture, the input column order, the normalizer, the prediction heads, and the checkpoint loader.
#Notes: Copied line for line from 4-Define-Neural-Network/ERA5-Model/Neural-Network-(1980|2020)/NeuralNetwork(1980|2020).py so folder 6 runs on its own without importing the training script, which reads its training arrays the moment it is imported. If the architecture there changes, copy the change here too. Built with Claude Code.

import numpy as np
import torch
import torch.nn as nn

#===== OUTLINE =====
#Nothing in this file trains, it only rebuilds a trained network from its checkpoint and runs weather metrics through it
#Every checkpoint saved by saveNetwork in the training script carries its own architecture, normalizer, and scores
#So swapping the model on the website is a matter of pointing at a different .pt file, not editing this one

#===== DEFINE HISTORIC DATA PROCESSING =====
#Input count and column order exactly as the network trained on them
dataInputCount = 56
#14 input variables in order, sampled 4 times each day at 6 hour intervals
variableOrder = ['T_850', 'T_700', 'T_500', 'RH_700', 'Q_700', 'Z_500', 'U_850', 'V_850', 'T_2m', 'Td_2m', 'MSLP', 'U_10', 'V_10', 'TCWV']
#Ensure every input column is named so the model can be inspected long term
def featureNames ():
    return [f"{var}_t{t}" for t in range (4) for var in variableOrder] #Loop through and produce metrics in input order

#===== STANDARDIZE INPUT DATA =====
#Live metrics are shifted with the means and deviations saved beside the weights, never recomputed from live data
def applyNormalizer(weatherMetrics, metricMeans, metricDeviations): #To be applied on each distinct set of metric data fit/validation/test
    return (weatherMetrics-metricMeans)/metricDeviations

#===== DEFINE NEURAL NETWORK -- HURDLE TWO HEAD PREDICTION ARCHITECTURE =====
class SnowForecaster(nn.Module):
    def __init__ (self, inputMetrics = dataInputCount, hiddenOne = 128, hiddenTwo = 64, dropoutRate = 0.2):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(inputMetrics, hiddenOne),
            nn.ReLU(),
            nn.Dropout(dropoutRate),
            nn.Linear(hiddenOne, hiddenTwo),
            nn.ReLU(),
            nn.Dropout(dropoutRate),
        )
        #Hurdle network dual head architecture
        #Logit for snow occurence, sigmoid lives inside predictSnow
        self.occurenceHead = nn.Linear(hiddenTwo, 1) #Comes off hiddenTwo
        #Predict snowfall amount log1p(mm) for days with real snowfall
        self.amountHead = nn.Linear(hiddenTwo, 1) #Comes off hiddenTwo
    def forward(self, weatherMetrics): #Force the model to work through two heads
        sharedFeatures = self.trunk(weatherMetrics)
        occurenceLogit = self.occurenceHead(sharedFeatures).squeeze(-1)
        amountPrediction = self.amountHead(sharedFeatures).squeeze(-1)
        return occurenceLogit, amountPrediction
#Construct model output, the same calculation the training script tested with
def predictSnow(network, normalizedMetrics):
    network.eval()
    with torch.no_grad():
        occurenceLogit, amountPrediction = network(normalizedMetrics)
        #Determine hurdle network outputs
        snowChance = torch.sigmoid(occurenceLogit)
        amountIfSnowing = torch.expm1(amountPrediction).clamp(min=0.0)
        expectedSnow = snowChance * amountIfSnowing #Standard adjustment for snow forecasting calculation
    return expectedSnow.numpy(), snowChance.numpy(), amountIfSnowing.numpy() #Each model run returns these mixed metrics

#===== RELOADING =====
#Normalizer must be loaded with the weights in order for new data to be adjusted when input into the first layer of nodes
def loadNetwork(checkpointPath):
    #map_location keeps a checkpoint saved on any device loadable on a laptop CPU
    checkpoint = torch.load(checkpointPath, weights_only=False, map_location='cpu')
    architecture = checkpoint['architecture']
    network = SnowForecaster(architecture['inputMetrics'], architecture['hiddenOne'], architecture['hiddenTwo'], architecture['dropoutRate'])
    network.load_state_dict(checkpoint['networkState'])
    network.eval()
    return network, checkpoint['metricMeans'], checkpoint['metricDeviations']
