#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 12/17/26
#Purpose: Neural network built to optimize around collected weather metric and snowfall data from 2016 to 2026, pulled from the Open Meteo forecast archive rather than ERA5
#Notes: Deep Learning NN built using PyTorch and trained with 9 years of archived forecast fields from the Open Meteo JMA global model for levels and surface, and NOAA for historic snowfall
#Notes: Architecture copied line for line from NeuralNetwork(1980|2020).py, only the data source, the file paths and the default years differ. Built with Claude Code.
#Model Parameters: PyTorch | 58 Metric Weather Vector Input | 3 Snowfall Measure and Variability Output | 2 Hidden Layers | Softmax Node Acivation | LSME Post Train Test | Estimated 60 KB File

import numpy as np
import torch
import torch.nn as nn
import os
import argparse
from datetime import date

#===== OUTLINE =====
#This script serves to define, train, and export a neural network based on snow metrics tracked daily from 2016 to 2026 on Mount Washington
#Standardized input vector of 60 snow metrics feeds throuhg network layers and determines weights to activate final snow total
#System defines for easy integration and storage on web application, building and exporting optimized model for deployment

#===== DIRECTLY LOAD COLLECTED DATA IN TRAIN-TEST SPLIT - PURELY VISUAL=====
#Pull down cleaned training data collected from 2016 to 2024 -- 9 years of context
#To be split 2016 to 2022 for actual training and 2023 to 2024 for validation
trainingDataLuke = np.load("../Training-Testing-Data-OpenMeteo/cleanTrainingWeatherOpenMeteo(2016|2024).npy", allow_pickle=True)
#Pull down cleaned testing data collected from 2025 to 2026 - 2 years of error analysis
#Provide all post training error measurements for model performance
testingDataLuke = np.load("../Training-Testing-Data-OpenMeteo/cleanTestingWeatherOpenMeteo(2025|2026).npy", allow_pickle=True)

#===== DEFINE FILE PATHS =====
thisDirectory = os.path.dirname(os.path.abspath(__file__))
modelNetworkRoot = os.path.dirname(thisDirectory)
dataDirectory = os.path.join(modelNetworkRoot, "Training-Testing-Data-OpenMeteo") #Source data correctly
modelDirectory = os.path.join(thisDirectory, "Post-Training-Tests",) #For end save

#===== DEFINE HISTORIC DATA PROCESSING =====
#Columns for data classifications
dataDate = 0 
dataStart, dataEnd = 1, 57
dataSnow = 57
dataWidth = 58
dataInputCount = 56
#14 input variables in order, sampled 4 times each day at 6 hour intervals
variableOrder = ['T_850', 'T_700', 'T_500', 'RH_700', 'Q_700', 'Z_500', 'U_850', 'V_850', 'T_2m', 'Td_2m', 'MSLP', 'U_10', 'V_10', 'TCWV']
#Ensure every input column is named so the model can be inspected long term
def featureNames ():
    return [f"{var}_t{t}" for t in range (4) for var in variableOrder] #Loop through and produce metrics in input order

#===== GROUPING FOR SNOW YEARS =====
#Redifine the divide between years at June to July
useSnowYear = True
def adjustToSnowYear(sampleDate, useSnowYear):
    if (useSnowYear):
        return sampleDate.year if sampleDate.month>=7 else sampleDate.year -1 #Shift down a year if for January through June, sets first 6 months of training data at 1979 and all other years fill in 6 months from there
    return sampleDate.year

#===== CHECK AND SPLIT CLEANED ARRAY FOR SNOW YEAR =====
#Ensure that the cleaning script was successful and split each date, metric, snow vector into its parts
def cleanedArray(fileName, useSnowYear, minimumYearDays):
    path = os.path.join(dataDirectory, fileName)
    if not os.path.exists(path):
        raise FileNotFoundError(f'Missing cleaned array: {path}')
    dataRows = np.load(path, allow_pickle=True)
    keepRows = [] #Plan to only keep those with the correct length and with no null values
    for row in dataRows:
        if(not len(row) == dataWidth):
            raise ValueError(f'{path} has row {len(row)} long, expected {dataWidth}')
        if any(value is None for value in row[dataStart:]):
            raise ValueError(f'{path} holds a None at {row[dataDate]}')
        keepRows.append(row)
    #Take confimed cleaned rows and split into parts
    inputWeatherMetrics = np.array([row[dataStart:dataEnd] for row in keepRows], dtype = np.float32)
    outputSnowRecord = np.array([row[dataSnow] for row in keepRows], dtype = np.float32)
    validSampleYears = np.array([adjustToSnowYear(row[dataDate], useSnowYear) for row in keepRows], dtype = np.int32)
    if not np.isfinite(inputWeatherMetrics).all() or not np.isfinite(outputSnowRecord).all():
        raise ValueError(f'{path} holds a nan ot an inf after the float dtype cast')
    if minimumYearDays > 0:
        inputWeatherMetrics, outputSnowRecord, validSampleYears = dropPartialYears(fileName, inputWeatherMetrics, outputSnowRecord, validSampleYears, minimumYearDays)
    print(f'   {fileName}   {len(outputSnowRecord)} days   {validSampleYears.min()}-{validSampleYears.max()}')
    return inputWeatherMetrics, outputSnowRecord, validSampleYears
#Drop possible partial years based on the set minimum number of days for each recentered snow year
#Will 12 months at worst for each time used in script, 6 months at front and 6 at the end
def dropPartialYears(fileName, weatherMetrics, snowRecord, sampleYears, minimumDays):
    keepMask = np.ones(len(sampleYears), dtype=bool)
    for year in sorted(set(sampleYears.tolist())):
        yearMask = sampleYears == year
        if(int(yearMask.sum())<minimumDays):
            print(f'  {fileName} dropping partial year {year} ({int(yearMask.sum())} days)')
            keepMask &= ~yearMask
    return weatherMetrics[keepMask], snowRecord[keepMask], sampleYears[keepMask]

#==== SPLITTING TRAINING AND VALIDATION ====
#Defines data sets by accessing storage links in Training-Testing-Data, adjusting for Snow Year offset, splitting data into weather metrics/snowfall/year, checking and clearing partial years, setting up fit/validation split with no overlaps, and returning sets of metrics/snow/year for each fit/validation/test
def prepareData(inputs):
    #Minimum years days only relevant if snow year shift cuts off front and end
    minimumYearDays = inputs.minimum_year_days if inputs.snow_year else 0
    #Outpute the grouped version of training, fit and validation, and testing, purely testing, data
    fitValidationMetrics, fitValidationSnow, fitValidationYears = cleanedArray(inputs.training_file, inputs.snow_year, minimumYearDays)
    testMetrics, testSnow, testYears = cleanedArray(inputs.testing_file, inputs.snow_year, minimumYearDays)
    #Check for overalapping years between the fit/validation and the test data
    sharedYears = set(fitValidationYears.tolist()) & set(testYears.tolist())
    if sharedYears:
        raise ValueError(f'Training and Testing files share years {sorted(sharedYears)}')
    #Set the bounds which split the fit/validation metrics, snowfall, and years based on input requirements
    #Masks function as boolean vessels that call certain rows conditionally before the full fit/validation/test split returns
    fitMask = (fitValidationYears >= inputs.fit_start) & (fitValidationYears<=inputs.fit_end)
    validationMask = ((fitValidationYears >= inputs.validation_start) & (fitValidationYears <= inputs.validation_end))
    #Check for overlap between the masks which set the valid periods for each
    if (fitMask & validationMask).any():
        raise ValueError('The fit and validation spans overlap, fix arguments')
    #Check and report any accidentally unused years from the fitValidationYears set from 1980 to 2020
    unused = sorted(set(fitValidationYears[~(fitMask | validationMask)].tolist()))
    if unused:
        print(f'The fit and validation years do not gap {unused}')
    for name, mask in (('fit', fitMask), ('validation', validationMask)):
        if not mask.any():
            raise ValueError(f'The {name} split is empty, fix arguments')
    #Final return, using the generated and checked masks to split the fit/validation into distinct sets alongside the testing set
    #Ready for model training assuming correct splitting inputs
    return(fitValidationMetrics[fitMask], fitValidationSnow[fitMask], fitValidationYears[fitMask],
           fitValidationMetrics[validationMask], fitValidationSnow[validationMask], fitValidationYears[validationMask],
           testMetrics, testSnow, testYears)

#===== STANDARDIZE FITTING DATA =====
#Shift all fitting data to z-score in order to more easily consider how data relates between metrics for weather conditions
#All weather metric data to be normalized through z-score simplification folllowing fit/validation/test split of metrics
def fitNormalizer(fitMetrics): #Nroamlizer mean and std values come from fitting data but applied to all weather metrics
    metricMeans = fitMetrics.mean(axis=0)
    metricDeviations = fitMetrics.std(axis=0)
    metricDeviations[metricDeviations < 1e-8] = 1.0 #Ensure that a column of constants does not sit at 0
    return metricMeans, metricDeviations
def applyNormalizer(weatherMetrics, metricMeans, metricDeviations): #To be applied on each distinct set of metric data fit/validation/test
    return (weatherMetrics-metricMeans)/metricDeviations

#===== BUILD MODEL TARGETS - HURDLE NETWORK FOUNDATIONS =====
#Hurdle network considers the occurence and magnitude of a snowfall event
def buildModelTargets(snowRecord):
    didSnow = (snowRecord > 0).astype(np.float32)
    snowAmount = np.log1p(snowRecord).astype(np.float32)
    return didSnow, snowAmount #Record of snow history reframed by boolean and magnitude measures

#===== DEFINE NEURAL NETWORK -- HURDLE TWO HEAD PREDICTION ARCHITECTURE -- LOSS =====
class SnowForecaster(nn.Module):
    def __init__ (self, inputMetrics = dataInputCount, hiddenOne = 128, hiddenTwo = 64, dropoutRate = 0.2): #FIX!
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
        #Logit for snow occurence, sigmoid lives inside BCEWithLogitsLoss and predictSnow
        self.occurenceHead = nn.Linear(hiddenTwo, 1) #Comes off hiddenTwo
        #Predict snowfall amount log1p(mm) for days with real snowfall
        self.amountHead = nn.Linear(hiddenTwo, 1) #Comes off hiddenTwo
    def forward(self, weatherMetrics): #Force the model to work through two heads
        sharedFeatures = self.trunk(weatherMetrics)
        occurenceLogit = self.occurenceHead(sharedFeatures).squeeze(-1)
        amountPrediction = self.amountHead(sharedFeatures).squeeze(-1)
        return occurenceLogit, amountPrediction
#Construct model output, where the system will take live inputs as well as validation and testing prior to when model is shipped
def predictSnow(network, normalizedMetrics):
    network.eval()
    with torch.no_grad():
        occurenceLogit, amountPrediction = network(normalizedMetrics)
        #Determine hurdle network outputs
        snowChance = torch.sigmoid(occurenceLogit)
        amountIfSnowing = torch.expm1(amountPrediction).clamp(min=0.0)
        expectedSnow = snowChance * amountIfSnowing #Standard adjustment for snow forecasting calculation
    return expectedSnow.numpy(), snowChance.numpy(), amountIfSnowing.numpy() #Each model run returns these mixed metrics
#Build loss measures
def combinedLoss(occurenceLogit, amountPrediction, didSnow, snowAmount, occurenceLossFn, amountLossFn, amountWeight):
    occurenceLoss = occurenceLossFn(occurenceLogit, didSnow)
    snowingDays = didSnow>0
    if snowingDays.any(): #Days with snow record occurence loss and amount loss
        amountLoss = amountLossFn(amountPrediction[snowingDays], snowAmount[snowingDays])
    else: #Recording no snow days at all and returning zero keeps graph intact
        amountLoss = torch.zeros((), device=occurenceLoss.device) 
    return occurenceLoss + amountWeight * amountLoss, occurenceLoss, amountLoss #Total loss and distinct loss measures

#===== TRAINING LOOP =====
#How the model actually learns from the historic weather records, giving context at each hidden layer linked to the outcome heads
def trainNetwork(network, fitTensors, validationTensors, inputs):
    
    fitMetrics, fitDidSnow, fitAmount = fitTensors
    validationMetrics, validationDidSnow, validationAmount = validationTensors
    #How the system learning builds
    optimizer = torch.optim.Adam(network.parameters(), lr=inputs.learning_rate, weight_decay=inputs.weight_decay)
    #Loss measures that will feed into combinedLoss function in finality
    occurenceLossFn = nn.BCEWithLogitsLoss()
    amountLossFn = nn.MSELoss()

    #Define training set under the fitting metrics
    trainingSet = torch.utils.data.TensorDataset(fitMetrics, fitDidSnow, fitAmount)
    #Define count of input days for each batch
    trainingBatches = torch.utils.data.DataLoader(trainingSet, batch_size=inputs.batch_size, shuffle=True)

    #Earky stop to save the weights at the best validation epoch
    bestValidationLoss = float('inf')
    bestNetworkState = None
    bestEpoch = -1
    epochsWithoutImprovement = 0

    #Training parameters defined prior to training epoch cycling, enabling a hard stop when the system loses efficiency
    #Epoch training meant to stop when the model is at its most optimal
    for epoch in range(inputs.epochs):
        network.train()
        for batchMetrics, batchDidSnow, batchAmount in trainingBatches:
            optimizer.zero_grad()
            occurenceLogit, amountPrediction = network(batchMetrics)
            batchLoss, _, _ = combinedLoss(occurenceLogit, amountPrediction, batchDidSnow, batchAmount, occurenceLossFn, amountLossFn, inputs.amount_weight)
            batchLoss.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            occurenceLogit, amountPrediction = network(validationMetrics)
            validationLoss, occurenceLoss, amountLoss = combinedLoss(
                occurenceLogit, amountPrediction, validationDidSnow, validationAmount, occurenceLossFn, amountLossFn, inputs.amount_weight)
            validationLoss = validationLoss.item()
        if(validationLoss < bestValidationLoss - 1e-4):
            bestValidationLoss=validationLoss
            bestNetworkState={key: value.clone() for key, value in network.state_dict().items()}
            bestEpoch=epoch
            epochsWithoutImprovement = 0
        else:
            epochsWithoutImprovement += 1
        if(epoch %10 ==0 or epochsWithoutImprovement>=inputs.patience):
            print(f'Epoch {epoch:3d}   validation loss {validationLoss:.4f} (occurence {occurenceLoss.item():.4f}, amount {amountLoss.item():.4f} )')
        if(epochsWithoutImprovement >= inputs.patience):
            print(f'Early stop at epoch {epoch}, no improbement made for {inputs.patience} epoch runs')
            break

    if bestNetworkState is not None:
        network.load_state_dict(bestNetworkState)
    print(f'Best epoch at {bestEpoch}, validation loss minimized to {bestValidationLoss:.4f}')
    return network, bestValidationLoss, bestEpoch

#==== SCORING THE MODEL FAIRLY =====
#Network must beat out the mesures below to be considered hepful in snow prediction
#Ensure it does not take advantage of the mainly 0 snow output behavior, meant to be detered by the hurdle architecture
def baselineScores(fitSnow, testSnow):
    alwaysZero = np.zeros_like(testSnow)
    trainingMean = np.full_like(testSnow, fitSnow.mean())
    def errorPair(prediction):
        return (float(np.abs(prediction-testSnow).mean()), float(np.sqrt(((prediction-testSnow)**2).mean())))
    return {'always zero': errorPair(alwaysZero), 'training mean': errorPair(trainingMean)}

#Brier score is significant against a climatological forecast it must beat to be helpful
def brierSkillScore(snowChance, didSnow, climatologyRate):
    modelBrier = float(((snowChance-didSnow)**2).mean())
    climatologyBrier = float(((climatologyRate-didSnow)**2).mean())
    return modelBrier, climatologyBrier, 1.0 - modelBrier/max(climatologyBrier, 1e-9)

def evaluateNetwork(network, testMetrics, testSnow, testYears, fitSnow):
    expectedSnow, snowChance, _ = predictSnow(network, testMetrics)
    didSnow = (testSnow > 0).astype(np.float32)
    predictedSnow = (snowChance >= 0.5).astype(np.float32)

    #Snow accuracy measured down to the millimetre
    meanAbsoluteError = float(np.abs(expectedSnow-testSnow).mean())
    rootMeanSquaredError = float(np.sqrt(((expectedSnow-testSnow)**2).mean()))

    #Score snowing days and heaviest decile seperately
    snowingDays = testSnow > 0
    wetDayError = float(np.abs(expectedSnow[snowingDays]-testSnow[snowingDays]).mean())
    heavyCutoff = np.quantile(testSnow, 0.9)
    heavyDays = testSnow >= heavyCutoff
    heavyDayError = float(np.abs(expectedSnow[heavyDays]-testSnow[heavyDays]).mean())

    #Snow occurence accuracy measure, in addition to brier score reading honesty of confidence output
    truePositives = float(((predictedSnow == 1) & (didSnow ==1)).sum())
    falsePositives = float(((predictedSnow == 1) & (didSnow ==0)).sum())
    falseNegatives = float(((predictedSnow == 0) & (didSnow ==1)).sum())
    accuracy = float((predictedSnow == didSnow).mean())
    precision = truePositives/max(truePositives+falsePositives,1.0)
    recall = truePositives/max(truePositives+falseNegatives, 1.0)
    f1Score = 2 * precision * recall / max(precision+recall,1e-9)
    #Critical sccess index ignoring correct no-snow historic days, giving true score for the rare event
    criticalSuccessIndex = truePositives / max(truePositives+falsePositives+falseNegatives, 1.0)
    climatologyRate = float((fitSnow>0).mean())
    modelBrier, climatologyBrier, skillScore = brierSkillScore(snowChance, didSnow, climatologyRate)
    #Include key information from testing comparisons and error/loss analysis
    #Take performance measures from running testing data, format, and print in terminal
    print('\n**** TEST RESULTS ****')
    print(f'Snow amount MAE {meanAbsoluteError:7.2f} mm RMSE {rootMeanSquaredError:7.2f} mm')
    for name, (baselineMae, baselineRmse) in baselineScores(fitSnow, testSnow).items():
        print(f' vs {name:14s} MAE {baselineMae:7.2f} mm RMSE {baselineRmse:7.2f} mm')
    print(f' on snowing days MAE {wetDayError:7.2f} mm ({int(snowingDays.sum())} days)')
    print(f' heaviest decile MAE {heavyDayError:7.2f} mm (>= {heavyCutoff:.0f} mm, {int(heavyDays.sum())} days)')
    print(f'Snow occurrence accuracy {accuracy:.3f} precision {precision:.3f} recall {recall:.3f}' f' f1 {f1Score:.3f} csi {criticalSuccessIndex:.3f}')
    print(f'Confidence brier {modelBrier:.4f} climatology {climatologyBrier:.4f} skill score {skillScore:.3f}')
    #One score per held out year turns a single number into a spread
    print('\n per year')
    perYear = {}
    for year in sorted(set(testYears.tolist())):
        yearMask = testYears == year
        yearMae = float(np.abs(expectedSnow[yearMask] - testSnow[yearMask]).mean())
        _, _, yearSkill = brierSkillScore(snowChance[yearMask], didSnow[yearMask], climatologyRate)
        perYear[int(year)] = {'mae': yearMae, 'bss': yearSkill}
        print(f' {year} MAE {yearMae:7.2f} mm BSS {yearSkill:6.3f} ({int(yearMask.sum())} days)')
    yearSkills = [v['bss'] for v in perYear.values()]
    print(f' BSS across years mean {np.mean(yearSkills):.3f} spread +/- {np.std(yearSkills):.3f}')
    #Full return of testing metrics
    return {'mae': meanAbsoluteError, 'rmse': rootMeanSquaredError,'wetDayMae': wetDayError, 'heavyDayMae': heavyDayError,'accuracy': accuracy, 'precision': precision, 'recall': recall,'f1': f1Score, 'csi': criticalSuccessIndex,'climatologyRate': climatologyRate,'brier': modelBrier, 'brierSkillScore': skillScore, 'perYear': perYear}

#===== SAVING AND RELOADING =====
#Normalizer must be saved in order for new data to be adjusted when input into the first layer of nodes
def saveNetwork(network, metricMeans, metricDeviations, inputs, testScores, bestEpoch):
    os.makedirs(modelDirectory, exist_ok=True)
    checkpointPath = os.path.join(modelDirectory, f'snowNetwork({inputs.train_label}).pt')
    testedYears = sorted(testScores['perYear'])
    torch.save({
        'networkState': network.state_dict(),
        'architecture': {'inputMetrics': dataInputCount, 'hiddenOne': inputs.hidden_one,
                         'hiddenTwo': inputs.hidden_two, 'dropoutRate': inputs.dropout},
        'metricMeans': metricMeans,
        'metricDeviations': metricDeviations,
        'featureNames': featureNames(),
        'testScores': testScores,
        'bestEpoch': bestEpoch,
        'years': {'fit': [inputs.fit_start, inputs.fit_end],
                  'validation': [inputs.validation_start, inputs.validation_end],
                  'test': [testedYears[0], testedYears[-1]]},
        'dataFiles': {'training': inputs.training_file, 'testing': inputs.testing_file},
        'snowYear': inputs.snow_year,
    }, checkpointPath)
    print(f'\nSaved trained network to {checkpointPath}')
    return checkpointPath
def loadNetwork(checkpointPath):
    checkpoint = torch.load(checkpointPath, weights_only=False)
    architecture = checkpoint['architecture']
    network = SnowForecaster(architecture['inputMetrics'], architecture['hiddenOne'], architecture['hiddenTwo'], architecture['dropoutRate'])
    network.load_state_dict(checkpoint['networkState'])
    network.eval()
    return network, checkpoint['metricMeans'], checkpoint['metricDeviations']

#===== WIRING EVERYTHING TOGETHER =====
#Define main function to thread inputs to final model output, calling forecaster class and builder functions to define and optimize the system
#Parser serves to define model and training parameters, essential for testing varying iterations
def main():
    inputs = buildingParser().parse_args()
    #Seed libraries to ensure equivalent arguments leads to equivalent weights
    torch.manual_seed(inputs.seed)
    np.random.seed(inputs.seed)

    print(f'Loading data fit {inputs.fit_start}-{inputs.fit_end}'
          f' validation {inputs.validation_start}-{inputs.validation_end}'
          f' test from {inputs.testing_file}')
    (fitMetrics, fitSnow, fitYears,
     validationMetrics, validationSnow, validationYears,
     testMetrics, testSnow, testYears) = prepareData(inputs)
    print(f' fitting {len(fitSnow):6d} days {100 * (fitSnow == 0).mean():.1f}% dry')
    print(f' validation {len(validationSnow):6d} days {100 * (validationSnow == 0).mean():.1f}% dry')
    print(f' testing {len(testSnow):6d} days {100 * (testSnow == 0).mean():.1f}% dry')

    #Adjust to normalizer on fitting split, validation and test stay unseen
    metricMeans, metricDeviations = fitNormalizer(fitMetrics)

    def toTensors(weatherMetrics, snowRecord):
        didSnow, snowAmount = buildModelTargets(snowRecord)
        return (torch.tensor(applyNormalizer(weatherMetrics, metricMeans, metricDeviations)), torch.tensor(didSnow), torch.tensor(snowAmount))
    
    fitTensors = toTensors(fitMetrics, fitSnow)
    validationTensors = toTensors(validationMetrics, validationSnow)
    testTensors = toTensors(testMetrics, testSnow)

    #Train full network based on train and validation tensors
    print('\nTrainingNetwork')
    network = SnowForecaster(dataInputCount, inputs.hidden_one, inputs.hidden_two, inputs.dropout)
    print(f' {sum(p.numel() for p in network.parameters())} parameters against {len(fitSnow)} fitting days')
    network, bestValidationLoss, bestEpoch = trainNetwork(network, fitTensors, validationTensors, inputs)

    #Test the system follow training to best performing epoch and lowest loss
    testScores = evaluateNetwork(network, testTensors[0], testSnow, testYears, fitSnow)

    return network, metricMeans, metricDeviations, inputs, testScores, bestEpoch

def buildingParser():
    parser = argparse.ArgumentParser(description='Trains the 1980-2020 snow forecasting network on the cleaned weather arrays')
    parser.add_argument('--training_file', type=str, default='cleanTrainingWeatherOpenMeteo(2016|2024).npy')
    parser.add_argument('--testing_file', type=str, default='cleanTestingWeatherOpenMeteo(2025|2026).npy')
    parser.add_argument('--fit_start', type=int, default=2016)
    parser.add_argument('--fit_end', type=int, default=2022, help='last year used for gradient updates')
    parser.add_argument('--validation_start', type=int, default=2023)
    parser.add_argument('--validation_end', type=int, default=2024, help='last year used to pick the stopping epoch')
    parser.add_argument('--snow_year', action='store_true', help='split on July-June winters instead of calendar years')
    parser.add_argument('--minimum_year_days', type=int, default=300, help='a snow year shorter than this is a file-boundary stub')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--patience', type=int, default=25, help='epochs without validation improvement before stopping')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--amount_weight', type=float, default=1.0, help='lambda, weight on the amount loss')
    parser.add_argument('--hidden_one', type=int, default=128)
    parser.add_argument('--hidden_two', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--train_label', type=str, default='OpenMeteo-2016|2026')
    return parser

if __name__ == '__main__':
    trainedNetwork, means, deviations, parsedInputs, scores, epochOfBest = main()
    saveNetwork(trainedNetwork, means, deviations, parsedInputs, scores, epochOfBest)
