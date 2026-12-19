#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 11/20/26
#Purpose: Neural network optimized for BSS score is loaded in with all weights such that live weather metrics from Open Meteo can be sent as inputs to produce 14 day predictions for snowfall on both the occurence and magnitude model heads.
#Notes: Deep Learning NN built using PyTorch and trained with 40 years of weather data with mixed sources from CDS for levels and surface and GHCND for snowfall. Open Meteo provides the metrics required in the model input vector.

#Necessary libraries
import numpy as np
import torch
import os
import argparse
import importlib.util
import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry

#===== OUTLINE =====
#This script serves to load any saved checkpoint from the 1980 to 2020 model family and run it against live forecast weather
#Open Meteo supplies 11 of the 14 training metrics directly, the remaining 3 are calculated here to match the ERA5 training form
#Every run projects a full 14 days and merges those projections into a rolling array so past predictions can be scored against what actually fell
#Rolling array is stored for the reporting layer and the web application to read without ever reloading the model

#===== DEFINE FILE PATHS =====
thisDirectory = os.path.dirname(os.path.abspath(__file__))
projectRoot = os.path.dirname(thisDirectory)
networkRoot = os.path.join(projectRoot, "4-Define-Neural-Network", "ERA5-Model", "Neural-Network-(1980|2020)") #Holds the training script and every saved checkpoint
networkDefinition = os.path.join(networkRoot, "NeuralNetwork(1980|2020).py") #Single source of truth for the architecture and the column order
rollingDirectory = os.path.join(thisDirectory, "Rolling-Predictions") #For end save

#===== DEFINE LIVE DATA PROCESSING =====
#Columns for the stored rolling prediction, held in the order the reporting layer reads them
rollingDate = 0
rollingLikelihood = 1
rollingAmount = 2
rollingAmountIfSnowing = 3
rollingWidth = 4
#Mount Washington summit, the same coordinates the CDS pull selected its grid column from
washingtonLat, washingtonLong = 44.2705, -71.30325
#ERA5 samples each day at these four UTC hours, the live vector has to be built from the same four or the columns do not line up
trainingHoursUTC = [0, 6, 12, 18]
#Standard gravity, converts Open Meteo geopotential height in m to the ERA5 geopotential in m2/s2
standardGravity = 9.80665
#Always a full two weeks ahead, Open Meteo serves pressure level data across the whole window
forecastDayCount = 14

#===== LOAD THE TRAINED NETWORK DEFINITION =====
#The training file name holds parentheses and a pipe, so it has to be imported by path rather than by module name
#Importing it rather than redefining the class means SnowForecaster, loadNetwork, applyNormalizer, predictSnow, and featureNames all come from one place
def loadNetworkDefinition():
    if not os.path.exists(networkDefinition):
        raise FileNotFoundError(f'Cannot find the network definition this model was built with: {networkDefinition}')
    spec = importlib.util.spec_from_file_location('snowNetworkDefinition', networkDefinition)
    definition = importlib.util.module_from_spec(spec)
    #NeuralNetwork(1980|2020).py reads its two cleaned arrays at import time through relative paths, so the import
    #only resolves from inside its own folder, step in for the import and step straight back out again
    launchDirectory = os.getcwd()
    try:
        os.chdir(networkRoot)
        spec.loader.exec_module(definition)
    finally:
        os.chdir(launchDirectory)
    return definition

#Checkpoints sit in nested Post-Training-Tests folders rather than one flat directory, so search for the file by name
#Accepts a bare filename, a filename without the extension, or a full path to a checkpoint anywhere under the model folder
def locateCheckpoint(modelFile):
    if os.path.isfile(modelFile):
        return os.path.abspath(modelFile)
    wantedName = modelFile if modelFile.endswith('.pt') else f'{modelFile}.pt'
    foundPaths = []
    for walkDirectory, _, walkFiles in os.walk(networkRoot):
        if wantedName in walkFiles:
            foundPaths.append(os.path.join(walkDirectory, wantedName))
    if not foundPaths:
        raise FileNotFoundError(f'No checkpoint named {wantedName} found anywhere under {networkRoot}')
    #Two checkpoints under one name means the run being asked for is ambiguous, name the full path instead of guessing
    if len(foundPaths) > 1:
        raise ValueError(f'{wantedName} exists in {len(foundPaths)} places, pass the full path: {foundPaths}')
    return foundPaths[0]

#Pull the label back out of snowNetwork(label).pt so the rolling array can be named after the model that wrote it
def modelLabelFromPath(checkpointPath):
    checkpointName = os.path.splitext(os.path.basename(checkpointPath))[0]
    if checkpointName.startswith('snowNetwork(') and checkpointName.endswith(')'):
        return checkpointName[len('snowNetwork('):-1]
    return checkpointName #A checkpoint saved under some other shape still gets a rolling array, just under its own name

#Load the weights and report what the model scored when it was tested, so a weak checkpoint is obvious before its forecast is read
def loadTrainedModel(definition, checkpointPath):
    network, metricMeans, metricDeviations = definition.loadNetwork(checkpointPath)
    checkpoint = torch.load(checkpointPath, weights_only=False)
    architecture = checkpoint['architecture']
    testScores = checkpoint['testScores']
    trainedYears = checkpoint['years']
    print(f'Loaded model  {os.path.basename(checkpointPath)}')
    print(f'  architecture {architecture["inputMetrics"]}-{architecture["hiddenOne"]}-{architecture["hiddenTwo"]} dropout {architecture["dropoutRate"]}')
    print(f'  fit {trainedYears["fit"][0]}-{trainedYears["fit"][1]} validation {trainedYears["validation"][0]}-{trainedYears["validation"][1]} best epoch {checkpoint["bestEpoch"]}')
    print(f'  held out {trainedYears["test"][0]}-{trainedYears["test"][1]}  MAE {testScores["mae"]:.2f} mm  BSS {testScores["brierSkillScore"]:.3f}  accuracy {testScores["accuracy"]:.3f}')
    return network, metricMeans, metricDeviations

#===== OPEN METEO CALL =====
#Cached and retrying session, a cache means repeated runs inside the hour do not re-request the same forecast
def buildOpenMeteoClient():
    cacheSession = requests_cache.CachedSession(os.path.join(thisDirectory, '.cache'), expire_after = 3600)
    retrySession = retry(cacheSession, retries = 5, backoff_factor = 0.2)
    return openmeteo_requests.Client(session = retrySession)

#The 14 hourly variables needed to rebuild all 14 training metrics, order matters for the Variables(i) lookup below
openMeteoHourly = [
    'temperature_2m', 'temperature_850hPa', 'temperature_700hPa', 'temperature_500hPa',
    'relative_humidity_700hPa', 'dew_point_2m', 'dew_point_700hPa',
    'wind_direction_10m', 'wind_speed_10m', 'wind_speed_850hPa', 'wind_direction_850hPa',
    'geopotential_height_500hPa', 'pressure_msl', 'total_column_integrated_water_vapour',
]

def pullLiveWeather(openmeteo, forecastDays):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": washingtonLat,
        "longitude": washingtonLong,
        "hourly": openMeteoHourly,
        #UTC, not local time, the training timestamps are UTC hours and a local offset would shift every metric
        "timezone": "UTC",
        #Wind arrives in km/h unless this is set, which would inflate every wind component by 3.6
        "wind_speed_unit": "ms",
        "forecast_days": forecastDays,
    }
    responses = openmeteo.weather_api(url, params = params)
    #Process first location, the summit is the only column being requested
    response = responses[0]
    print(f'\nOpen Meteo grid point  {response.Latitude():.4f}N {response.Longitude():.4f}E, elevation {response.Elevation():.0f} m')
    hourly = response.Hourly()
    hourlyValues = {name: hourly.Variables(i).ValuesAsNumpy() for i, name in enumerate(openMeteoHourly)}
    #Timestamps stay in UTC so the 00/06/12/18 rows can be selected directly
    hourlyTimes = pd.date_range(
        start = pd.to_datetime(hourly.Time(), unit = "s", utc = True),
        end = pd.to_datetime(hourly.TimeEnd(), unit = "s", utc = True),
        freq = pd.Timedelta(seconds = hourly.Interval()),
        inclusive = "left",
    )
    return hourlyTimes, hourlyValues

#===== CALCULATE THE METRICS OPEN METEO WILL NOT SERVE =====
#Specific humidity is not exposed at all, derive it at 700hPa from the dew point through the Magnus vapour pressure relation
def specificHumidity700(dewPoint700Celsius):
    vapourPressure700 = 6.112 * np.exp(17.62 * dewPoint700Celsius / (243.12 + dewPoint700Celsius))
    return 0.622 * vapourPressure700 / (700 - 0.378 * vapourPressure700)

#ERA5 stores wind as u and v components, Open Meteo reports a speed with the direction the wind blows from
#Meteorological convention means a 270 degree wind comes out of the west and pushes air east, so both components carry a negative sign
def windComponents(windSpeed, windDirectionDegrees):
    directionRadians = np.deg2rad(windDirectionDegrees)
    eastwardComponent = -windSpeed * np.sin(directionRadians)
    northwardComponent = -windSpeed * np.cos(directionRadians)
    return eastwardComponent, northwardComponent

#Rebuild the 14 ERA5 training metrics for a single hour, in the exact order YearSnowMetricPullOptimized.py appended them
def metricsForHour(hourlyValues, hourIndex):
    pick = lambda name: float(hourlyValues[name][hourIndex])
    #Open Meteo reports Celsius, the model trained on ERA5 Kelvin
    temperature850 = pick('temperature_850hPa') + 273.15
    temperature700 = pick('temperature_700hPa') + 273.15
    temperature500 = pick('temperature_500hPa') + 273.15
    relativeHumidity700 = pick('relative_humidity_700hPa')
    specificHumidity = specificHumidity700(pick('dew_point_700hPa')) #Calculated, not served
    #Open Meteo reports geopotential height in m, ERA5 stores geopotential in m2/s2
    geopotential500 = pick('geopotential_height_500hPa') * standardGravity #Calculated, not served
    eastward850, northward850 = windComponents(pick('wind_speed_850hPa'), pick('wind_direction_850hPa')) #Calculated, not served
    temperature2m = pick('temperature_2m') + 273.15
    dewPoint2m = pick('dew_point_2m') + 273.15
    #Open Meteo reports mean sea level pressure in hPa, ERA5 stores it in Pa
    meanSeaLevelPressure = pick('pressure_msl') * 100.0
    eastward10, northward10 = windComponents(pick('wind_speed_10m'), pick('wind_direction_10m')) #Calculated, not served
    totalColumnWaterVapour = pick('total_column_integrated_water_vapour')
    return [temperature850, temperature700, temperature500, relativeHumidity700, specificHumidity,
            geopotential500, eastward850, northward850, temperature2m, dewPoint2m,
            meanSeaLevelPressure, eastward10, northward10, totalColumnWaterVapour]

#Assemble one 56 value input vector per forecast day, timestamp major exactly like the training samples
def buildDailyVectors(hourlyTimes, hourlyValues):
    forecastDates = sorted({timestamp.date() for timestamp in hourlyTimes})
    dailyVectors = []
    coveredDates = []
    for forecastDate in forecastDates:
        hourIndices = []
        for targetHour in trainingHoursUTC:
            matches = [i for i, timestamp in enumerate(hourlyTimes)
                       if timestamp.date() == forecastDate and timestamp.hour == targetHour]
            if matches:
                hourIndices.append(matches[0])
        #A partial day cannot fill the 56 slots, skip it rather than pad the vector with nonsense
        if(len(hourIndices) != len(trainingHoursUTC)):
            print(f'  skipping {forecastDate}, only {len(hourIndices)} of {len(trainingHoursUTC)} required UTC hours returned')
            continue
        dailyVector = []
        for hourIndex in hourIndices:
            dailyVector.extend(metricsForHour(hourlyValues, hourIndex))
        dailyVectors.append(dailyVector)
        coveredDates.append(forecastDate)
    return np.array(dailyVectors, dtype=np.float32), coveredDates

#===== SANITY CHECK AGAINST THE TRAINING RANGE =====
#A unit mistake in any of the calculated metrics shows up as a column sitting many deviations from everything the network trained on
def checkAgainstTrainingRange(liveVectors, metricMeans, metricDeviations, featureNames, warnThreshold):
    deviationsFromMean = np.abs((liveVectors - metricMeans) / metricDeviations)
    worstPerFeature = deviationsFromMean.max(axis=0)
    suspectFeatures = np.argsort(-worstPerFeature)[:3]
    if worstPerFeature.max() > warnThreshold:
        print(f'\nWARNING  live metrics sit far outside the training range, check units before trusting the forecast')
        for featureIndex in suspectFeatures:
            if worstPerFeature[featureIndex] > warnThreshold:
                print(f'  {featureNames[featureIndex]:12s} {worstPerFeature[featureIndex]:5.1f} deviations from the training mean')
    else:
        print(f'Unit sanity check passed, every live metric within {worstPerFeature.max():.1f} deviations of the training mean')

#===== ROLLING PREDICTION ARRAY =====
#Earlier logs were saved with np.append and no axis, which flattened the array into one long 1D list
#Reshape any such file back into rows so the date lookups below work on old and new logs alike
def loadRollingForecast(rollingPath):
    storedPredictions = np.load(rollingPath, allow_pickle=True)
    if storedPredictions.ndim == 1:
        if(len(storedPredictions) % rollingWidth != 0):
            raise ValueError(f'Rolling log holds {len(storedPredictions)} values, not a multiple of {rollingWidth}')
        storedPredictions = storedPredictions.reshape(-1, rollingWidth)
    return storedPredictions

#Merge the new 14 day window into whatever is already on disk, overwriting days that were predicted before and appending days that are new
#A day inside the window is always rewritten, since a forecast made 2 days out beats the one made 13 days out
def updateRollingForecast(rollingPath, windowPredictions):
    if not os.path.isfile(rollingPath):
        #Build the log as rows from the start so later appends keep their shape
        return np.array(windowPredictions, dtype=object)
    currentPredictions = loadRollingForecast(rollingPath)
    #Create a list of all dates that have already been saved and all dates in the fresh window
    allPredictedDays = []
    windowPredictedDays = []
    for i in range(len(currentPredictions)):
        allPredictedDays.append(currentPredictions[i][rollingDate])
    for i in range(len(windowPredictions)):
        windowPredictedDays.append(windowPredictions[i][rollingDate])
    #Check for overlapping days and save all required information to replace predictions and add new ones
    overlappingDays = []
    nonOverlappingDays = []
    for windowDay in (windowPredictedDays):
        if(windowDay in allPredictedDays):
            overlappingDays.append([allPredictedDays.index(windowDay), windowPredictedDays.index(windowDay), windowDay])
        else:
            nonOverlappingDays.append([windowPredictedDays.index(windowDay), windowDay])
    #Replace old predictions with the more up to date window prediction
    for dayInfo in overlappingDays:
        currentPredictions[dayInfo[0]] = windowPredictions[dayInfo[1]]
    #Add on new prediction days
    for dayInfo in nonOverlappingDays:
        #axis=0 appends a whole row, without it np.append flattens the log into a single 1D list
        newPredictionRow = np.array([windowPredictions[dayInfo[0]]], dtype=object)
        currentPredictions = np.append(currentPredictions, newPredictionRow, axis=0)
    print(f'\nRolling array  {len(overlappingDays)} day(s) updated, {len(nonOverlappingDays)} day(s) added')
    return currentPredictions

#===== WIRING EVERYTHING TOGETHER =====
#Define main function to thread the parser input through to a saved rolling forecast, loading the chosen checkpoint and calling Open Meteo once
def main():
    inputs = buildingParser().parse_args()
    definition = loadNetworkDefinition()
    checkpointPath = locateCheckpoint(inputs.model_file)
    modelLabel = modelLabelFromPath(checkpointPath)
    modelSpecs = inputs.model_specifications
    network, metricMeans, metricDeviations = loadTrainedModel(definition, checkpointPath)

    #Build out and run the full Open Meteo call, always across the whole two week window
    openmeteo = buildOpenMeteoClient()
    hourlyTimes, hourlyValues = pullLiveWeather(openmeteo, forecastDayCount)
    liveVectors, coveredDates = buildDailyVectors(hourlyTimes, hourlyValues)
    if(len(liveVectors) == 0):
        raise RuntimeError('Open Meteo returned no day with all four required UTC hours')
    if(liveVectors.shape[1] != definition.dataInputCount):
        raise ValueError(f'Built a {liveVectors.shape[1]} metric vector, the model expects {definition.dataInputCount}')
    print(f'Built {len(liveVectors)} daily input vector(s) of {liveVectors.shape[1]} metrics')
    checkAgainstTrainingRange(liveVectors, metricMeans, metricDeviations,
                              definition.featureNames(), inputs.warn_deviations)

    #Normalize with the statistics saved alongside the weights, never recomputed from live data
    normalizedVectors = torch.tensor(definition.applyNormalizer(liveVectors, metricMeans, metricDeviations))
    #Make actual snow predictions, the hurdle heads return the likelihood and the magnitude separately
    expectedSnow, snowChance, amountIfSnowing = definition.predictSnow(network, normalizedVectors)

    #Format printed results, columns in the same order the rolling array stores them
    print(f'\n**** {forecastDayCount} DAY SNOW FORECAST, MT WASHINGTON SUMMIT ****')
    print(f'{"date":<12} {"likelihood":>11} {"amount":>10} {"if snowing":>12}')
    for i, forecastDate in enumerate(coveredDates):
        print(f'{str(forecastDate):<12} {snowChance[i]:10.0%} {expectedSnow[i]:7.1f} mm {amountIfSnowing[i]:9.1f} mm')
    #The headline answer for today, shown at the bottom of the print
    print(f'\nTODAY ({coveredDates[0]}): {expectedSnow[0]:.1f} mm of snow expected, {snowChance[0]:.0%} chance of any snowfall')

    #Create and format an array with all snow data from the prediction window, held as [date, likelihood, amount, amount if snowing]
    windowPredictions = []
    for i, forecastDate in enumerate(coveredDates):
        windowPredictions.append([forecastDate, snowChance[i], expectedSnow[i], amountIfSnowing[i]])

    return windowPredictions, modelLabel, modelSpecs

def buildingParser():
    parser = argparse.ArgumentParser(description='Runs a saved 1980-2020 snow network against live Open Meteo column data and rolls the 14 day forecast forward')
    parser.add_argument('--model_file', type=str, default='snowNetwork(128x64-d20-f38-v3).pt', help='checkpoint to predict through, searched for by name under the model folder')
    parser.add_argument('--warn_deviations', type=float, default=6.0, help='flag live metrics this far outside the training range')
    parser.add_argument('--model_specifications', type=str, default="128x64-d20-f38-v3")
    return parser

if __name__ == '__main__':

    windowPredictions, modelLabel, modelSpecs = main() #Predicted snowfall across the two week window and the label of the model that produced it

    #Save predictions into the rolling numpy array, named after the model so each checkpoint keeps its own forecast history
    os.makedirs(rollingDirectory, exist_ok=True)
    rollingPath = os.path.join(rollingDirectory, f'rollingForecast({modelSpecs}).npy')
    rollingPredictions = updateRollingForecast(rollingPath, windowPredictions)
    #Print and save final version
    print(rollingPredictions)
    np.save(rollingPath, rollingPredictions, allow_pickle=True)
    print(f'\nSaved {len(rollingPredictions)} rolling prediction(s) to {rollingPath}')