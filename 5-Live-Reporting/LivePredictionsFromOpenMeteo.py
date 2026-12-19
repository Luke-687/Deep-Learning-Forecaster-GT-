#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 12/17/26
#Purpose: Run the Open Meteo trained network forward on live forecast fields and log the result into a rolling numpy array
#Notes: The ERA5 trained network is handed a different kind of field live than it saw in training, which costs it real skill.
#       This script exists so that cannot happen to the Open Meteo network. Every metric is built by importing the pipeline's
#       own functions rather than repeating the maths here, and every request is pinned to the same model the archive was
#       pulled from, so the live vector is constructed by the identical code on the identical product. Built with Claude Code.

import numpy as np
import torch
import os
import argparse
import requests
import importlib.util
from datetime import date

#===== DEFINE FILE PATHS =====
thisDirectory = os.path.dirname(os.path.abspath(__file__))
projectRoot = os.path.dirname(thisDirectory)
pipelineRoot = os.path.join(projectRoot, "3-Define-Data-Pipeline", "OpenMeteo-Model")
pipelineDefinition = os.path.join(pipelineRoot, "YearSnowMetricPullOpenMeteo.py")
networkRoot = os.path.join(projectRoot, "4-Define-Neural-Network", "OpenMeteo-Model", "Neural-Network-OpenMeteo-(2016|2026)")
networkDefinition = os.path.join(networkRoot, "NeuralNetworkOpenMeteo(2016|2026).py")
rollingDirectory = os.path.join(thisDirectory, "Rolling-Predictions")

#===== DEFINE ROLLING LOG LAYOUT =====
#Identical to the ERA5 rolling log so the plotting and reporting scripts read either without a change
rollingDate, rollingLikelihood, rollingAmount, rollingAmountIfSnowing = 0, 1, 2, 3
rollingWidth = 4

#===== DEFINE LIVE REQUEST =====
liveUrl = 'https://api.open-meteo.com/v1/forecast'
#A full week ahead, matching the website. JMA carries the pressure levels about 11 days out so 7 leaves headroom
forecastDayCount = 7

#===== LOAD THE REAL PIPELINE AND NETWORK DEFINITIONS =====
#Imported by path because both file names hold parentheses and a pipe, and stepped into because each resolves things relatively
def loadByPath(modulePath, moduleRoot, moduleName):
    spec = importlib.util.spec_from_file_location(moduleName, modulePath)
    definition = importlib.util.module_from_spec(spec)
    launchDirectory = os.getcwd()
    try:
        os.chdir(moduleRoot)
        spec.loader.exec_module(definition)
    finally:
        os.chdir(launchDirectory)
    return definition

#===== PULL THE LIVE FORECAST =====
#Two requests, the served fields and the pressure levels the water vapour column is integrated from, both pinned to one model
def pullLiveWeather(pipeline, weatherModel, forecastDays):
    levelFields = ([f'relative_humidity_{pressure}hPa' for pressure in pipeline.COLUMN_LEVELS]
                   + [f'temperature_{pressure}hPa' for pressure in pipeline.COLUMN_LEVELS] + ['surface_pressure'])
    pulled = {}
    for requestedFields, label in ((pipeline.OPEN_METEO_HOURLY, 'served fields'), (levelFields, 'column levels')):
        response = requests.get(liveUrl, params={
            'latitude': pipeline.WASHINGTON_LAT,
            'longitude': pipeline.WASHINGTON_LONG,
            'hourly': ','.join(requestedFields),
            'timezone': 'UTC',
            'wind_speed_unit': 'ms',
            'forecast_days': forecastDays,
            #The single most important line in this script, the archive was pulled from this model so the live fields must be too
            'models': weatherModel,
        }, timeout=120)
        payload = response.json()
        if((response.status_code != 200) or payload.get('error')):
            raise RuntimeError(f'Open Meteo returned {response.status_code} for the {label}: {payload.get("reason")}')
        pulled[label] = payload
    print(f'Open Meteo model {weatherModel}, grid point elevation {pulled["served fields"].get("elevation"):.0f} m')
    return pulled['served fields'], pulled['column levels']

#===== BUILD THE DAILY VECTORS WITH THE PIPELINE'S OWN CODE =====
#Nothing about the metric maths lives in this file, it is the training pipeline's functions run on live JSON
def buildLiveVectors(pipeline, servedPayload, levelsPayload):
    gridElevation, hourlyTimes, hourlyHours, hourlyValues = pipeline.monthToHourly(servedPayload, pipeline.OPEN_METEO_HOURLY)
    #JMA never serves the column, so it is integrated here exactly as every training year was
    calculated = pipeline.columnWaterVapour(levelsPayload)
    if(len(calculated) != len(hourlyTimes)):
        raise RuntimeError(f'Level hours {len(calculated)} do not line up with field hours {len(hourlyTimes)}')
    hourlyValues['total_column_integrated_water_vapour'] = calculated
    dailyVectors = pipeline.buildDailyVectors(hourlyTimes, hourlyHours, hourlyValues)
    coveredDates = sorted(dailyVectors)
    return np.array([dailyVectors[day] for day in coveredDates], dtype=np.float32), coveredDates

#===== SANITY CHECK AGAINST THE TRAINING RANGE =====
#A unit mistake in any calculated metric shows up as a column sitting many deviations from everything the network trained on
def checkAgainstTrainingRange(liveVectors, metricMeans, metricDeviations, featureNames, warnThreshold):
    deviationsFromMean = np.abs((liveVectors - metricMeans) / metricDeviations)
    worstByColumn = deviationsFromMean.max(axis=0)
    flagged = np.argsort(worstByColumn)[::-1][:3]
    if(worstByColumn[flagged[0]] > warnThreshold):
        print(f'\n  WARNING, live input sits far outside the training range, check the unit conversions')
        for column in flagged:
            print(f'   {featureNames[column]:<12} {worstByColumn[column]:5.1f} deviations from the training mean')
    else:
        print(f'  input range check passed, worst column {featureNames[flagged[0]]} at {worstByColumn[flagged[0]]:.1f} deviations')

#===== ROLLING LOG =====
def loadRollingForecast(rollingPath):
    storedPredictions = np.load(rollingPath, allow_pickle=True)
    if storedPredictions.ndim == 1:
        if(len(storedPredictions) % rollingWidth != 0):
            raise ValueError(f'Rolling log holds {len(storedPredictions)} values, not a multiple of {rollingWidth}')
        storedPredictions = storedPredictions.reshape(-1, rollingWidth)
    return storedPredictions

#Merge the new window into whatever is already on disk, overwriting days predicted before and appending days that are new
#A day inside the window is always rewritten, since a forecast made 2 days out beats the one made 11 days out
def updateRollingForecast(rollingPath, windowPredictions):
    if not os.path.isfile(rollingPath):
        #Build the log as rows from the start so later appends keep their shape
        return np.array(windowPredictions, dtype=object)
    currentPredictions = loadRollingForecast(rollingPath)
    #Create a list of all dates that have already been saved and all dates in the fresh window
    storedDays = [row[rollingDate] for row in currentPredictions]
    windowDays = [row[rollingDate] for row in windowPredictions]
    overlappingDays = [[storedDays.index(day), windowDays.index(day), day] for day in windowDays if day in storedDays]
    nonOverlappingDays = [[windowDays.index(day), day] for day in windowDays if day not in storedDays]
    for storedIndex, windowIndex, day in overlappingDays:
        currentPredictions[storedIndex] = windowPredictions[windowIndex]
    for windowIndex, day in nonOverlappingDays:
        currentPredictions = np.append(currentPredictions, [windowPredictions[windowIndex]], axis=0)
    print(f'Rolling array  {len(overlappingDays)} day(s) updated, {len(nonOverlappingDays)} day(s) added')
    return currentPredictions

#===== WIRING EVERYTHING TOGETHER =====
def main():
    inputs = buildingParser().parse_args()
    pipeline = loadByPath(pipelineDefinition, pipelineRoot, 'openMeteoPipeline')
    definition = loadByPath(networkDefinition, networkRoot, 'openMeteoNetworkDefinition')

    checkpointPath = inputs.model_file if os.path.isabs(inputs.model_file) else os.path.join(networkRoot, 'Post-Training-Tests', inputs.model_file)
    if(not os.path.isfile(checkpointPath)):
        raise SystemExit(f'No checkpoint at {checkpointPath}')
    network, metricMeans, metricDeviations = definition.loadNetwork(checkpointPath)
    stored = torch.load(checkpointPath, map_location='cpu', weights_only=False)
    print(f'Loaded {os.path.basename(checkpointPath)}, fit {stored["years"]["fit"]} validation {stored["years"]["validation"]} test {stored["years"]["test"]}')

    servedPayload, levelsPayload = pullLiveWeather(pipeline, inputs.weather_model, inputs.forecast_days)
    liveVectors, coveredDates = buildLiveVectors(pipeline, servedPayload, levelsPayload)
    #Only days from today forward are a forecast, anything earlier in the window is already history
    today = date.today()
    keep = [i for i, day in enumerate(coveredDates) if day >= today]
    liveVectors, coveredDates = liveVectors[keep], [coveredDates[i] for i in keep]
    print(f'  {len(coveredDates)} complete forecast days, {coveredDates[0]} to {coveredDates[-1]}')
    checkAgainstTrainingRange(liveVectors, metricMeans, metricDeviations, definition.featureNames(), inputs.warn_deviations)

    expectedSnow, snowChance, amountIfSnowing = definition.predictSnow(network, torch.tensor(definition.applyNormalizer(liveVectors, metricMeans, metricDeviations)))
    print(f'\n{"date":<12}{"chance":>8}{"expected":>10}{"if snowing":>12}')
    for i, day in enumerate(coveredDates):
        print(f'{str(day):<12}{100*snowChance[i]:7.0f}%{expectedSnow[i]:9.1f} mm{amountIfSnowing[i]:9.1f} mm')
    print(f'{"total":<12}{"":>8}{expectedSnow.sum():9.1f} mm')

    windowPredictions = [[coveredDates[i], np.float32(snowChance[i]), np.float32(expectedSnow[i]), np.float32(amountIfSnowing[i])]
                         for i in range(len(coveredDates))]
    os.makedirs(rollingDirectory, exist_ok=True)
    modelLabel = os.path.basename(checkpointPath).replace('snowNetwork(', '').replace(').pt', '')
    rollingPath = os.path.join(rollingDirectory, f'rollingForecastOpenMeteo({modelLabel}).npy')
    merged = updateRollingForecast(rollingPath, np.array(windowPredictions, dtype=object))
    np.save(rollingPath, merged, allow_pickle=True)
    print(f'Saved {len(merged)} rows to {os.path.basename(rollingPath)}')

def buildingParser():
    parser = argparse.ArgumentParser(description='Runs the Open Meteo trained network on live forecast fields pinned to the model the archive was pulled from')
    parser.add_argument('--model_file', type=str, default='snowNetwork(64x32-d20-f7-v2).pt')
    parser.add_argument('--weather_model', type=str, default='jma_seamless', help='must match the model the training archive was pulled from')
    parser.add_argument('--forecast_days', type=int, default=forecastDayCount, help='requested days, incomplete days at the far end are dropped')
    parser.add_argument('--warn_deviations', type=float, default=6.0, help='flag any live column sitting this many deviations from the training mean')
    return parser

if __name__ == '__main__':
    main()
