#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 12/14/26
#Purpose: Pulls live Open Meteo weather for the Mount Washington summit, rebuilds the 56 metric input vector the network trained on, runs the selected checkpoint, and shapes the 14 day outlook the Summit Stake website reads.
#Notes: The metric math is copied from 5-Live-Reporting/LivePredictionsFromForecaster.py so live inputs match the ERA5 training form exactly. The same Open Meteo call also supplies each day's summit wind, high and low temperature, and rain for the website. Built with Claude Code.

#Necessary libraries
import numpy as np
import torch
import os
import json
from datetime import datetime, timezone, date, timedelta
import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry
import SnowNetworkDefinition as definition

#===== OUTLINE =====
#One forecast run: load a checkpoint, call Open Meteo once, build a 56 value vector per day, predict both hurdle heads
#Each day becomes one row of the website outlook: snow total and chance from the network, wind, temperature, and rain from the forecast
#Every run also merges into a rolling numpy array, the same [date, likelihood, amount, amount if snowing] rows 5-Live-Reporting keeps
#The latest full outlook is saved as json so the website still has something to show if Open Meteo cannot be reached

#===== DEFINE FILE PATHS =====
thisDirectory = os.path.dirname(os.path.abspath(__file__))
checkpointDirectory = os.path.join(thisDirectory, "Model-Checkpoints") #Every model the website can run lives here
rollingDirectory = os.path.join(thisDirectory, "Rolling-Predictions") #For end save
cachePath = os.path.join(thisDirectory, ".cache") #requests_cache adds .sqlite

#===== DEFINE LIVE DATA PROCESSING =====
#Columns for the stored rolling prediction, held in the order 5-Live-Reporting stores them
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
#One day back as well: forecast days are UTC dates, and after 7pm in New Hampshire the UTC date has already turned,
#so without it the website's local today would have no prediction
pastDayCount = 1
#Website units
millimetresPerInch = 25.4
metresPerSecondToMph = 2.23694
#The model this whole system was tuned around, a loaded checkpoint that differs is reported, not refused
expectedArchitecture = {'inputMetrics': 56, 'hiddenOne': 128, 'hiddenTwo': 64, 'dropoutRate': 0.2}
expectedFitValidationYears = (38, 3)

#===== OBSERVED SNOWFALL SO FAR THIS SEASON =====
#Summit snowfall since July 1 from the Mount Washington Observatory's preliminary monthly F6 forms
#(mountwashington.org > Weather > Mount Washington Weather Archives > Monthly F6 Forms)
#2026: July T, August T, September 0.0, October 4.0, November 18.7, December 1-14 5.5, so 28.2 inches through Dec 14
#The website's mountain map starts from this total and adds the network's own expected snowfall for every logged day after it
#Update both lines from a newer F6 form whenever you like, the predicted days after the new date carry on from there
observedSeasonSnowfallIn = 28.2
observedThroughDate = date(2026, 12, 14)

#===== FIND AND LOAD THE TRAINED NETWORK =====
#Accepts a bare filename or name without .pt (looked for in Model-Checkpoints), or a full path to a checkpoint anywhere
def locateCheckpoint(modelFile):
    if os.path.isfile(modelFile):
        return os.path.abspath(modelFile)
    wantedName = modelFile if modelFile.endswith('.pt') else f'{modelFile}.pt'
    wantedPath = os.path.join(checkpointDirectory, wantedName)
    if not os.path.isfile(wantedPath):
        available = sorted(name for name in os.listdir(checkpointDirectory) if name.endswith('.pt')) if os.path.isdir(checkpointDirectory) else []
        raise FileNotFoundError(f'No checkpoint named {wantedName} in {checkpointDirectory}, available: {available}')
    return wantedPath

#Pull the label back out of snowNetwork(label).pt so the rolling array can be named after the model that wrote it
def modelLabelFromPath(checkpointPath):
    checkpointName = os.path.splitext(os.path.basename(checkpointPath))[0]
    if checkpointName.startswith('snowNetwork(') and checkpointName.endswith(')'):
        return checkpointName[len('snowNetwork('):-1]
    return checkpointName #A checkpoint saved under some other shape still gets a rolling array, just under its own name

#Load the weights and report what the model scored when it was tested, so a weak checkpoint is obvious before its forecast is read
def loadTrainedModel(checkpointPath):
    network, metricMeans, metricDeviations = definition.loadNetwork(checkpointPath)
    checkpoint = torch.load(checkpointPath, weights_only=False, map_location='cpu')
    architecture = checkpoint['architecture']
    testScores = checkpoint['testScores']
    trainedYears = checkpoint['years']
    fitYearCount = trainedYears['fit'][1] - trainedYears['fit'][0] + 1
    validationYearCount = trainedYears['validation'][1] - trainedYears['validation'][0] + 1
    modelInfo = {
        'file': os.path.basename(checkpointPath),
        'label': modelLabelFromPath(checkpointPath),
        'architecture': f'{architecture["inputMetrics"]}-{architecture["hiddenOne"]}-{architecture["hiddenTwo"]}',
        'dropout': float(architecture['dropoutRate']),
        'fitYears': [int(year) for year in trainedYears['fit']],
        'validationYears': [int(year) for year in trainedYears['validation']],
        'testYears': [int(year) for year in trainedYears['test']],
        'fitValidationSplit': f'{fitYearCount}-{validationYearCount}',
        'bestEpoch': int(checkpoint['bestEpoch']),
        'testMaeMm': round(float(testScores['mae']), 2),
        'brierSkillScore': round(float(testScores['brierSkillScore']), 3),
        'accuracy': round(float(testScores['accuracy']), 3),
    }
    print(f'Loaded model  {modelInfo["file"]}')
    print(f'  architecture {modelInfo["architecture"]} dropout {modelInfo["dropout"]}')
    print(f'  fit {trainedYears["fit"][0]}-{trainedYears["fit"][1]} validation {trainedYears["validation"][0]}-{trainedYears["validation"][1]} ({modelInfo["fitValidationSplit"]} split) best epoch {checkpoint["bestEpoch"]}')
    print(f'  held out {trainedYears["test"][0]}-{trainedYears["test"][1]}  MAE {testScores["mae"]:.2f} mm  BSS {testScores["brierSkillScore"]:.3f}  accuracy {testScores["accuracy"]:.3f}')
    #Flag a checkpoint that is not the 56-128-64, 0.2 dropout, 38-3 model the website was built around
    if dict(architecture) != expectedArchitecture or (fitYearCount, validationYearCount) != expectedFitValidationYears:
        print(f'  NOTE  this is not the 56-128-64 d0.2 38-3 model the website was tuned around, running it anyway')
    if architecture['inputMetrics'] != definition.dataInputCount:
        raise ValueError(f'Checkpoint expects {architecture["inputMetrics"]} inputs, the live vector builds {definition.dataInputCount}')
    return network, metricMeans, metricDeviations, modelInfo

#===== OPEN METEO CALL =====
#Cached and retrying session, a cache means repeated runs inside the hour do not re-request the same forecast
def buildOpenMeteoClient(expireSeconds = 3600):
    cacheSession = requests_cache.CachedSession(cachePath, expire_after = expireSeconds)
    retrySession = retry(cacheSession, retries = 5, backoff_factor = 0.2)
    return openmeteo_requests.Client(session = retrySession)

#The 14 hourly variables needed to rebuild all 14 training metrics, then three more for the website, order matters for the Variables(i) lookup below
openMeteoHourly = [
    'temperature_2m', 'temperature_850hPa', 'temperature_700hPa', 'temperature_500hPa',
    'relative_humidity_700hPa', 'dew_point_2m', 'dew_point_700hPa',
    'wind_direction_10m', 'wind_speed_10m', 'wind_speed_850hPa', 'wind_direction_850hPa',
    'geopotential_height_500hPa', 'pressure_msl', 'total_column_integrated_water_vapour',
    #Website only: summit level wind sits between 850 and 700hPa, and rain drives the slab settling on the website
    'wind_speed_700hPa', 'wind_direction_700hPa', 'rain',
]

def pullLiveWeather(openmeteo, forecastDays = forecastDayCount, pastDays = pastDayCount):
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
        "past_days": pastDays,
    }
    responses = openmeteo.weather_api(url, params = params)
    #Process first location, the summit is the only column being requested
    response = responses[0]
    gridPoint = {'lat': round(float(response.Latitude()), 4), 'lon': round(float(response.Longitude()), 4), 'elevationM': round(float(response.Elevation()))}
    print(f'\nOpen Meteo grid point  {gridPoint["lat"]:.4f}N {gridPoint["lon"]:.4f}E, elevation {gridPoint["elevationM"]} m')
    hourly = response.Hourly()
    hourlyValues = {name: hourly.Variables(i).ValuesAsNumpy() for i, name in enumerate(openMeteoHourly)}
    #Timestamps stay in UTC so the 00/06/12/18 rows can be selected directly
    hourlyTimes = pd.date_range(
        start = pd.to_datetime(hourly.Time(), unit = "s", utc = True),
        end = pd.to_datetime(hourly.TimeEnd(), unit = "s", utc = True),
        freq = pd.Timedelta(seconds = hourly.Interval()),
        inclusive = "left",
    )
    return hourlyTimes, hourlyValues, gridPoint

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
        #A missing value from Open Meteo would turn the whole prediction into nan, skip the day instead
        if not np.isfinite(dailyVector).all():
            print(f'  skipping {forecastDate}, Open Meteo left a gap in one of its metrics')
            continue
        dailyVectors.append(dailyVector)
        coveredDates.append(forecastDate)
    return np.array(dailyVectors, dtype=np.float32), coveredDates

#===== DAILY WEATHER FOR THE WEBSITE =====
#The website's Tuckerman loading and slab pages want one wind, one high and low, and one rain total per day, taken over the same UTC date the network predicts
#Summit level wind: the 10m model wind is slowed by the smoothed terrain and reads far below the summit, so average the 850 and 700hPa winds that bracket it
def dailySiteWeather(hourlyTimes, hourlyValues, coveredDates):
    hourDates = np.array([timestamp.date() for timestamp in hourlyTimes])
    east850, north850 = windComponents(hourlyValues['wind_speed_850hPa'], hourlyValues['wind_direction_850hPa'])
    east700, north700 = windComponents(hourlyValues['wind_speed_700hPa'], hourlyValues['wind_direction_700hPa'])
    summitEast, summitNorth = (east850 + east700) / 2, (north850 + north700) / 2
    summitSpeed = (hourlyValues['wind_speed_850hPa'] + hourlyValues['wind_speed_700hPa']) / 2
    siteWeather = {}
    for forecastDate in coveredDates:
        dayMask = (hourDates == forecastDate) & np.isfinite(summitSpeed)
        temperatures = hourlyValues['temperature_2m'][hourDates == forecastDate]
        temperatures = temperatures[np.isfinite(temperatures)]
        rainHours = hourlyValues['rain'][hourDates == forecastDate]
        meanEast, meanNorth = float(summitEast[dayMask].mean()), float(summitNorth[dayMask].mean())
        #Direction the wind blows from, the inverse of windComponents above
        windFrom = (np.degrees(np.arctan2(-meanEast, -meanNorth)) + 360) % 360
        siteWeather[forecastDate] = {
            'windMph': int(round(float(summitSpeed[dayMask].mean()) * metresPerSecondToMph)),
            'windDir': int(round(windFrom)) % 360,
            'hiF': int(round(float(temperatures.max()) * 9 / 5 + 32)),
            'loF': int(round(float(temperatures.min()) * 9 / 5 + 32)),
            'rainIn': round(float(np.nansum(rainHours)) / millimetresPerInch, 2),
        }
    return siteWeather

#===== SANITY CHECK AGAINST THE TRAINING RANGE =====
#A unit mistake in any of the calculated metrics shows up as a column sitting many deviations from everything the network trained on
def checkAgainstTrainingRange(liveVectors, metricMeans, metricDeviations, featureNames, warnThreshold):
    deviationsFromMean = np.abs((liveVectors - metricMeans) / metricDeviations)
    worstPerFeature = deviationsFromMean.max(axis=0)
    suspectFeatures = [featureNames[i] for i in np.argsort(-worstPerFeature)[:3] if worstPerFeature[i] > warnThreshold]
    if worstPerFeature.max() > warnThreshold:
        print(f'\nWARNING  live metrics sit far outside the training range, check units before trusting the forecast')
        for featureIndex in np.argsort(-worstPerFeature)[:3]:
            if worstPerFeature[featureIndex] > warnThreshold:
                print(f'  {featureNames[featureIndex]:12s} {worstPerFeature[featureIndex]:5.1f} deviations from the training mean')
    else:
        print(f'Unit sanity check passed, every live metric within {worstPerFeature.max():.1f} deviations of the training mean')
    return {'worstDeviation': round(float(worstPerFeature.max()), 2), 'warnThreshold': warnThreshold, 'suspectFeatures': suspectFeatures}

#===== ONE FULL FORECAST RUN =====
#Normalize with the statistics saved beside the weights, predict both heads, and shape a row per day for the website
def runForecast(network, metricMeans, metricDeviations, modelInfo, openmeteo, warnDeviations = 6.0):
    hourlyTimes, hourlyValues, gridPoint = pullLiveWeather(openmeteo)
    liveVectors, coveredDates = buildDailyVectors(hourlyTimes, hourlyValues)
    if(len(liveVectors) == 0):
        raise RuntimeError('Open Meteo returned no day with all four required UTC hours')
    if(liveVectors.shape[1] != definition.dataInputCount):
        raise ValueError(f'Built a {liveVectors.shape[1]} metric vector, the model expects {definition.dataInputCount}')
    print(f'Built {len(liveVectors)} daily input vector(s) of {liveVectors.shape[1]} metrics')
    sanity = checkAgainstTrainingRange(liveVectors, metricMeans, metricDeviations, definition.featureNames(), warnDeviations)

    normalizedVectors = torch.tensor(definition.applyNormalizer(liveVectors, metricMeans, metricDeviations), dtype=torch.float32)
    #Make actual snow predictions, the hurdle heads return the likelihood and the magnitude separately
    expectedSnow, snowChance, amountIfSnowing = definition.predictSnow(network, normalizedVectors)
    siteWeather = dailySiteWeather(hourlyTimes, hourlyValues, coveredDates)

    #Format printed results, the website's columns beside the network's own
    print(f'\n**** {len(coveredDates)} DAY SNOW FORECAST, MT WASHINGTON SUMMIT ({modelInfo["label"]}) ****')
    print(f'{"date":<12} {"likelihood":>11} {"amount":>10} {"if snowing":>12} {"wind":>11} {"hi/lo":>9} {"rain":>7}')
    days = []
    windowPredictions = []
    for i, forecastDate in enumerate(coveredDates):
        weather = siteWeather[forecastDate]
        print(f'{str(forecastDate):<12} {snowChance[i]:10.0%} {expectedSnow[i]:7.1f} mm {amountIfSnowing[i]:9.1f} mm'
              f' {weather["windMph"]:4d} mph {weather["windDir"]:3d} {weather["hiF"]:3d}/{weather["loF"]:<3d}F {weather["rainIn"]:5.2f}"')
        days.append({
            'date': forecastDate.isoformat(),
            #What the website reads: the expected snowfall in inches, the chance of any snow, and the day's weather
            'total': round(float(expectedSnow[i]) / millimetresPerInch, 2),
            'chance': int(round(float(snowChance[i]) * 100)),
            **weather,
            #The network's own outputs, kept in millimetres as it predicts them
            'expectedMm': round(float(expectedSnow[i]), 2),
            'amountIfSnowingMm': round(float(amountIfSnowing[i]), 2),
            'likelihood': round(float(snowChance[i]), 4),
        })
        windowPredictions.append([forecastDate, snowChance[i], expectedSnow[i], amountIfSnowing[i]])
    outlook = {
        'model': modelInfo,
        'issued': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'source': 'Open-Meteo',
        'gridPoint': gridPoint,
        'sanity': sanity,
        'stale': False,
        'days': days,
    }
    return outlook, windowPredictions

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

#Merge the new window into whatever is already on disk, overwriting days that were predicted before and appending days that are new
#A day inside the window is always rewritten, since a forecast made 2 days out beats the one made 13 days out
def updateRollingForecast(rollingPath, windowPredictions):
    if not os.path.isfile(rollingPath):
        #Build the log as rows from the start so later appends keep their shape
        return np.array(windowPredictions, dtype=object)
    currentPredictions = loadRollingForecast(rollingPath)
    allPredictedDays = [currentPredictions[i][rollingDate] for i in range(len(currentPredictions))]
    updatedCount, addedCount = 0, 0
    for windowRow in windowPredictions:
        if windowRow[rollingDate] in allPredictedDays:
            currentPredictions[allPredictedDays.index(windowRow[rollingDate])] = windowRow
            updatedCount += 1
        else:
            #axis=0 appends a whole row, without it np.append flattens the log into a single 1D list
            currentPredictions = np.append(currentPredictions, np.array([windowRow], dtype=object), axis=0)
            allPredictedDays.append(windowRow[rollingDate])
            addedCount += 1
    print(f'Rolling array  {updatedCount} day(s) updated, {addedCount} day(s) added')
    return currentPredictions

#===== SEASON SNOWPACK FOR THE WEBSITE MAP =====
#The observed season total plus the network's expected snowfall for each logged day after the observed date and before this outlook starts
#The website adds the outlook's own days between `through` and its local today itself, so no day is counted twice
#A day the server was not running for has no row in the log and adds nothing
def seasonSnowpack(rollingPredictions, windowStart):
    predictedSince = 0.0
    for row in rollingPredictions:
        rowDate = pd.Timestamp(row[rollingDate]).date()
        if(observedThroughDate < rowDate < windowStart):
            predictedSince += float(row[rollingAmount]) / millimetresPerInch
    return {
        'inches': round(observedSeasonSnowfallIn + predictedSince, 2),
        'through': max(observedThroughDate, windowStart - timedelta(days=1)).isoformat(),
        'observedIn': observedSeasonSnowfallIn,
        'observedThrough': observedThroughDate.isoformat(),
        'predictedSinceIn': round(predictedSince, 2),
    }

#Save both the rolling history and the latest whole outlook, each named after the model that made it
def saveForecast(outlook, windowPredictions):
    os.makedirs(rollingDirectory, exist_ok=True)
    modelLabel = outlook['model']['label']
    rollingPath = os.path.join(rollingDirectory, f'rollingForecast({modelLabel}).npy')
    rollingPredictions = updateRollingForecast(rollingPath, windowPredictions)
    np.save(rollingPath, rollingPredictions, allow_pickle=True)
    windowStart = min(pd.Timestamp(row[rollingDate]).date() for row in windowPredictions)
    outlook['snowpack'] = seasonSnowpack(rollingPredictions, windowStart)
    latestPath = os.path.join(rollingDirectory, f'latestOutlook({modelLabel}).json')
    with open(latestPath, 'w', encoding='utf-8') as latestFile:
        json.dump(outlook, latestFile, indent=1)
    print(f'Saved {len(rollingPredictions)} rolling prediction(s) to {rollingPath}')
    return rollingPath, latestPath

#The last outlook this model saved, for when Open Meteo cannot be reached, marked stale so the website says so
def loadLatestOutlook(modelLabel):
    latestPath = os.path.join(rollingDirectory, f'latestOutlook({modelLabel}).json')
    if not os.path.isfile(latestPath):
        return None
    with open(latestPath, encoding='utf-8') as latestFile:
        outlook = json.load(latestFile)
    outlook['stale'] = True
    #Recount the season snowpack from the log, so an updated observed total shows on a restart without waiting for the next run
    rollingPath = os.path.join(rollingDirectory, f'rollingForecast({modelLabel}).npy')
    if(outlook.get('days') and os.path.isfile(rollingPath)):
        outlook['snowpack'] = seasonSnowpack(loadRollingForecast(rollingPath), date.fromisoformat(outlook['days'][0]['date']))
    return outlook

#===== RUN ON ITS OWN =====
#python3 LiveForecastPipeline.py runs one forecast and saves it, the same job RunSummitStake.py repeats once a day
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Runs one live forecast through a saved checkpoint and saves it for the website')
    parser.add_argument('--model_file', type=str, default='snowNetwork(128x64-d20-f38-v3).pt', help='checkpoint in Model-Checkpoints, or a full path')
    parser.add_argument('--warn_deviations', type=float, default=6.0, help='flag live metrics this far outside the training range')
    inputs = parser.parse_args()
    network, metricMeans, metricDeviations, modelInfo = loadTrainedModel(locateCheckpoint(inputs.model_file))
    outlook, windowPredictions = runForecast(network, metricMeans, metricDeviations, modelInfo, buildOpenMeteoClient(), inputs.warn_deviations)
    saveForecast(outlook, windowPredictions)
