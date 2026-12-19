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
import ObservedSnowfall as observed

#===== OUTLINE =====
#One forecast run: load a checkpoint, call Open Meteo once, build a 56 value vector per day, predict both hurdle heads
#Each day becomes one row of the website outlook: snow total and chance from the network, wind, temperature, and rain from the forecast
#Every run also merges into a rolling numpy array, the same [date, likelihood, amount, amount if snowing] rows 5-Live-Reporting keeps
#Every archived forecast is scored against the snow NOAA measured that day, and the season total is summed from measured days (ObservedSnowfall.py)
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
#The archive keeps every prediction ever made for a day instead of only the newest one, so the skill at each
#lead time can be measured later. One row per forecast day, holding that day's whole nested history
archiveDate = 0
archiveHistory = 1
#Columns inside a day's nested history, one row per run that predicted it
issuedDate = 0
issuedLikelihood = 1
issuedAmount = 2
issuedAmountIfSnowing = 3
issuedWidth = 4
#How far back the website is handed the archive: a whole season, so the docs page can reach every forecast the model has made
archiveWebsiteDays = 366
#Mount Washington summit, the same coordinates the CDS pull selected its grid column from
washingtonLat, washingtonLong = 44.2705, -71.30325
#ERA5 samples each day at these four UTC hours, the live vector has to be built from the same four or the columns do not line up
trainingHoursUTC = [0, 6, 12, 18]
#Standard gravity, converts Open Meteo geopotential height in m to the ERA5 geopotential in m2/s2
standardGravity = 9.80665
#A full week ahead. JMA carries the pressure levels about 11 days out, so 7 leaves headroom at the far end
forecastDayCount = 7
#One day back as well: forecast days are UTC dates, and after 7pm in New Hampshire the UTC date has already turned,
#so without it the website's local today would have no prediction
pastDayCount = 1
#Website units
millimetresPerInch = 25.4
metresPerSecondToMph = 2.23694
#The model this whole system was tuned around, a loaded checkpoint that differs is reported, not refused
expectedArchitecture = {'inputMetrics': 56, 'hiddenOne': 64, 'hiddenTwo': 32, 'dropoutRate': 0.2}
expectedFitValidationYears = (7, 2)
#The Open Meteo forecast model every request is pinned to. The network was trained on this model's archived fields, and
#serving it any other model's fields is the exact mismatch the ERA5 network suffered from, so this is not a free choice.
#It must match the model 3-Define-Data-Pipeline/OpenMeteo-Model pulled the training archive from
weatherModel = 'jma_seamless'
#JMA does not serve the water vapour column, it is integrated from these pressure levels exactly as every training year was
columnLevels = [1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200]

#===== OBSERVED SNOWFALL SO FAR THIS SEASON =====
#The season total is now summed day by day from the measured record ObservedSnowfall.py keeps (the observatory's F6 forms, NOAA where a form
#is missing), with the network's forecast used only for days nothing has measured yet. These two lines are only the fallback for a server
#that has never reached either record: summit snowfall since July 1 from the observatory's preliminary monthly F6 forms
#(mountwashington.org > Weather > Mount Washington Weather Archives > Monthly F6 Forms)
#2026: July T, August T, September 0.0, October 4.0, November 18.7, December 1-14 5.5, so 28.2 inches through Dec 14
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
#The levels the water vapour column is integrated from, requested alongside the fields above
columnLevelFields = ([f'relative_humidity_{pressure}hPa' for pressure in columnLevels]
                     + [f'temperature_{pressure}hPa' for pressure in columnLevels] + ['surface_pressure'])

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
        #Pinned so the live fields are the same product the network trained on
        "models": weatherModel,
    }
    responses = openmeteo.weather_api(url, params = params)
    #Process first location, the summit is the only column being requested
    response = responses[0]
    gridPoint = {'lat': round(float(response.Latitude()), 4), 'lon': round(float(response.Longitude()), 4), 'elevationM': round(float(response.Elevation()))}
    print(f'\nOpen Meteo grid point  {gridPoint["lat"]:.4f}N {gridPoint["lon"]:.4f}E, elevation {gridPoint["elevationM"]} m')
    hourly = response.Hourly()
    hourlyValues = {name: hourly.Variables(i).ValuesAsNumpy() for i, name in enumerate(openMeteoHourly)}
    #Second request for the pressure levels, kept separate so the field order above is untouched
    levelResponse = openmeteo.weather_api(url, params = {**params, "hourly": columnLevelFields})[0]
    levelHourly = levelResponse.Hourly()
    levelValues = {name: levelHourly.Variables(i).ValuesAsNumpy() for i, name in enumerate(columnLevelFields)}
    hourlyValues['total_column_integrated_water_vapour'] = columnWaterVapour(levelValues)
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

#JMA does not serve the water vapour column, so it is integrated from the pressure levels, the same calculation
#YearSnowMetricPullOpenMeteo.py runs on every training year. Not every model carries every level, so the set actually
#present is discovered from the response rather than assumed, otherwise a missing level puts a NaN through the whole column
def columnWaterVapour(levelValues):
    surfacePressure = np.asarray(levelValues['surface_pressure'], dtype=np.float64)
    hourCount = len(surfacePressure)
    servedLevels, humidityColumns = [], []
    for pressure in columnLevels:
        relativeHumidity = np.asarray(levelValues.get(f'relative_humidity_{pressure}hPa'), dtype=np.float64)
        temperature = np.asarray(levelValues.get(f'temperature_{pressure}hPa'), dtype=np.float64)
        if(np.isnan(relativeHumidity).all() or np.isnan(temperature).all()):
            continue
        saturationVapour = 6.112 * np.exp(17.62 * temperature / (243.12 + temperature))
        actualVapour = (relativeHumidity / 100.0) * saturationVapour
        servedLevels.append(pressure)
        humidityColumns.append(0.622 * actualVapour / (pressure - 0.378 * actualVapour))
    if(len(servedLevels) < 3):
        raise RuntimeError(f'Only {len(servedLevels)} pressure level(s) served, the water vapour column cannot be integrated')
    humidityByLevel = np.column_stack(humidityColumns)
    levelPressure = np.array(servedLevels, dtype=np.float64)
    layerThickness = levelPressure[:-1] - levelPressure[1:]
    layerHumidity = 0.5 * (humidityByLevel[:, :-1] + humidityByLevel[:, 1:])
    aboveGround = (levelPressure[None, :] <= surfacePressure[:, None]) & np.isfinite(humidityByLevel)
    #Keyed on each layer's lower level, so the layer straddling the ground is left to the surface term and not counted twice
    columnTotal = np.nansum(np.where(aboveGround[:, :-1], layerHumidity * layerThickness[None, :], 0.0), axis=1)
    anyAboveGround = aboveGround.any(axis=1)
    lowestUsable = np.where(anyAboveGround, aboveGround.argmax(axis=1), 0)
    surfaceHumidity = humidityByLevel[np.arange(hourCount), lowestUsable]
    surfaceDepth = surfacePressure - levelPressure[lowestUsable]
    columnTotal += np.where(np.isfinite(surfaceHumidity) & (surfaceDepth > 0), surfaceHumidity * np.maximum(surfaceDepth, 0.0), 0.0)
    #hPa to Pa then divided by gravity, giving the kg/m2 that ERA5 reports TCWV in
    return np.where(anyAboveGround, columnTotal * 100.0 / standardGravity, np.nan)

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

#===== THE APPEND ONLY FORECAST ARCHIVE =====
#The rolling array above overwrites a day every run, which is right for display but destroys the older forecasts
#for that day. This keeps all of them: one row per forecast day, holding a nested array of every run that predicted
#it. Lead time is the forecast day minus the day it was issued, so the drop off in accuracy can be measured
def loadForecastArchive(archivePath):
    storedArchive = np.load(archivePath, allow_pickle=True)
    #Same guard the rolling log carries, an older one dimensional file is reshaped back into rows
    if(storedArchive.ndim == 1 and len(storedArchive) and not isinstance(storedArchive[0], (list, np.ndarray))):
        storedArchive = storedArchive.reshape(-1, 2)
    return storedArchive

#One run's whole window folded into the archive. A day predicted before gains a row in its history, and a second
#run on the same day replaces that day's entry rather than recording the same issue date twice
def updateForecastArchive(archivePath, windowPredictions, runIssuedDate):
    archivedDays = list(loadForecastArchive(archivePath)) if os.path.isfile(archivePath) else []
    allArchivedDays = [row[archiveDate] for row in archivedDays]
    newDays, newForecasts, replacedForecasts = 0, 0, 0
    for windowRow in windowPredictions:
        forecastRow = [runIssuedDate, windowRow[rollingLikelihood], windowRow[rollingAmount], windowRow[rollingAmountIfSnowing]]
        if windowRow[rollingDate] in allArchivedDays:
            dayHistory = list(archivedDays[allArchivedDays.index(windowRow[rollingDate])][archiveHistory])
            issuedBefore = [historyRow[issuedDate] for historyRow in dayHistory]
            if runIssuedDate in issuedBefore:
                dayHistory[issuedBefore.index(runIssuedDate)] = forecastRow
                replacedForecasts += 1
            else:
                dayHistory.append(forecastRow)
                newForecasts += 1
            #Oldest issue first, so a history always reads from the longest lead down to the shortest
            dayHistory.sort(key = lambda historyRow: historyRow[issuedDate])
            archivedDays[allArchivedDays.index(windowRow[rollingDate])][archiveHistory] = np.array(dayHistory, dtype=object)
        else:
            archivedDays.append([windowRow[rollingDate], np.array([forecastRow], dtype=object)])
            allArchivedDays.append(windowRow[rollingDate])
            newDays += 1
            newForecasts += 1
    archivedDays.sort(key = lambda row: row[archiveDate])
    storedArchive = np.empty((len(archivedDays), 2), dtype=object)
    for rowIndex, row in enumerate(archivedDays):
        storedArchive[rowIndex][archiveDate], storedArchive[rowIndex][archiveHistory] = row[archiveDate], row[archiveHistory]
    print(f'Forecast archive  {newDays} new day(s), {newForecasts} forecast(s) recorded, {replacedForecasts} replaced')
    return storedArchive

#The archive the website is handed, recent days only and already carrying each forecast's lead time in days
def archiveForWebsite(storedArchive, windowStart, storedObserved = None):
    earliestShown = windowStart - timedelta(days = archiveWebsiteDays)
    measured = observed.observedLookup(storedObserved) if storedObserved is not None else {}
    websiteArchive = []
    for row in storedArchive:
        forecastDay = pd.Timestamp(row[archiveDate]).date()
        if(forecastDay < earliestShown):
            continue
        history = []
        for historyRow in row[archiveHistory]:
            issuedOn = pd.Timestamp(historyRow[issuedDate]).date()
            history.append({'issued': issuedOn.isoformat(), 'leadDays': (forecastDay - issuedOn).days,
                            'chance': round(float(historyRow[issuedLikelihood]) * 100),
                            'expectedMm': round(float(historyRow[issuedAmount]), 2),
                            'total': round(float(historyRow[issuedAmount]) / millimetresPerInch, 2)})
        #What fell that day, once a record has it: NOAA is the label the network trained on and the one forecasts are scored against
        noaaMm, f6Mm = measured.get(forecastDay, (None, None))
        websiteArchive.append({'date': forecastDay.isoformat(), 'history': history,
                               'noaaMm': noaaMm, 'noaaIn': None if noaaMm is None else round(noaaMm / millimetresPerInch, 2),
                               'f6In': None if f6Mm is None else round(f6Mm / millimetresPerInch, 2)})
    return websiteArchive

#===== SEASON SNOWPACK FOR THE WEBSITE MAP =====
#The season so far: every measured day as measured, and the network's expected snowfall only for days no record has reached yet.
#The website adds the outlook's own days between `through` and its local today itself, so no day is counted twice
#A server that has never reached a record falls back to the observed total above plus every logged day after it
def seasonSnowpack(rollingPredictions, windowStart, storedObserved = None):
    if storedObserved is not None and len(storedObserved):
        seasonFirstDay = observed.seasonStart(windowStart - timedelta(days=1))
        if seasonFirstDay in observed.observedLookup(storedObserved):
            return observed.seasonSnowfall(rollingPredictions, windowStart, storedObserved, rollingDate, rollingAmount)
    predictedSince, predictedDays = 0.0, []
    for row in rollingPredictions:
        rowDate = pd.Timestamp(row[rollingDate]).date()
        if(observedThroughDate < rowDate < windowStart):
            predictedSince += float(row[rollingAmount]) / millimetresPerInch
            predictedDays.append(rowDate.isoformat())
    return {
        'inches': round(observedSeasonSnowfallIn + predictedSince, 2),
        'through': max(observedThroughDate, windowStart - timedelta(days=1)).isoformat(),
        'seasonStart': observed.seasonStart(observedThroughDate).isoformat(),
        'measuredIn': observedSeasonSnowfallIn,
        'measuredThrough': observedThroughDate.isoformat(),
        'measuredDays': None, #the hand-entered total, not a day by day record
        'predictedIn': round(predictedSince, 2),
        'predictedDays': sorted(predictedDays),
    }

#Everything the website reads beside the forecast itself, recounted from the arrays on disk: the season snowpack, the whole
#season's forecast archive with what each day measured, and every scored forecast summarized by lead time. The scores are
#also saved as their own array, forecastScores(label).npy, one row per scored forecast
def attachRecords(outlook, rollingPredictions, storedArchive, windowStart, modelLabel):
    storedObserved = observed.loadObservedSnowfall()
    outlook['snowpack'] = seasonSnowpack(rollingPredictions, windowStart, storedObserved)
    outlook['archive'] = archiveForWebsite(storedArchive, windowStart, storedObserved) if storedArchive is not None else []
    storedScores = observed.scoreArchive(storedArchive, storedObserved, archiveDate, archiveHistory) if storedArchive is not None else np.empty((0, observed.scoreWidth), dtype=object)
    np.save(os.path.join(rollingDirectory, f'forecastScores({modelLabel}).npy'), storedScores, allow_pickle=True)
    outlook['scores'] = observed.scoreSummary(storedScores)
    outlook['observed'] = observed.observedStatus(storedObserved, observed.seasonStart(windowStart - timedelta(days=1)))
    return outlook

#Save both the rolling history and the latest whole outlook, each named after the model that made it
def saveForecast(outlook, windowPredictions):
    os.makedirs(rollingDirectory, exist_ok=True)
    modelLabel = outlook['model']['label']
    rollingPath = os.path.join(rollingDirectory, f'rollingForecast({modelLabel}).npy')
    rollingPredictions = updateRollingForecast(rollingPath, windowPredictions)
    np.save(rollingPath, rollingPredictions, allow_pickle=True)
    windowStart = min(pd.Timestamp(row[rollingDate]).date() for row in windowPredictions)
    #Every run's whole window is kept, so each day accumulates the history the docs page reads
    archivePath = os.path.join(rollingDirectory, f'forecastArchive({modelLabel}).npy')
    storedArchive = updateForecastArchive(archivePath, windowPredictions, date.fromisoformat(outlook['issued'][:10]))
    np.save(archivePath, storedArchive, allow_pickle=True)
    attachRecords(outlook, rollingPredictions, storedArchive, windowStart, modelLabel)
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
    #Recount the snowpack, archive and scores from the arrays, so newly measured days show on a restart without waiting for the next run
    rollingPath = os.path.join(rollingDirectory, f'rollingForecast({modelLabel}).npy')
    archivePath = os.path.join(rollingDirectory, f'forecastArchive({modelLabel}).npy')
    if(outlook.get('days') and os.path.isfile(rollingPath)):
        attachRecords(outlook, loadRollingForecast(rollingPath), loadForecastArchive(archivePath) if os.path.isfile(archivePath) else None,
                      date.fromisoformat(outlook['days'][0]['date']), modelLabel)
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
    observed.updateObservedSnowfall()
    outlook, windowPredictions = runForecast(network, metricMeans, metricDeviations, modelInfo, buildOpenMeteoClient(), inputs.warn_deviations)
    saveForecast(outlook, windowPredictions)
