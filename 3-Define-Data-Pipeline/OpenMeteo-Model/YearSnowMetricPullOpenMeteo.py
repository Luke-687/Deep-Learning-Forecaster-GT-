#Creator: Luke O'Callaghan
#Date: 12/17/26
#Notes: Full data pipeline including Open Meteo archived forecast calls and NOAA GHCND calls with formated numpy sample vector storage
#Notes: Mirrors YearSnowMetricPullOptimized.py exactly in column layout, metric order and yearly storage, the only change is the weather source
#Notes: ERA5 is a reanalysis, it assimilates the observations of the day it describes, so a model trained on it reads a different kind of
#       field from the forecast it is served live. This pipeline pulls the archive of what the forecast models actually said at the time,
#       so a network can be trained on the same kind of data it will be handed in production. Built with Claude Code.
#Notes: The archive floor is 2016-01-01 for every model, but coverage inside that window differs. The JMA global model is the only one
#       carrying all the needed pressure levels the whole way back, best_match and gfs only reach 2021 and 2022, so jma_seamless is the
#       default here. Whatever model is pulled must also be the model requested live, or the network is served a different field again.
#Notes: JMA never serves the water vapour column, so every month is integrated from the pressure levels and the correction below finds
#       no month to fit on and falls through to identity. That is the wanted behaviour, not a failure. Training and live both compute the
#       column the same way from the same levels, and that consistency is what matters rather than matching the ERA5 absolute scale.
#Last Edited: 12/17/26

#Necessary libraries
import numpy as np
import argparse
import requests
import json
import time
import os
from dotenv import load_dotenv
from datetime import date, timedelta

#Open Meteo Historical Forecast API - Pressure and Surface Level Data - 56 Input Metrics
#No client object and no key, the archive is a plain GET, but it shares a concurrency pool that large requests exhaust
ARCHIVE_URL = 'https://historical-forecast-api.open-meteo.com/v1/forecast'
#The forecast model every request is pinned to, so the whole archive is one consistent product rather than a blend that changes by year
WEATHER_MODEL = 'jma_seamless'

#Every archive response is cached here as raw JSON so a throttled or interrupted run resumes instead of starting over
ARCHIVE_CACHE_DIR = 'Archive-Cache-OpenMeteo'
os.makedirs(ARCHIVE_CACHE_DIR, exist_ok=True)

#NOAA GHCND API - Load token from .env instead of hardcoding it in source
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), '.env'))
NOAA_TOKEN = os.environ['NOAA_TOKEN']

#Mount Washington summit, the same point the live reporting script requests
WASHINGTON_LAT, WASHINGTON_LONG = 44.2705, -71.30325
#The four daily timestamps the input vector is built from, identical to sixHourly in YearSnowMetricPullOptimized.py
SIX_HOURLY = [0, 6, 12, 18]
#Standard gravity, converts Open Meteo geopotential height in m to the ERA5 geopotential in m2/s2
STANDARD_GRAVITY = 9.80665

#The hourly fields Open Meteo serves that are needed to rebuild all 14 training metrics, order matters for the rebuild below
OPEN_METEO_HOURLY = [
    'temperature_2m', 'temperature_850hPa', 'temperature_700hPa', 'temperature_500hPa',
    'relative_humidity_700hPa', 'dew_point_2m', 'dew_point_700hPa',
    'wind_direction_10m', 'wind_speed_10m', 'wind_speed_850hPa', 'wind_direction_850hPa',
    'geopotential_height_500hPa', 'pressure_msl', 'total_column_integrated_water_vapour',
]
#Pressure levels used to integrate the water vapour column, the archive only serves TCWV directly from September 2024
COLUMN_LEVELS = [1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200]
#Months carrying both a served and a calculable column, used to fit the correction that puts the two on one scale
CORRECTION_FIT_MONTHS = [(2024, 9), (2024, 12), (2025, 3), (2025, 6), (2025, 9), (2026, 1), (2026, 3), (2026, 6)]

#Loop through an inputted year, accessing all months and a key of days in that month
def monthDays(monthIndex, year):
    if((monthIndex == 1) or (monthIndex == 3) or (monthIndex == 5) or (monthIndex == 7) or (monthIndex == 8) or (monthIndex == 10) or (monthIndex == 12)):
        return 31
    elif((monthIndex == 4) or (monthIndex == 6) or (monthIndex == 9) or (monthIndex == 11)):
        return 30
    elif((monthIndex == 2)): #Leap year logic
        if((year%4==0 and not year%100==0) or (year%400==0)):
            return 29
        else:
            return 28

#**** ARCHIVE REQUESTS ****
#One month per request, cached to disk, with a long backoff because the archive pool frees a slot in minutes not seconds
def pullArchiveMonth(year, month, lastDay, politeDelay, requestedFields, cacheTag, weatherModel=WEATHER_MODEL):
    cachePath = os.path.join(ARCHIVE_CACHE_DIR, f'{cacheTag}_{weatherModel}_{year}_{month:02d}.json')
    if(os.path.exists(cachePath)):
        with open(cachePath) as cacheFile:
            return json.load(cacheFile)
    startDate = date(year, month, 1)
    endDate = date(year + (month == 12), (month % 12) + 1, 1) - timedelta(days=1)
    if(endDate > lastDay):
        endDate = lastDay
    if(startDate > endDate):
        return None
    requestParameters = {
        'latitude': WASHINGTON_LAT,
        'longitude': WASHINGTON_LONG,
        'hourly': ','.join(requestedFields),
        #UTC, not local time, the training timestamps are UTC hours and a local offset would shift every metric
        'timezone': 'UTC',
        #Wind arrives in km/h unless this is set, which would inflate every wind component by 3.6
        'wind_speed_unit': 'ms',
        'start_date': str(startDate),
        'end_date': str(endDate),
        'models': weatherModel,
    }
    for backoffSeconds in (0, 60, 120, 240, 480, 900):
        if(backoffSeconds):
            time.sleep(backoffSeconds)
        try:
            response = requests.get(ARCHIVE_URL, params=requestParameters, timeout=120)
        except Exception as requestError:
            print(f'    {cacheTag} {year}-{month:02d} {type(requestError).__name__}, backing off', flush=True)
            continue
        if(response.status_code == 200):
            payload = response.json()
            if(not payload.get('error')):
                with open(cachePath, 'w') as cacheFile:
                    json.dump(payload, cacheFile)
                time.sleep(politeDelay)
                return payload
        print(f'    {cacheTag} {year}-{month:02d} HTTP {response.status_code}, backing off', flush=True)
    return None

#Read one cached month into plain float arrays, a missing value arrives as None and is carried through as NaN
def monthToHourly(payload, requestedFields):
    hourlyBlock = payload['hourly']
    hourlyTimes = [date.fromisoformat(stamp[:10]) for stamp in hourlyBlock['time']]
    hourlyHours = [int(stamp[11:13]) for stamp in hourlyBlock['time']]
    hourlyValues = {name: np.array([np.nan if value is None else float(value) for value in hourlyBlock[name]], dtype=np.float64)
                    for name in requestedFields}
    return payload.get('elevation'), hourlyTimes, hourlyHours, hourlyValues

#**** CALCULATE THE METRICS OPEN METEO WILL NOT SERVE ****
#Saturation vapour pressure over water in the Magnus form, used for both the 700hPa humidity and the whole column
def specificHumidityAtLevel(relativeHumidityPercent, temperatureCelsius, pressureHectopascals):
    saturationVapour = 6.112 * np.exp(17.62 * temperatureCelsius / (243.12 + temperatureCelsius))
    actualVapour = (relativeHumidityPercent / 100.0) * saturationVapour
    return 0.622 * actualVapour / (pressureHectopascals - 0.378 * actualVapour)

#Open Meteo gives dew point at 700hPa rather than specific humidity, so q is recovered from it directly
def specificHumidity700(dewPoint700Celsius):
    vapourPressure700 = 6.112 * np.exp(17.62 * dewPoint700Celsius / (243.12 + dewPoint700Celsius))
    return 0.622 * vapourPressure700 / (700 - 0.378 * vapourPressure700)

#Open Meteo gives speed and direction, ERA5 gives components, both negated for the meteorological convention
def windComponents(windSpeed, windDirectionDegrees):
    directionRadians = np.deg2rad(windDirectionDegrees)
    eastwardComponent = -windSpeed * np.sin(directionRadians)
    northwardComponent = -windSpeed * np.cos(directionRadians)
    return eastwardComponent, northwardComponent

#Integrate specific humidity up the column, only across layers whose lower level sits above the ground
#Not every model carries every level. JMA serves 1000, 925, 850, 700, 600, 500, 400 and 300 but not the levels between,
#so the set actually present is discovered from the response rather than assumed, and the integration runs over just those.
#Assuming the full list put a NaN at the missing levels, the near surface term indexed straight into one, and the whole
#column came back NaN for roughly half of all hours, far more often in winter when the summit's surface pressure is lower
def columnWaterVapour(levelsPayload):
    hourlyBlock = levelsPayload['hourly']
    hourCount = len(hourlyBlock['time'])
    surfacePressure = np.array([np.nan if value is None else float(value) for value in hourlyBlock['surface_pressure']], dtype=np.float64)
    servedLevels, humidityColumns = [], []
    for pressure in COLUMN_LEVELS:
        humidityKey, temperatureKey = f'relative_humidity_{pressure}hPa', f'temperature_{pressure}hPa'
        if((humidityKey not in hourlyBlock) or (temperatureKey not in hourlyBlock)):
            continue
        relativeHumidity = np.array([np.nan if v is None else float(v) for v in hourlyBlock[humidityKey]], dtype=np.float64)
        temperature = np.array([np.nan if v is None else float(v) for v in hourlyBlock[temperatureKey]], dtype=np.float64)
        #A level the model does not carry comes back entirely empty, it is left out rather than carried as NaN
        if(np.isnan(relativeHumidity).all() or np.isnan(temperature).all()):
            continue
        servedLevels.append(pressure)
        humidityColumns.append(specificHumidityAtLevel(relativeHumidity, temperature, pressure))
    if(len(servedLevels) < 3):
        raise RuntimeError(f'Only {len(servedLevels)} pressure level(s) served, the column cannot be integrated')
    humidityByLevel = np.column_stack(humidityColumns)
    levelPressure = np.array(servedLevels, dtype=np.float64)
    #Levels run from the ground upwards, so one layer sits between each neighbouring pair
    layerThickness = levelPressure[:-1] - levelPressure[1:]
    layerHumidity = 0.5 * (humidityByLevel[:, :-1] + humidityByLevel[:, 1:])
    aboveGround = (levelPressure[None, :] <= surfacePressure[:, None]) & np.isfinite(humidityByLevel)
    #Keyed on each layer's lower level, so the layer straddling the ground is left to the surface term below and not counted twice
    columnTotal = np.nansum(np.where(aboveGround[:, :-1], layerHumidity * layerThickness[None, :], 0.0), axis=1)
    #Hold the lowest level that is both served and above ground down to the surface so the near ground layer is not lost
    anyAboveGround = aboveGround.any(axis=1)
    lowestUsable = np.where(anyAboveGround, aboveGround.argmax(axis=1), 0)
    surfaceHumidity = humidityByLevel[np.arange(hourCount), lowestUsable]
    surfaceDepth = surfacePressure - levelPressure[lowestUsable]
    columnTotal += np.where(np.isfinite(surfaceHumidity) & (surfaceDepth > 0), surfaceHumidity * np.maximum(surfaceDepth, 0.0), 0.0)
    #hPa to Pa then divided by gravity, giving the kg/m2 that ERA5 reports TCWV in
    return np.where(anyAboveGround, columnTotal * 100.0 / STANDARD_GRAVITY, np.nan)

#The integrated column tracks the served field closely but runs low in winter and high in summer, so backfilled months
#would sit on a slightly different scale from served months and leave a step in the middle of the training set
def fitColumnCorrection(lastDay, politeDelay, weatherModel):
    levelFields = ([f'relative_humidity_{pressure}hPa' for pressure in COLUMN_LEVELS]
                   + [f'temperature_{pressure}hPa' for pressure in COLUMN_LEVELS] + ['surface_pressure'])
    calculatedAll, servedAll = [], []
    for year, month in CORRECTION_FIT_MONTHS:
        if(date(year, month, 1) > lastDay):
            continue
        servedPayload = pullArchiveMonth(year, month, lastDay, politeDelay, OPEN_METEO_HOURLY, 'forecastArchive', weatherModel)
        levelsPayload = pullArchiveMonth(year, month, lastDay, politeDelay, levelFields, 'columnLevels', weatherModel)
        if((servedPayload is None) or (levelsPayload is None)):
            continue
        served = monthToHourly(servedPayload, OPEN_METEO_HOURLY)[3]['total_column_integrated_water_vapour']
        calculated = columnWaterVapour(levelsPayload)
        sharedHours = min(len(served), len(calculated))
        served, calculated = served[:sharedHours], calculated[:sharedHours]
        usable = np.isfinite(served) & np.isfinite(calculated)
        servedAll.append(served[usable])
        calculatedAll.append(calculated[usable])
    #A model that never serves the column, like JMA, returns months that fetch cleanly but hold no usable pair,
    #so the size of the concatenation is what decides this rather than whether any month came back at all
    calculatedAll = np.concatenate(calculatedAll) if calculatedAll else np.array([])
    servedAll = np.concatenate(servedAll) if servedAll else np.array([])
    if(servedAll.size == 0):
        print('  No month carried both a served and a calculated column, every column is integrated on one consistent scale', flush=True)
        return 1.0, 0.0
    columnSlope, columnIntercept = np.polyfit(calculatedAll, servedAll, 1)
    corrected = columnSlope * calculatedAll + columnIntercept
    print(f'  TCWV correction fitted on {len(servedAll)} hours: served = {columnSlope:.4f} x calculated {columnIntercept:+.4f}', flush=True)
    print(f'    before  bias {calculatedAll.mean()-servedAll.mean():+.3f} kg/m2  MAE {np.abs(calculatedAll-servedAll).mean():.3f}', flush=True)
    print(f'    after   bias {corrected.mean()-servedAll.mean():+.3f} kg/m2  MAE {np.abs(corrected-servedAll).mean():.3f}'
          f'  corr {np.corrcoef(corrected, servedAll)[0,1]:.4f}', flush=True)
    return float(columnSlope), float(columnIntercept)

#**** BUILD THE DAILY INPUT VECTOR ****
#Rebuild the 14 metrics for a single hour, in the exact order levelsSpec then surfaceSpec appends them in the CDS pipeline
def metricsForHour(hourlyValues, hourIndex):
    readField = lambda name: float(hourlyValues[name][hourIndex])
    temperature850 = readField('temperature_850hPa') + 273.15
    temperature700 = readField('temperature_700hPa') + 273.15
    temperature500 = readField('temperature_500hPa') + 273.15
    relativeHumidity700 = readField('relative_humidity_700hPa')
    specificHumidity = specificHumidity700(readField('dew_point_700hPa'))
    geopotential500 = readField('geopotential_height_500hPa') * STANDARD_GRAVITY
    eastward850, northward850 = windComponents(readField('wind_speed_850hPa'), readField('wind_direction_850hPa'))
    temperature2m = readField('temperature_2m') + 273.15
    dewPoint2m = readField('dew_point_2m') + 273.15
    meanSeaLevelPressure = readField('pressure_msl') * 100.0
    eastward10, northward10 = windComponents(readField('wind_speed_10m'), readField('wind_direction_10m'))
    totalColumnWaterVapour = readField('total_column_integrated_water_vapour')
    return [temperature850, temperature700, temperature500, relativeHumidity700, specificHumidity,
            geopotential500, eastward850, northward850, temperature2m, dewPoint2m,
            meanSeaLevelPressure, eastward10, northward10, totalColumnWaterVapour]

#Assemble one 56 value vector per day, timestamp major exactly like the CDS pipeline builds it
def buildDailyVectors(hourlyTimes, hourlyHours, hourlyValues):
    hourLookup = {}
    for hourIndex, sampleDate in enumerate(hourlyTimes):
        if(hourlyHours[hourIndex] in SIX_HOURLY):
            hourLookup.setdefault(sampleDate, {})[hourlyHours[hourIndex]] = hourIndex
    dailyVectors = {}
    for sampleDate, hoursForDay in hourLookup.items():
        #A partial day cannot fill the 56 slots, drop it rather than pad the vector with nonsense
        if(len(hoursForDay) != len(SIX_HOURLY)):
            continue
        dailyVector = []
        for targetHour in SIX_HOURLY:
            dailyVector.extend(metricsForHour(hourlyValues, hoursForDay[targetHour]))
        #A NaN anywhere in the day means the archive did not hold that field, drop the day
        if(any(value != value for value in dailyVector)):
            continue
        dailyVectors[sampleDate] = dailyVector
    return dailyVectors

#**** GHCND SNOWFALL ****
#Same station and same datatype the CDS pipeline uses, so the target series is unchanged between the two models
def pullYearOfSnowfall(year):
    measuredSnowfall = {}
    offset = 1
    while True:
        for attemptedCall in range(7):
            time.sleep(0.5)
            response = requests.get(
                'https://www.ncei.noaa.gov/cdo-web/api/v2/data',
                headers={'token': NOAA_TOKEN},
                params={
                    'datasetid': 'GHCND',
                    'stationid': 'GHCND:USW00014755',
                    'datatypeid': ['SNOW'],
                    'startdate': f'{year}-01-01',
                    'enddate': f'{year}-12-31',
                    'units': 'metric',
                    'limit': 1000,
                    'offset': offset,
                },
                timeout=90,
            )
            if(response.status_code == 429):
                time.sleep(2 ** attemptedCall)
                continue
            break
        if(response.status_code != 200):
            raise RuntimeError(f'GHCND returned {response.status_code} for {year}')
        results = response.json().get('results', [])
        for record in results:
            measuredSnowfall[date.fromisoformat(record['date'][:10])] = float(record['value'])
        if(len(results) < 1000):
            break
        offset += 1000
    return measuredSnowfall

#Check and save one year as soon as it is built, so a failure in a later year does not lose earlier ones
def saveYearOfData(results, year):
    if(len(results[0][1:])==57): #If the correct amount of data collected
        print(f"-----{year} Open Meteo Data Collected Successfully-----")
    else:
        print(f"-----Length Of Input Vector Incorrect | Length Is {len(results[0][1:])}/57-----")
    SAVED_WEATHER_DATA_DIR = 'Yearly-Weather-Storage-OpenMeteo'
    os.makedirs(SAVED_WEATHER_DATA_DIR, exist_ok=True)
    #Stored as a one dimensional object array of row lists, the same shape the CDS pipeline writes, so the organizer
    #concatenates the two kinds identically. Saving the list straight gives a 2D array and breaks that concatenate
    storedYear = np.empty(len(results), dtype=object)
    for rowIndex, row in enumerate(results):
        storedYear[rowIndex] = row
    np.save(os.path.join(SAVED_WEATHER_DATA_DIR, f'mtWashingtonOpenMeteoWeather{year}.npy'), storedYear, allow_pickle=True)

#Build one whole year of samples, pulling month by month and backfilling the water vapour column where it is not served
def buildYearOfData(year, lastDay, politeDelay, columnSlope, columnIntercept, weatherModel):
    levelFields = ([f'relative_humidity_{pressure}hPa' for pressure in COLUMN_LEVELS]
                   + [f'temperature_{pressure}hPa' for pressure in COLUMN_LEVELS] + ['surface_pressure'])
    yearVectors = {}
    gridElevation = None
    calculatedMonths = 0
    for monthIndex in range(1, 13):
        if(date(year, monthIndex, 1) > lastDay):
            break
        payload = pullArchiveMonth(year, monthIndex, lastDay, politeDelay, OPEN_METEO_HOURLY, 'forecastArchive', weatherModel)
        if(payload is None):
            continue
        gridElevation, hourlyTimes, hourlyHours, hourlyValues = monthToHourly(payload, OPEN_METEO_HOURLY)
        #Months before September 2024 carry every field except TCWV, so that one column is integrated from the levels
        if(np.isnan(hourlyValues['total_column_integrated_water_vapour']).all()):
            levelsPayload = pullArchiveMonth(year, monthIndex, lastDay, politeDelay, levelFields, 'columnLevels', weatherModel)
            if(levelsPayload is None):
                print(f'    {year}-{monthIndex:02d} no column levels available, month dropped', flush=True)
                continue
            calculated = columnSlope * columnWaterVapour(levelsPayload) + columnIntercept
            if(len(calculated) != len(hourlyTimes)):
                print(f'    {year}-{monthIndex:02d} level hours do not line up with field hours, month dropped', flush=True)
                continue
            hourlyValues['total_column_integrated_water_vapour'] = calculated
            calculatedMonths += 1
        yearVectors.update(buildDailyVectors(hourlyTimes, hourlyHours, hourlyValues))
    if(not yearVectors):
        return None, gridElevation, calculatedMonths

    # ***** COMBINE GHCND DATA WITH FULL YEAR OPEN METEO DATA ****
    measuredSnowfall = pullYearOfSnowfall(year)
    fullYearOfData = []
    for sampleDate in sorted(yearVectors):
        snowValue = measuredSnowfall.get(sampleDate)
        #Null snow is filled with zero, the same decision the cleaning script makes on the CDS arrays
        if((snowValue is None) or (snowValue != snowValue)):
            snowValue = 0.0
        fullYearOfData.append([sampleDate] + yearVectors[sampleDate] + [snowValue])
    # **** RETURN FINAL DATA RESULTS ****
    return fullYearOfData, gridElevation, calculatedMonths

def main():
    inputs = buildingParser().parse_args()
    lastDay = date.fromisoformat(inputs.last_day)
    yearEnd = inputs.year_end if inputs.year_end is not None else inputs.year_of_interest

    #The correction has to be fitted before any backfilled year is built, so every year lands on one TCWV scale
    print('Fitting the TCWV correction on the months carrying both a served and a calculated column', flush=True)
    columnSlope, columnIntercept = fitColumnCorrection(lastDay, inputs.polite_delay, inputs.weather_model)

    for year in range(inputs.year_of_interest, yearEnd + 1):
        print(f'\n-----Pulling {year} From The Open Meteo {inputs.weather_model} Forecast Archive-----', flush=True)
        results, gridElevation, calculatedMonths = buildYearOfData(year, lastDay, inputs.polite_delay, columnSlope, columnIntercept, inputs.weather_model)
        if(results is None):
            print(f'-----{year} Returned No Complete Days, Nothing Saved-----')
            continue
        snowTotals = np.array([row[57] for row in results], dtype=np.float64)
        print(f'  grid point elevation {gridElevation:.0f} m, {len(results)} complete days, '
              f'{calculatedMonths} month(s) with an integrated water vapour column')
        print(f'  target: {100*(snowTotals==0).mean():.1f}% dry, mean {snowTotals.mean():.1f} mm, max {snowTotals.max():.0f} mm')
        saveYearOfData(results, year)

def buildingParser():
    parser = argparse.ArgumentParser(description='Takes input of year(s) data will be accessed from for Open Meteo archive and GHCND API calls')
    parser.add_argument('--year_of_interest', type=int, default=2016)
    parser.add_argument('--year_end', type=int, default=None, help='Last year to pull, inclusive (e.g. --year_of_interest 2016 --year_end 2026). Leave out to pull one year')
    parser.add_argument('--weather_model', type=str, default=WEATHER_MODEL, help='Open Meteo model to pin every request to, jma_seamless is the only one covering 2016 onwards')
    parser.add_argument('--last_day', type=str, default='2026-12-15', help='The archive lags real time by a couple of days')
    parser.add_argument('--polite_delay', type=float, default=3.0, help='Pause between archive requests so the shared pool is not exhausted')
    return parser

if __name__ == '__main__':
    main()
