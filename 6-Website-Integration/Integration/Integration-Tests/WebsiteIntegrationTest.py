#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 12/14/26
#Purpose: Checks every link between the trained network and the Summit Stake website: the checkpoint, the copied network definition, the live metric math, the forecast run, the snowfall accuracy array with its NOAA reports, season total and scores, the web server, and the built page.
#Notes: Run before trusting a new checkpoint or after editing anything in Integration or Front-End. Nothing here writes into Rolling-Predictions, every saved file goes to a temporary folder. Built with Claude Code.

#===== HOW TO RUN =====
#   cd 6-Website-Integration/Integration
#   python3 Integration-Tests/WebsiteIntegrationTest.py              every check, including one live Open Meteo call
#   python3 Integration-Tests/WebsiteIntegrationTest.py --offline    skip the checks that need the internet
#   python3 Integration-Tests/WebsiteIntegrationTest.py --model_file "snowNetwork(label).pt"    check a different checkpoint

import os
import sys
import json
import shutil
import hashlib
import argparse
import tempfile
import threading
import importlib.util
import urllib.request
import urllib.error
from datetime import date, datetime, timedelta, timezone
import numpy as np
import torch

#===== DEFINE FILE PATHS =====
thisDirectory = os.path.dirname(os.path.abspath(__file__))
integrationDirectory = os.path.dirname(thisDirectory)
websiteDirectory = os.path.join(os.path.dirname(integrationDirectory), "Front-End")
projectRoot = os.path.dirname(os.path.dirname(integrationDirectory))
trainingNetworkRoot = os.path.join(projectRoot, "4-Define-Neural-Network", "ERA5-Model", "Neural-Network-(1980|2020)")
sys.path.insert(0, integrationDirectory)
import SnowNetworkDefinition as definition
import LiveForecastPipeline as pipeline
import SnowfallAccuracy as accuracy
import RunSummitStake as server

#===== RECORD EVERY CHECK =====
results = []
def check(name, passed, detail = ''):
    results.append((name, bool(passed)))
    print(f'  {"PASS" if passed else "FAIL"}  {name}' + (f'   ({detail})' if detail else ''))
    return bool(passed)
def section(title):
    print(f'\n===== {title} =====')

#===== 1. THE CHECKPOINT =====
def checkCheckpoint(modelFile):
    section('CHECKPOINT')
    checkpointPath = pipeline.locateCheckpoint(modelFile)
    check('checkpoint found', os.path.isfile(checkpointPath), os.path.relpath(checkpointPath, integrationDirectory))
    network, metricMeans, metricDeviations, modelInfo = pipeline.loadTrainedModel(checkpointPath)
    check('architecture is 56-64-32', modelInfo['architecture'] == '56-64-32', modelInfo['architecture'])
    check('dropout is 0.2', abs(modelInfo['dropout'] - 0.2) < 1e-9, modelInfo['dropout'])
    check('fit-validation split is 7-2', modelInfo['fitValidationSplit'] == '7-2', modelInfo['fitValidationSplit'])
    check('normalizer has 56 columns', metricMeans.shape == (56,) and metricDeviations.shape == (56,))
    check('no zero deviations in the normalizer', bool((np.asarray(metricDeviations) > 0).all()))
    check('network is in eval mode', not network.training)
    #The copy in folder 6 should match the trained original in folder 4 byte for byte
    originals = [os.path.join(root, os.path.basename(checkpointPath)) for root, _, names in os.walk(trainingNetworkRoot) if os.path.basename(checkpointPath) in names] if os.path.isdir(trainingNetworkRoot) else []
    if originals:
        digest = lambda path: hashlib.sha256(open(path, 'rb').read()).hexdigest()
        check('copy is identical to the folder 4 original', digest(originals[0]) == digest(checkpointPath))
    else:
        print('  skip  folder 4 original not found, cannot compare the copy')
    return network, metricMeans, metricDeviations, modelInfo, checkpointPath

#===== 2. THE COPIED NETWORK DEFINITION =====
#The training script reads its data at import, so step into its folder for the import exactly as 5-Live-Reporting does
def loadTrainingDefinition():
    trainingScript = os.path.join(trainingNetworkRoot, "NeuralNetwork(1980|2020).py")
    if not os.path.isfile(trainingScript):
        return None
    spec = importlib.util.spec_from_file_location('trainingDefinition', trainingScript)
    module = importlib.util.module_from_spec(spec)
    launchDirectory = os.getcwd()
    try:
        os.chdir(trainingNetworkRoot)
        spec.loader.exec_module(module)
    finally:
        os.chdir(launchDirectory)
    return module

def checkDefinition(checkpointPath):
    section('NETWORK DEFINITION')
    try:
        training = loadTrainingDefinition()
    except Exception as error:
        print(f'  skip  could not import the training script ({type(error).__name__}: {error})')
        return
    if training is None:
        print('  skip  folder 4 training script not found')
        return
    check('feature names match the training script', training.featureNames() == definition.featureNames())
    check('input count matches', training.dataInputCount == definition.dataInputCount)
    networkTraining, meansTraining, deviationsTraining = training.loadNetwork(checkpointPath)
    networkHere, meansHere, deviationsHere = definition.loadNetwork(checkpointPath)
    randomMetrics = np.random.default_rng(0).normal(meansHere, deviationsHere, size=(64, 56)).astype(np.float32)
    outputsTraining = training.predictSnow(networkTraining, torch.tensor(training.applyNormalizer(randomMetrics, meansTraining, deviationsTraining)))
    outputsHere = definition.predictSnow(networkHere, torch.tensor(definition.applyNormalizer(randomMetrics, meansHere, deviationsHere)))
    check('predictions identical on 64 random days', all(np.array_equal(a, b) for a, b in zip(outputsTraining, outputsHere)))

#===== 3. THE LIVE METRIC MATH =====
def checkMetricMath():
    section('LIVE METRIC MATH')
    east, north = pipeline.windComponents(np.array([10.0]), np.array([270.0]))
    check('a west wind blows east (u positive, v zero)', abs(east[0] - 10) < 1e-9 and abs(north[0]) < 1e-9)
    east, north = pipeline.windComponents(np.array([10.0]), np.array([180.0]))
    check('a south wind blows north (v positive)', abs(east[0]) < 1e-9 and abs(north[0] - 10) < 1e-9)
    humidity = float(pipeline.specificHumidity700(0.0))
    check('specific humidity at 700hPa, 0C dew point, near 5.4 g/kg', 0.0050 < humidity < 0.0058, f'{humidity * 1000:.2f} g/kg')
    #A full fake hour through metricsForHour lands every metric in the order and units the network trained on
    fakeHour = {name: np.array([value]) for name, value in {
        'temperature_2m': -10.0, 'temperature_850hPa': -12.0, 'temperature_700hPa': -18.0, 'temperature_500hPa': -35.0,
        'relative_humidity_700hPa': 60.0, 'dew_point_2m': -12.0, 'dew_point_700hPa': -22.0,
        'wind_direction_10m': 270.0, 'wind_speed_10m': 5.0, 'wind_speed_850hPa': 12.0, 'wind_direction_850hPa': 270.0,
        'geopotential_height_500hPa': 5500.0, 'pressure_msl': 1013.0, 'total_column_integrated_water_vapour': 8.0}.items()}
    metrics = pipeline.metricsForHour(fakeHour, 0)
    check('14 metrics per hour', len(metrics) == len(definition.variableOrder) == 14)
    check('temperatures in Kelvin', abs(metrics[0] - 261.15) < 1e-6 and abs(metrics[8] - 263.15) < 1e-6)
    check('geopotential in m2/s2', abs(metrics[5] - 5500 * 9.80665) < 1e-6)
    check('pressure in Pa', abs(metrics[10] - 101300) < 1e-6)
    check('850hPa west wind as +u', abs(metrics[6] - 12) < 1e-6 and abs(metrics[7]) < 1e-6)
    #The website's daily wind direction is the inverse of windComponents, round trip a few directions
    import pandas as pd
    hours = pd.date_range('2026-01-01', periods=24, freq='h', tz='UTC')
    roundTrip = []
    for direction in (0, 45, 135, 222, 270, 315):
        values = {'wind_speed_850hPa': np.full(24, 10.0), 'wind_direction_850hPa': np.full(24, float(direction)),
                  'wind_speed_700hPa': np.full(24, 20.0), 'wind_direction_700hPa': np.full(24, float(direction)),
                  'temperature_2m': np.linspace(-5, 1, 24), 'rain': np.full(24, 0.254)}
        weather = pipeline.dailySiteWeather(hours, values, [date(2026, 1, 1)])[date(2026, 1, 1)]
        roundTrip.append((direction, weather))
    check('daily wind direction round trips', all(abs(((w['windDir'] - d) + 180) % 360 - 180) <= 1 for d, w in roundTrip), [w['windDir'] for _, w in roundTrip])
    sample = roundTrip[0][1]
    check('summit wind is the 850/700hPa average in mph', sample['windMph'] == round(15 * pipeline.metresPerSecondToMph), sample['windMph'])
    check('high and low converted to Fahrenheit', sample['hiF'] == 34 and sample['loF'] == 23, f'{sample["hiF"]}/{sample["loF"]}')
    check('rain summed and converted to inches', abs(sample['rainIn'] - 0.24) < 1e-9, sample['rainIn'])

#===== 4. THE SNOWFALL ACCURACY ARRAY =====
#[date, [predictions], NOAA report]: a row for every date from July 1, runs appended and never written over
def checkAccuracyArray():
    section('SNOWFALL ACCURACY ARRAY')
    with tempfile.TemporaryDirectory() as temporaryDirectory:
        path = os.path.join(temporaryDirectory, 'snowfallAccuracy(test).npy')
        today = date(2026, 12, 19)
        stored = accuracy.loadAccuracy(path, today)
        check('a new array has a row for every date from July 1 to today', len(stored) == 172 and stored[0, 0] == date(2026, 7, 1) and stored[-1, 0] == today, f'{len(stored)} rows')
        check('every row starts with no predictions and a NOAA report of None', all(row[1] == [] and row[2] is None for row in stored) and stored.shape[1] == accuracy.accuracyWidth)
        check('each row holds its own list', len({id(row[1]) for row in stored}) == len(stored))
        first = [[today - timedelta(days=1) + timedelta(days=i), 0.5, 5.0, 10.0] for i in range(8)]
        stored = accuracy.addPredictions(stored, first, '2026-12-19T00:10:00+00:00')
        check('a run adds rows for the far end of its window', stored[-1, 0] == today + timedelta(days=6) and len(stored) == 178, stored[-1, 0])
        second = [[today + timedelta(days=i), 0.9, 9.0, 10.0] for i in range(8)]
        stored = accuracy.addPredictions(stored, second, '2026-12-20T00:10:00+00:00')
        todayRow = stored[accuracy.rowIndexOf(stored, today)]
        check('the next run is appended beside the first, nothing is written over', len(todayRow[1]) == 2 and todayRow[1][0][2] == 5.0 and todayRow[1][1][2] == 9.0)
        check('the newest prediction is the last in the list', accuracy.newestPrediction(todayRow)[0] == '2026-12-20T00:10:00+00:00')
        check('dates stay one row per day with no gaps', all((stored[i + 1, 0] - stored[i, 0]).days == 1 for i in range(len(stored) - 1)))
        #A forced run the same evening, a run added late that was made earlier, and the same run recorded twice
        stored = accuracy.addPredictions(stored, [[today, 0.7, 7.0, 10.0]], '2026-12-20T18:30:00+00:00')
        stored = accuracy.addPredictions(stored, [[today, 0.6, 6.0, 10.0]], '2026-12-19T12:00:00+00:00')
        stored = accuracy.addPredictions(stored, [[today, 0.7, 7.0, 10.0]], '2026-12-20T18:30:00+00:00')
        times = [prediction[0] for prediction in accuracy.predictionsFor(stored, today)]
        check('several runs a day are kept, in the order they were made', times == ['2026-12-19T00:10:00+00:00', '2026-12-19T12:00:00+00:00', '2026-12-20T00:10:00+00:00', '2026-12-20T18:30:00+00:00'], times)
        check('the same run is never recorded twice', len(times) == len(set(times)))
        check('a prediction is found by its date and the time it was made', accuracy.predictionAt(stored, today, '2026-12-19T12:00:00+00:00')[2] == 6.0
              and accuracy.predictionAt(stored, today, '2026-12-21T00:10:00+00:00') is None and accuracy.predictionsFor(stored, date(2030, 1, 1)) == [])
        accuracy.saveAccuracy(path, stored)
        reloaded = accuracy.loadAccuracy(path, today)
        check('saving and loading keeps every prediction', sum(len(row[1]) for row in reloaded) == 18 and reloaded[-1, 0] == today + timedelta(days=7))
        early = accuracy.addPredictions(accuracy.loadAccuracy(os.path.join(temporaryDirectory, 'new.npy'), date(2026, 7, 1)), [[date(2026, 6, 30), 0.1, 0.0, 1.0]], '2026-07-01T00:10:00+00:00')
        check('a prediction for a date before the first row adds that row', early[0, 0] == date(2026, 6, 30) and len(early[0, 1]) == 1)
        check('the season runs from July 1', accuracy.seasonStart(date(2027, 2, 3)) == date(2026, 7, 1) and accuracy.seasonStart(date(2026, 7, 1)) == date(2026, 7, 1)
              and accuracy.seasonStart(date(2026, 6, 30)) == date(2025, 7, 1))

#===== 5. ONE LIVE FORECAST =====
def checkLiveForecast(network, metricMeans, metricDeviations, modelInfo):
    section('LIVE FORECAST (Open Meteo)')
    outlook, windowPredictions = pipeline.runForecast(network, metricMeans, metricDeviations, modelInfo, pipeline.buildOpenMeteoClient())
    days = outlook['days']
    check('at least 8 forecast days', len(days) >= 8, len(days))
    check('every chance between 0 and 100', all(0 <= d['chance'] <= 100 for d in days))
    check('every total finite and not negative', all(np.isfinite(d['total']) and d['total'] >= 0 for d in days))
    check('expected snow equals chance times amount if snowing', all(abs(d['expectedMm'] - d['likelihood'] * d['amountIfSnowingMm']) < 0.05 for d in days))
    check('inches match millimetres', all(abs(d['total'] - d['expectedMm'] / 25.4) < 0.006 for d in days))
    check('winds, temperatures and rain look physical', all(0 <= d['windMph'] < 250 and 0 <= d['windDir'] < 360 and -60 < d['loF'] <= d['hiF'] < 90 and 0 <= d['rainIn'] < 10 for d in days))
    localToday = date.today()
    covered = {d['date'] for d in days}
    check("the website's 7 local days are all covered", all((localToday + timedelta(days=i)).isoformat() in covered for i in range(7)))
    check('rolling rows match the outlook', len(windowPredictions) == len(days) and all(abs(float(row[2]) - d['expectedMm']) < 0.01 for row, d in zip(windowPredictions, days)))
    sanity = outlook['sanity']
    print(f'  note  worst live metric sits {sanity["worstDeviation"]} deviations from the training mean' + (f' ({", ".join(sanity["suspectFeatures"])})' if sanity['suspectFeatures'] else ''))
    return outlook, windowPredictions

#===== 5b. NOAA REPORTS, THE SEASON AND THE SCORES =====
#Stand-in NOAA pulls, so every number can be worked out by hand; the live pull is checked at the end
def checkNoaaSeasonScores(offline):
    section('NOAA REPORTS, SEASON TOTAL AND SCORES')
    today = date(2026, 12, 19)
    stored = accuracy.loadAccuracy(os.path.join(tempfile.gettempdir(), 'never-saved.npy'), today)
    waiting = accuracy.noaaWaitingDays(stored, today)
    check('NOAA is asked only for dates 3 or more days old', waiting[0] == date(2026, 7, 1) and waiting[-1] == today - timedelta(days=accuracy.noaaLagDays), waiting[-1])
    asked = []
    def standInNoaa(start, end):
        asked.append((start, end))
        return {day: 2.0 for day in (start + timedelta(days=i) for i in range((end - start).days + 1)) if day <= date(2026, 12, 12) and day != date(2026, 11, 22)}
    report = accuracy.syncNoaa(stored, today, standInNoaa)
    check('every posted date gets its report, the rest stay None', report['filled'] == len(waiting) - 5 and stored[accuracy.rowIndexOf(stored, date(2026, 11, 22)), 2] is None
          and stored[accuracy.rowIndexOf(stored, date(2026, 12, 12)), 2] == 2.0 and report['through'] == '2026-12-12', report)
    asked.clear()
    report = accuracy.syncNoaa(stored, today + timedelta(days=1), standInNoaa)
    check('the next run asks again for only the dates still None', asked == [(date(2026, 11, 22), today - timedelta(days=2))] and report['asked'] == 6, asked)
    def downNoaa(start, end):
        raise ConnectionError('no wifi')
    before = [row[2] for row in stored]
    report = accuracy.syncNoaa(stored, today, downNoaa)
    check('NOAA out of reach leaves the array as it was and says why', [row[2] for row in stored] == before and 'no wifi' in report['error'])
    asked.clear()
    long = accuracy.loadAccuracy(os.path.join(tempfile.gettempdir(), 'never-saved.npy'), date(2028, 1, 1))
    long = accuracy.ensureDates(long, date(2026, 7, 1), date(2028, 1, 1))
    accuracy.syncNoaa(long, date(2028, 1, 1), standInNoaa)
    check('more than a year of waiting dates is asked for in pieces under a year', len(asked) == 2 and all((end - start).days < 365 for start, end in asked), asked)

    #A small season by hand: NOAA for Dec 1-2, two predictions of Dec 3 (newest counts), nothing for Dec 4, a June 30 row from the season before
    stored = accuracy.ensureDates(accuracy.rowsToArray([]), date(2026, 6, 30), date(2026, 12, 4))
    stored[accuracy.rowIndexOf(stored, date(2026, 6, 30)), 2] = 254.0
    stored[accuracy.rowIndexOf(stored, date(2026, 12, 1)), 2] = 25.4
    stored[accuracy.rowIndexOf(stored, date(2026, 12, 2)), 2] = 50.8
    stored[accuracy.rowIndexOf(stored, date(2026, 12, 2)), 1].append(['2026-12-01T00:10:00+00:00', 0.9, 999.0, 1000.0])   #NOAA wins over any prediction
    stored[accuracy.rowIndexOf(stored, date(2026, 12, 3)), 1].extend([['2026-12-01T00:10:00+00:00', 0.5, 76.2, 80.0], ['2026-12-02T00:10:00+00:00', 0.5, 12.7, 20.0]])
    season = accuracy.seasonTotal(stored, date(2026, 12, 4))
    check('the season is NOAA where posted, the newest prediction where not, nothing where neither', abs(season['inches'] - 3.5) < 1e-9 and abs(season['noaaIn'] - 3.0) < 1e-9
          and abs(season['modelIn'] - 0.5) < 1e-9 and season['modelDays'] == ['2026-12-03'] and '2026-12-04' in season['missingDays'], season)
    check('and it starts on July 1, the day before belongs to last season', season['seasonStart'] == '2026-07-01' and season['noaaDays'] == 2)

    #Scores: Dec 1 measured 30 mm, predicted 2 and 1 days out, again by a forced second run the day before, and once after the day
    scoreArray = accuracy.ensureDates(accuracy.rowsToArray([]), date(2026, 12, 1), date(2026, 12, 3))
    scoreArray[0, 2] = 30.0
    scoreArray[0, 1].extend([['2026-11-29T00:10:00+00:00', 0.8, 25.4, 30.0], ['2026-11-30T00:10:00+00:00', 0.3, 50.8, 60.0],
                             ['2026-11-30T18:00:00+00:00', 0.9, 0.0, 1.0], ['2026-12-02T00:10:00+00:00', 0.9, 0.0, 1.0]])
    scoreArray[2, 1].append(['2026-12-02T00:10:00+00:00', 0.7, 10.0, 12.0])   #NOAA has not posted Dec 3
    check('scored: made before the day began, first run of each day', accuracy.scoredIndices(scoreArray[0]) == [0, 1], accuracy.scoredIndices(scoreArray[0]))
    summary = accuracy.scoreSummary(scoreArray)
    overall = summary['overall']
    #two forecasts of 1 in and 2 in against 30 mm: misses 4.6 and 20.8 mm, chances 0.8 (right) and 0.3 (wrong)
    check('scores match the training script: mean miss, bias and snow-or-not', overall['n'] == 2 and abs(overall['maeIn'] - round(12.7 / 25.4, 2)) < 1e-9
          and abs(overall['biasIn'] - round(8.1 / 25.4, 2)) < 1e-9 and overall['accuracy'] == 0.5, overall)
    check('grouped by lead, with nothing from after the day', [row['leadDays'] for row in summary['byLead']] == [1, 2])
    record = pipeline.websiteRecord(scoreArray, date(2026, 12, 19))
    check('the website record marks which predictions are scored and carries NOAA in inches', [run['scored'] for run in record[0]['history']] == [True, True, False, False]
          and record[0]['noaaIn'] == round(30.0 / 25.4, 2) and record[2]['noaaIn'] is None and record[0]['history'][3]['leadDays'] == -1, record[0]['history'])

    #Missed runs: Dec 10 predicted by the runs on Dec 6, 7 and 9, so the Dec 8 run left nothing; the model's first run was Dec 6
    missedArray = accuracy.ensureDates(accuracy.rowsToArray([]), date(2026, 12, 5), date(2026, 12, 12))
    for runDay in (6, 7, 9):
        missedArray = accuracy.addPredictions(missedArray, [[date(2026, 12, 10), 0.5, 5.0, 10.0]], f'2026-12-{runDay:02d}T00:10:00+00:00')
    missedArray = accuracy.addPredictions(missedArray, [[date(2026, 12, 12), 0.5, 5.0, 10.0]], '2026-12-11T00:10:00+00:00')
    dec10 = missedArray[accuracy.rowIndexOf(missedArray, date(2026, 12, 10))]
    check('the run days the model was running on are known', accuracy.runDays(missedArray) == ['2026-12-06', '2026-12-07', '2026-12-09', '2026-12-11'])
    check('a day the server did not run shows as a missed run, days before the first run do not',
          accuracy.missedRunDays(dec10, '2026-12-06', '2026-12-11', 1, 7) == ['2026-12-08', '2026-12-10', '2026-12-11'], accuracy.missedRunDays(dec10, '2026-12-06', '2026-12-11', 1, 7))
    record = pipeline.websiteRecord(missedArray, date(2026, 12, 19))
    check('the website record lists each date\'s missed run days', next(day for day in record if day['date'] == '2026-12-10')['missed'] == ['2026-12-08', '2026-12-10', '2026-12-11'])

    #The front page reads the newest prediction of each date from yesterday on, with the latest run's weather for that date
    days = pipeline.websiteDays(scoreArray, [{'date': '2026-12-03', 'windMph': 40, 'windDir': 270, 'hiF': 20, 'loF': 10, 'rainIn': 0.0, 'total': 99}], date(2026, 12, 3))
    check('the front page takes the newest prediction and that day\'s weather', [day['date'] for day in days] == ['2026-12-03'] and days[0]['expectedMm'] == 10.0
          and days[0]['windMph'] == 40 and days[0]['total'] == round(10.0 / 25.4, 2), days)

    #Carrying over an archive an older server left behind, then moving the older files away
    with tempfile.TemporaryDirectory() as temporaryDirectory:
        legacy = np.empty((1, 2), dtype=object)
        legacy[0, 0] = date(2026, 12, 3)
        legacy[0, 1] = np.array([[date(2026, 12, 2), 0.7, 10.0, 12.0], [date(2026, 12, 3), 0.6, 8.0, 11.0]], dtype=object)
        np.save(os.path.join(temporaryDirectory, 'forecastArchive(test).npy'), legacy, allow_pickle=True)
        np.save(os.path.join(temporaryDirectory, 'rollingForecast(test).npy'), np.zeros((1, 4)), allow_pickle=True)
        json.dump({'issued': '2026-12-03T00:05:00+00:00'}, open(os.path.join(temporaryDirectory, 'latestOutlook(test).json'), 'w'))
        folded, carried = accuracy.foldLegacyArchive(scoreArray, temporaryDirectory, 'test')
        dec3 = folded[accuracy.rowIndexOf(folded, date(2026, 12, 3)), 1]
        check('an older archive\'s new run is carried over once, with its full time', carried == 1 and len(dec3) == 2 and dec3[-1][0] == '2026-12-03T00:05:00+00:00', dec3)
        moved = accuracy.moveLegacyArrays(temporaryDirectory, 'test')
        check('then the older files are moved into Superseded-Arrays', sorted(moved) == ['forecastArchive(test).npy', 'rollingForecast(test).npy']
              and os.path.isfile(os.path.join(temporaryDirectory, accuracy.supersededFolder, 'forecastArchive(test).npy')) and not os.path.isfile(os.path.join(temporaryDirectory, 'forecastArchive(test).npy')))

    if offline:
        print('  skip  the live NOAA pull needs the internet')
        return
    live = accuracy.loadAccuracy(os.path.join(tempfile.gettempdir(), 'never-saved.npy'))
    report = accuracy.syncNoaa(live)
    seasonReports = [row[0] for row in live if row[2] is not None]
    check('live, NOAA answers and reports this season from July 1', report['error'] is None and seasonReports and seasonReports[0] == accuracy.seasonStart(accuracy.utcToday()), report)

#===== 6. THE WEB SERVER =====
def fetch(url, method = 'GET'):
    request = urllib.request.Request(url, method=method)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, response.read(), response.headers
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers

def checkServer(network, metricMeans, metricDeviations, modelInfo, offline):
    section('WEB SERVER')
    state = server.ForecastState(network, metricMeans, metricDeviations, modelInfo, 6.0, server.dailyRunHourUtc, offline)
    state.refresh()
    check('the server has an outlook to serve', state.outlook is not None, 'stale' if state.outlook and state.outlook.get('stale') else 'fresh')
    httpServer = server.SummitStakeServer(('127.0.0.1', 0), server.buildHandler(state))
    threading.Thread(target=httpServer.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{httpServer.server_address[1]}'
    try:
        status, body, headers = fetch(base + '/')
        html = body.decode('utf-8')
        check('the page serves', status == 200 and 'text/html' in headers['Content-Type'], status)
        check('the model hook is filled in', server.outlookMarker not in html and 'const MODEL_OUTLOOK = ' in html)
        start = html.index('const MODEL_OUTLOOK = ') + len('const MODEL_OUTLOOK = ')
        injected = json.loads(html[start:html.index(';\nif (MODEL_OUTLOOK)', start)])
        status, body, headers = fetch(base + '/api/outlook')
        apiOutlook = json.loads(body)
        check('api/outlook serves json', status == 200 and 'application/json' in headers['Content-Type'])
        check('the page and api/outlook carry the same forecast', injected == apiOutlook)
        status, body, _ = fetch(base + '/api/status')
        status_ = json.loads(body)
        check('api/status names the model', status == 200 and status_['model']['file'] == modelInfo['file'], status_['model']['file'])
        #Offline the server never runs the forecast, so it has no next run to report
        check('api/status gives the daily run time and the next run', status_['dailyRunUtc'] == f'{server.dailyRunHourUtc:02d}:00' and (status_['nextRun'] is None) == offline, status_['nextRun'])
        check('HEAD requests answer without a body', fetch(base + '/', 'HEAD')[0] == 200)
        blocked = ['/src/app.js', '/../.env', '/..%2F..%2F.env', '/Integration/RunSummitStake.py', '/Model-Checkpoints/', '/terrain-data.js', '/api/outlook/x']
        check('nothing else in the repository is reachable', all(fetch(base + path)[0] == 404 for path in blocked), ', '.join(blocked))
    finally:
        httpServer.shutdown()
        httpServer.server_close()

#===== 7. THE BUILT PAGE =====
def checkWebsite():
    section('WEBSITE')
    page = os.path.join(websiteDirectory, 'summit-stake.html')
    check('summit-stake.html exists', os.path.isfile(page))
    html = open(page, encoding='utf-8').read()
    check('it holds exactly one model hook', html.count(server.outlookMarker) == 1)
    check('the work in progress chart is not built in', 'avyChart' not in html)
    check('the served page has no test bench', all(text not in html for text in ('id="bench"', 'id="benchToggle"', 'summitStake.bench', 'syncBench')))
    check('it starts the map from the season in the accuracy record', 'function seasonSoFar(' in html and 'info.record' in html)
    check('the docs have the day dropdown with step buttons, the forecast day header, the accuracy table and the season total',
          all(text in html for text in ('id="recBtn"', 'role="listbox"', 'id="recPrev"', 'id="recNext"', 'id="recTarget"', 'id="accRows"', 'id="seasonBox"')))
    benchPage = os.path.join(websiteDirectory, 'summit-stake-bench.html')
    check('summit-stake-bench.html exists', os.path.isfile(benchPage))
    benchHtml = open(benchPage, encoding='utf-8').read()
    check('the bench page has the bench', 'id="bench"' in benchHtml and 'syncBench' in benchHtml)
    check('the bench page is never linked to the model', server.outlookMarker not in benchHtml and "fetch('api/outlook'" not in benchHtml and 'linkModel' not in benchHtml and 'recBtn' not in benchHtml)
    check('no build markers are left in either page', not any(marker in text for text in (html, benchHtml) for marker in ('<BENCH>', '</BENCH>', '<LINKED>', '</LINKED>')))
    sourceDirectory = os.path.join(websiteDirectory, 'src')
    newestSource = max(os.path.getmtime(os.path.join(root, name)) for root, _, names in os.walk(sourceDirectory) for name in names)
    check('it is newer than every source file', newestSource <= os.path.getmtime(page), 'rebuild with python3 Front-End/src/build.py' if newestSource > os.path.getmtime(page) else '')

#===== 8. OFFLINE FALLBACK =====
def checkFallback(network, metricMeans, metricDeviations, modelInfo, outlook):
    section('OFFLINE FALLBACK')
    if outlook is None:
        print('  skip  no live outlook to save for the fallback check')
        return
    savedDirectory = pipeline.rollingDirectory
    with tempfile.TemporaryDirectory() as temporaryDirectory:
        pipeline.rollingDirectory = temporaryDirectory
        try:
            pipeline.saveForecast(outlook, [[date.fromisoformat(d['date']), d['likelihood'], d['expectedMm'], d['amountIfSnowingMm']] for d in outlook['days']])
            state = server.ForecastState(network, metricMeans, metricDeviations, modelInfo, 6.0, server.dailyRunHourUtc, True)
            state.refresh()
            check('offline the last saved outlook is served', state.outlook is not None and len(state.outlook['days']) == len(outlook['days']))
            check('and it is marked stale for the website', bool(state.outlook and state.outlook['stale']))
            check('saved outlooks carry the season record from July 1', bool(state.outlook and state.outlook.get('record') and state.outlook['record'][0]['date'].endswith('-07-01')))
            check('and the front page reads the newest prediction from the array', bool(state.outlook) and all(day['expectedMm'] == original['expectedMm'] for day, original in zip(state.outlook['days'], outlook['days'])))
        finally:
            pipeline.rollingDirectory = savedDirectory

#===== 9. DAILY SCHEDULE =====
#A stand-in forecast replaces the Open Meteo call, so these checks run offline and save only into a temporary folder
def checkDailySchedule(network, metricMeans, metricDeviations, modelInfo):
    section('DAILY SCHEDULE')
    utc = timezone.utc
    check('before the run hour the last run was yesterday', server.lastScheduledRun(datetime(2026, 12, 15, 12, 30, tzinfo=utc), 18) == datetime(2026, 12, 14, 18, tzinfo=utc))
    check('after the run hour the last run was today', server.lastScheduledRun(datetime(2026, 12, 15, 12, 30, tzinfo=utc), 0) == datetime(2026, 12, 15, 0, tzinfo=utc))
    check('right on the run hour counts as today', server.lastScheduledRun(datetime(2026, 12, 15, 0, 0, tzinfo=utc), 0) == datetime(2026, 12, 15, 0, tzinfo=utc))
    runCount = [0]
    def standInForecast(*_):
        runCount[0] += 1
        today = accuracy.utcToday()
        #Microseconds, since two stand-in runs can land inside one second and the array keeps one prediction per run time
        outlook = {'model': modelInfo, 'issued': datetime.now(utc).isoformat(), 'stale': False,
                   'days': [{'date': today.isoformat(), 'total': 0.5, 'chance': 60, 'expectedMm': 12.7}]}
        return outlook, [[today, 0.6, 12.7, 21.0]]
    def failingForecast(*_):
        raise ConnectionError('no wifi')
    def newState():
        return server.ForecastState(network, metricMeans, metricDeviations, modelInfo, 6.0, server.dailyRunHourUtc, False)
    pullCount = [0]
    def standInPull(start, end):
        pullCount[0] += 1
        return {}
    savedRunForecast, savedDirectory, savedClock, savedPull = pipeline.runForecast, pipeline.rollingDirectory, server.clockCheckSeconds, accuracy.pullNoaaSnowfall
    with tempfile.TemporaryDirectory() as temporaryDirectory:
        pipeline.rollingDirectory = temporaryDirectory
        pipeline.runForecast = standInForecast
        accuracy.pullNoaaSnowfall = standInPull
        try:
            state = newState()
            state.startUp()
            now = datetime.now(utc)
            check('a first start with nothing saved runs straight away', runCount[0] == 1 and state.outlook is not None)
            check('the next run is the next run hour, less than a day away', (state.nextRun.hour, state.nextRun.minute) == (server.dailyRunHourUtc, 0) and now < state.nextRun <= now + timedelta(days=1), state.nextRun.isoformat())
            restarted = newState()
            restarted.startUp()
            check('a restart on the same forecast day serves the saved run, no second run', runCount[0] == 1 and restarted.outlook['issued'] == state.outlook['issued'] and restarted.outlook['stale'] is False)
            check('but it still asks NOAA for the dates waiting on a report', pullCount[0] == 2, pullCount[0])
            sameRun = np.load(pipeline.accuracyPath(modelInfo['label']), allow_pickle=True)
            check('and the restart added no second prediction', len(sameRun[accuracy.rowIndexOf(sameRun, accuracy.utcToday()), 1]) == 1)
            check('and it waits for the same next run', restarted.nextRun == state.nextRun)
            restarted.startUp(runNow = True)
            check('--run_now forces a fresh run', runCount[0] == 2)
            forced = np.load(pipeline.accuracyPath(modelInfo['label']), allow_pickle=True)
            check('which is appended beside the first, not written over it', len(forced[accuracy.rowIndexOf(forced, accuracy.utcToday()), 1]) == 2)
            #A saved outlook from before the last run time means that day's run was missed, so starting up catches up
            latestPath = os.path.join(temporaryDirectory, f'latestOutlook({modelInfo["label"]}).json')
            olderOutlook = json.load(open(latestPath))
            olderOutlook['issued'] = (server.lastScheduledRun(datetime.now(utc), server.dailyRunHourUtc) - timedelta(minutes=1)).isoformat(timespec='seconds')
            json.dump(olderOutlook, open(latestPath, 'w'))
            newState().startUp()
            check('a start after a missed run time runs to catch up', runCount[0] == 3)
            #A failed run keeps the last outlook, marked stale, and tries again in 30 minutes instead of waiting a day
            pipeline.runForecast = failingForecast
            state.refresh()
            retryGap = (state.nextRun - datetime.now(utc)).total_seconds() / 60
            check('a failed run keeps the last outlook, marked stale', state.outlook is not None and state.outlook['stale'] and 'no wifi' in state.lastError)
            check(f'and retries in {server.retryMinutes} minutes', abs(retryGap - server.retryMinutes) < 1, f'{retryGap:.1f} min')
            pipeline.runForecast = standInForecast
            state.refresh()
            check('the next good run clears the stale mark and goes back to the run hour', not state.outlook['stale'] and state.lastError is None and state.nextRun.hour == server.dailyRunHourUtc)
            #The background thread runs once when the run time passes, then waits for the next day
            server.clockCheckSeconds = 0.05
            state.nextRun = datetime.now(utc) - timedelta(seconds=1)
            countBefore, stopEvent = runCount[0], threading.Event()
            threading.Thread(target=server.runDaily, args=(state, stopEvent), daemon=True).start()
            for _ in range(100):
                if runCount[0] > countBefore:
                    break
                stopEvent.wait(0.05)
            stopEvent.wait(0.5)
            stopEvent.set()
            check('the background thread runs once when the run time passes', runCount[0] == countBefore + 1, f'{runCount[0] - countBefore} run(s)')
            check('then waits for the next day', state.nextRun == server.lastScheduledRun(datetime.now(utc), server.dailyRunHourUtc) + timedelta(days=1), state.nextRun.isoformat())
        finally:
            pipeline.runForecast, pipeline.rollingDirectory, server.clockCheckSeconds = savedRunForecast, savedDirectory, savedClock
            accuracy.pullNoaaSnowfall = savedPull

#===== WIRING EVERYTHING TOGETHER =====
def main():
    parser = argparse.ArgumentParser(description='Checks the link between the trained snow network and the Summit Stake website')
    parser.add_argument('--model_file', type=str, default=server.activeModelFile)
    parser.add_argument('--offline', action='store_true', help='skip the checks that call Open Meteo')
    inputs = parser.parse_args()
    #Keep every saved forecast from these checks out of the real Rolling-Predictions folder
    savedDirectory = pipeline.rollingDirectory
    temporaryDirectory = tempfile.mkdtemp()
    pipeline.rollingDirectory = temporaryDirectory
    try:
        network, metricMeans, metricDeviations, modelInfo, checkpointPath = checkCheckpoint(inputs.model_file)
        checkDefinition(checkpointPath)
        checkMetricMath()
        checkAccuracyArray()
        checkNoaaSeasonScores(inputs.offline)
        outlook = None
        if not inputs.offline:
            outlook, _ = checkLiveForecast(network, metricMeans, metricDeviations, modelInfo)
        else:
            #Offline, serve a copy of whatever this model last saved in the real folder
            for name in (f'latestOutlook({modelInfo["label"]}).json', f'snowfallAccuracy({modelInfo["label"]}).npy'):
                if os.path.isfile(os.path.join(savedDirectory, name)):
                    shutil.copy(os.path.join(savedDirectory, name), temporaryDirectory)
        checkServer(network, metricMeans, metricDeviations, modelInfo, inputs.offline)
        checkWebsite()
        checkFallback(network, metricMeans, metricDeviations, modelInfo, outlook)
        checkDailySchedule(network, metricMeans, metricDeviations, modelInfo)
    finally:
        pipeline.rollingDirectory = savedDirectory
        shutil.rmtree(temporaryDirectory, ignore_errors=True)
    failed = [name for name, passed in results if not passed]
    print(f'\n**** {len(results) - len(failed)} of {len(results)} checks passed ****')
    for name in failed:
        print(f'  FAILED  {name}')
    sys.exit(1 if failed else 0)

if __name__ == '__main__':
    main()
