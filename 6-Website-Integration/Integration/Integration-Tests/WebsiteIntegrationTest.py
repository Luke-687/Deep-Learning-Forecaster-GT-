#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 12/14/26
#Purpose: Checks every link between the trained network and the Summit Stake website: the checkpoint, the copied network definition, the live metric math, the forecast run, the rolling array, the measured snowfall and scores, the web server, and the built page.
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
import ObservedSnowfall as observed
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

#===== 4. THE ROLLING ARRAY =====
def checkRollingArray():
    section('ROLLING ARRAY')
    with tempfile.TemporaryDirectory() as temporaryDirectory:
        rollingPath = os.path.join(temporaryDirectory, 'rollingForecast(test).npy')
        first = [[date(2026, 12, 1) + timedelta(days=i), 0.5, 5.0, 10.0] for i in range(14)]
        np.save(rollingPath, pipeline.updateRollingForecast(rollingPath, first), allow_pickle=True)
        second = [[date(2026, 12, 2) + timedelta(days=i), 0.9, 9.0, 10.0] for i in range(14)]
        merged = pipeline.updateRollingForecast(rollingPath, second)
        check('merged log keeps rows of 4', merged.ndim == 2 and merged.shape[1] == 4, merged.shape)
        check('15 distinct days after a one day shift', len(merged) == 15 and len({row[0] for row in merged}) == 15)
        check('overlapping days take the newer forecast', float(merged[1][1]) == 0.9 and float(merged[0][1]) == 0.5)
        flat = np.array(first, dtype=object).reshape(-1)
        np.save(rollingPath, flat, allow_pickle=True)
        check('an old flattened log is reshaped back into rows', pipeline.loadRollingForecast(rollingPath).shape == (14, 4))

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

#===== 5b. SEASON SNOWPACK =====
#The map's starting snow: the observed total, plus logged predictions after the observed date and before the outlook window
def checkSeasonSnowpack():
    section('SEASON SNOWPACK')
    observed = pipeline.observedThroughDate
    rows = np.array([[observed - timedelta(days=1), 0.9, 254.0, 300.0],    #already inside the observed total
                     [observed, 0.9, 254.0, 300.0],                         #the observed date itself, also counted already
                     [observed + timedelta(days=1), 0.5, 25.4, 50.8],       #1 inch predicted after it
                     [observed + timedelta(days=2), 0.5, 50.8, 60.0],       #2 inches
                     [observed + timedelta(days=3), 0.5, 76.2, 90.0]], dtype=object)   #the window's first day, the website counts it
    snowpack = pipeline.seasonSnowpack(rows, observed + timedelta(days=3))
    check('observed total plus only the logged days between it and the window', abs(snowpack['inches'] - (pipeline.observedSeasonSnowfallIn + 3.0)) < 1e-9, snowpack['inches'])
    check('through is the day before the window', snowpack['through'] == (observed + timedelta(days=2)).isoformat(), snowpack['through'])
    early = pipeline.seasonSnowpack(rows, observed)
    check('a window that starts before the observed date adds nothing', early['inches'] == pipeline.observedSeasonSnowfallIn and early['through'] == observed.isoformat(), early)

#===== 5c. MEASURED SNOWFALL AND SCORES =====
#The two outside records, the season total built from them, and the score of every archived forecast. Stand-in records are
#used so the numbers can be worked out by hand; the live pull is checked separately and saves into the temporary folder
def checkObservedRecords(offline):
    section('MEASURED SNOWFALL AND SCORES')
    form = ("PRELIMINARY LOCAL CLIMATOLOGICAL DATA MONTH YEAR\nDECEMBER  2026\n"
            "1 13 5 9 16 -7 56 0 0.01 0.2 4 63.5 108 300 (NW) 235 42 9 1269\n"
            "2 25 13 19 16 3 46 0 T T 4 23.1 39 310 (NW) 473 85 5\n"
            "3 38 10 24 14 10 41 0 1.96 2.4 4 65.9 126 270 (W) 0 0 10 12469\n"
            "4 11 0\n"
            "SUM 76 28 ---- ---- ---- 143 0 1.97 2.6 ---- 152.5 ---- ---- 708 ---- 24 ----\n")
    days = observed.readF6Text(form, 2026, 12)
    check('the F6 form reads each day, a trace as zero, and skips days still to come', days == {date(2026, 12, 1): 5.08, date(2026, 12, 2): 0.0, date(2026, 12, 3): 60.96}, days)
    def raises(function):
        try:
            function()
            return False
        except ValueError:
            return True
    check('a form whose days do not add to its own total is refused', raises(lambda: observed.readF6Text(form.replace('SUM 76 28 ---- ---- ---- 143 0 1.97 2.6', 'SUM 76 28 ---- ---- ---- 143 0 1.97 9.9'), 2026, 12)))
    check('a form for the wrong month is refused', raises(lambda: observed.readF6Text(form, 2026, 11)))
    check('the season runs from July 1', observed.seasonStart(date(2027, 2, 3)) == date(2026, 7, 1) and observed.seasonStart(date(2026, 7, 1)) == date(2026, 7, 1)
          and observed.seasonMonths(date(2026, 9, 9)) == [(2026, 7), (2026, 8), (2026, 9)])

    with tempfile.TemporaryDirectory() as temporaryDirectory:
        path = os.path.join(temporaryDirectory, 'observed.npy')
        noaa = {date(2026, 7, 1): 0.0, date(2026, 12, 1): 30.0, date(2026, 12, 2): 10.0}
        f6 = {date(2026, 7, 1): 0.0, date(2026, 12, 1): 25.4, date(2026, 12, 2): 0.0, date(2026, 12, 3): 50.8}
        stored, report = observed.updateObservedSnowfall(date(2026, 12, 4), path, lambda start, end: noaa, lambda year, month: {day: mm for day, mm in f6.items() if (day.year, day.month) == (year, month)})
        lookup = observed.observedLookup(stored)
        check('both records fold into one array, NaN where a record has not posted', lookup[date(2026, 12, 3)] == (None, 50.8) and lookup[date(2026, 12, 1)] == (30.0, 25.4) and not report['errors'], report)
        def downNoaa(start, end):
            raise ConnectionError('no wifi')
        stored, report = observed.updateObservedSnowfall(date(2026, 12, 4), path, downNoaa, lambda year, month: {})
        check('a record that cannot be reached keeps its earlier days', observed.observedLookup(stored)[date(2026, 12, 1)] == (30.0, 25.4) and len(report['errors']) == 1, report['errors'])

        rolling = np.array([[date(2026, 12, 2), 0.9, 254.0, 260.0],    #measured, so the forecast is not used
                            [date(2026, 12, 4), 0.5, 25.4, 50.8],      #nothing has measured it, 1 inch predicted
                            [date(2026, 12, 5), 0.5, 50.8, 60.0]], dtype=object)   #the window's first day, the website counts it
        season = observed.seasonSnowfall(rolling, date(2026, 12, 5), stored)
        check('the season sums measured days (F6 first) and forecasts only unmeasured ones', abs(season['measuredIn'] - 3.0) < 1e-9 and abs(season['predictedIn'] - 1.0) < 1e-9
              and abs(season['inches'] - 4.0) < 1e-9 and season['predictedDays'] == ['2026-12-04'], season)
        check('through is the day before the window when nothing has measured past it', season['through'] == '2026-12-04' and season['measuredThrough'] == '2026-12-03', season['through'])
        pipelineSeason = pipeline.seasonSnowpack(rolling, date(2026, 12, 5), stored)
        check('the website snowpack uses the measured record once it reaches the season start', pipelineSeason == season)
        check('without a measured record it falls back to the hand-entered total', pipeline.seasonSnowpack(rolling, date(2026, 12, 5), stored[1:])['measuredIn'] == pipeline.observedSeasonSnowfallIn)
        early = observed.seasonSnowfall(rolling, date(2026, 12, 2), stored)
        check('a measured day inside the window moves through past it, so the website never counts it twice', early['through'] == '2026-12-03', early['through'])

        archive = np.empty((2, 2), dtype=object)
        archive[0] = [date(2026, 12, 1), np.array([[date(2026, 11, 29), 0.8, 25.4, 30.0], [date(2026, 11, 30), 0.3, 50.8, 60.0], [date(2026, 12, 2), 0.9, 0.0, 1.0]], dtype=object)]
        archive[1] = [date(2026, 12, 3), np.array([[date(2026, 12, 2), 0.7, 10.0, 12.0]], dtype=object)]   #NOAA has not measured Dec 3
        scores = observed.scoreArchive(archive, stored)
        check('every forecast of a NOAA-measured day is scored, nothing else', len(scores) == 3 and all(row[observed.scoreObserved] == 30.0 for row in scores), len(scores))
        summary = observed.scoreSummary(scores)
        overall = summary['overall']
        #two real forecasts of 1 in and 2 in against 30 mm: misses 4.6 and 20.8 mm, chances 0.8 (right) and 0.3 (wrong)
        check('scores match the training script: mean miss, bias and snow-or-not', overall['n'] == 2 and abs(overall['maeIn'] - round(12.7 / 25.4, 2)) < 1e-9
              and abs(overall['biasIn'] - round(8.1 / 25.4, 2)) < 1e-9 and overall['accuracy'] == 0.5, overall)
        check('a run made after its day began is not scored', [row['leadDays'] for row in summary['byLead']] == [1, 2])

        savedDirectory = pipeline.rollingDirectory
        pipeline.rollingDirectory = temporaryDirectory
        savedPath = observed.observedPath
        observed.observedPath = path
        try:
            outlook = pipeline.attachRecords({'model': {}}, rolling, archive, date(2026, 12, 5), 'test')
        finally:
            pipeline.rollingDirectory = savedDirectory
            observed.observedPath = savedPath
        check('the score array is saved beside the forecasts', os.path.isfile(os.path.join(temporaryDirectory, 'forecastScores(test).npy')))
        firstDay = outlook['archive'][0]
        check('the website archive carries what each day measured', firstDay['noaaIn'] == round(30.0 / 25.4, 2) and firstDay['f6In'] == 1.0 and outlook['archive'][1]['noaaIn'] is None, firstDay)
        check('and the scores and how far each record has reached', outlook['scores']['overall']['n'] == 2 and outlook['observed']['noaaThrough'] == '2026-12-02' and outlook['observed']['f6Through'] == '2026-12-03')

    if offline:
        print('  skip  the live pull of both records needs the internet')
        return
    stored, report = observed.updateObservedSnowfall()
    status = observed.observedStatus(stored)
    check('live, NOAA and the observatory both answer', not report['errors'] and status['noaaThrough'] and status['f6Through'], report['errors'] or status)
    seasonDays = [day for day in observed.observedLookup(stored) if day >= observed.seasonStart(date.today())]
    check('and the season is covered from July 1', min(seasonDays) == observed.seasonStart(date.today()) if seasonDays else False, f'{len(seasonDays)} days')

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
    check('it starts the map from the season snowfall so far', 'START_SNOWPACK_IN = 28.2' in html and 'info.snowpack' in html)
    check('the docs have the day dropdown, the accuracy table and the season total', all(text in html for text in ('id="recBtn"', 'role="listbox"', 'id="accRows"', 'id="seasonBox"')))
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
            check('saved outlooks carry the season snowpack', bool(state.outlook and state.outlook.get('snowpack', {}).get('inches', 0) >= pipeline.observedSeasonSnowfallIn), state.outlook.get('snowpack') if state.outlook else None)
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
        outlook = {'model': modelInfo, 'issued': datetime.now(utc).isoformat(timespec='seconds'), 'stale': False,
                   'days': [{'date': '2026-12-15', 'total': 0.5, 'chance': 60, 'expectedMm': 12.7}]}
        return outlook, [[date(2026, 12, 15), 0.6, 12.7, 21.0]]
    def failingForecast(*_):
        raise ConnectionError('no wifi')
    def newState():
        return server.ForecastState(network, metricMeans, metricDeviations, modelInfo, 6.0, server.dailyRunHourUtc, False)
    pullCount = [0]
    def standInPull(*_, **__):
        pullCount[0] += 1
        return observed.loadObservedSnowfall(), {'errors': []}
    savedRunForecast, savedDirectory, savedClock, savedPull = pipeline.runForecast, pipeline.rollingDirectory, server.clockCheckSeconds, observed.updateObservedSnowfall
    with tempfile.TemporaryDirectory() as temporaryDirectory:
        pipeline.rollingDirectory = temporaryDirectory
        pipeline.runForecast = standInForecast
        observed.updateObservedSnowfall = standInPull
        try:
            state = newState()
            state.startUp()
            now = datetime.now(utc)
            check('a first start with nothing saved runs straight away', runCount[0] == 1 and state.outlook is not None)
            check('the next run is the next run hour, less than a day away', (state.nextRun.hour, state.nextRun.minute) == (server.dailyRunHourUtc, 0) and now < state.nextRun <= now + timedelta(days=1), state.nextRun.isoformat())
            restarted = newState()
            restarted.startUp()
            check('a restart on the same forecast day serves the saved run, no second run', runCount[0] == 1 and restarted.outlook['issued'] == state.outlook['issued'] and restarted.outlook['stale'] is False)
            check('but it still pulls the measured records, as every run does', pullCount[0] == 2, pullCount[0])
            check('and it waits for the same next run', restarted.nextRun == state.nextRun)
            restarted.startUp(runNow = True)
            check('--run_now forces a fresh run', runCount[0] == 2)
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
            observed.updateObservedSnowfall = savedPull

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
    #The measured snowfall too: the checks read and write a copy, the real array is never touched
    savedObservedPath = observed.observedPath
    observed.observedPath = os.path.join(temporaryDirectory, os.path.basename(savedObservedPath))
    if os.path.isfile(savedObservedPath):
        shutil.copy(savedObservedPath, observed.observedPath)
    try:
        network, metricMeans, metricDeviations, modelInfo, checkpointPath = checkCheckpoint(inputs.model_file)
        checkDefinition(checkpointPath)
        checkMetricMath()
        checkRollingArray()
        checkSeasonSnowpack()
        checkObservedRecords(inputs.offline)
        outlook = None
        if not inputs.offline:
            outlook, _ = checkLiveForecast(network, metricMeans, metricDeviations, modelInfo)
        else:
            #Offline, serve whatever this model last saved in the real folder
            latest = os.path.join(savedDirectory, f'latestOutlook({modelInfo["label"]}).json')
            if os.path.isfile(latest):
                shutil.copy(latest, temporaryDirectory)
        checkServer(network, metricMeans, metricDeviations, modelInfo, inputs.offline)
        checkWebsite()
        checkFallback(network, metricMeans, metricDeviations, modelInfo, outlook)
        checkDailySchedule(network, metricMeans, metricDeviations, modelInfo)
    finally:
        pipeline.rollingDirectory = savedDirectory
        observed.observedPath = savedObservedPath
        shutil.rmtree(temporaryDirectory, ignore_errors=True)
    failed = [name for name, passed in results if not passed]
    print(f'\n**** {len(results) - len(failed)} of {len(results)} checks passed ****')
    for name in failed:
        print(f'  FAILED  {name}')
    sys.exit(1 if failed else 0)

if __name__ == '__main__':
    main()
