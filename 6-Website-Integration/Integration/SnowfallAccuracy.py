#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 12/19/26
#Purpose: Keeps the snowfall accuracy array, the long term record the whole website is built on. One row per date since July 1, holding every prediction the model has made for that date and, once NOAA posts it, the snow that actually fell.
#Notes: A row is [date, [predictions], NOAA report]. Each daily run appends its predictions to their dates and nothing is ever written over, so a date collects every forecast made for it as it drew closer. The NOAA report stays None until NOAA's GHCND record for the summit station posts that date; NOAA runs several days behind, so a date is first asked for once it is 3 days old, and then on every run until it arrives. NOAA's record is the series the network was trained and tested on, so it is the season total wherever it exists and the only thing a prediction is scored against. Replaces the overwriting rolling array, the separate forecast archive, and the separate measured snowfall array. Built with Claude Code.

#Necessary libraries
import os
import json
import time
import shutil
import numpy as np
import requests
from datetime import date, datetime, timedelta, timezone
from dotenv import load_dotenv

#===== OUTLINE =====
#Load the array, or start one with an empty row for every date from July 1 of this snow season to today
#Append each run's predictions to their dates, adding rows for any new dates at the far end of its window
#Ask NOAA for every date 3 or more days old whose report is still None, and fill in whatever has posted
#Sum the season: NOAA's report wherever it exists, the newest prediction for the few days NOAA has not reached yet
#Score the predictions made before their date began against NOAA's report, grouped by how many days ahead they were made

#===== DEFINE FILE PATHS =====
thisDirectory = os.path.dirname(os.path.abspath(__file__))
#NOAA GHCND API - Load token from .env instead of hardcoding it in source, the same file the data pipeline reads
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(thisDirectory))), '.env'))
#Where the older arrays this one replaced are moved, inside Rolling-Predictions, once their predictions are carried over
supersededFolder = 'Superseded-Arrays'

#===== DEFINE THE ARRAY =====
#One row per date, every date present with no gaps
accuracyDate = 0
accuracyPredictions = 1
accuracyNoaa = 2
accuracyWidth = 3
#One entry per run inside a date's prediction list, kept in the order the runs were made, so the last entry is always the newest
#prediction. A date is indexed by its row and each prediction by the time it was made: a day can hold several runs (a forced
#--run_now beside the 7 PM run), and a day the server did not run simply has no entry from it
predictionIssued = 0            #when the run was made, an ISO time in UTC, never two entries with the same time
predictionLikelihood = 1        #chance of any snow, 0 to 1
predictionAmount = 2            #expected snowfall in mm, the likelihood times the amount if snowing
predictionAmountIfSnowing = 3   #mm
#A snow season runs July 1 to June 30
seasonStartMonth = 7
millimetresPerInch = 25.4

#===== DEFINE THE NOAA RECORD =====
#The summit station the training labels came from, pulled with the same dataset, datatype and units the data pipeline trained on
stationId = 'USW00014755'
noaaUrl = 'https://www.ncei.noaa.gov/cdo-web/api/v2/data'
#NOAA posts a date several days late, so a date is not asked for until it is this many days old
noaaLagDays = 3
#NOAA takes under a year per request, so a longer stretch of waiting dates is asked for in pieces
noaaRequestDays = 360

#===== DATES =====
#Forecast days are UTC dates, the same days the network was trained on
def utcToday():
    return datetime.now(timezone.utc).date()

#July 1 of the season a date belongs to
def seasonStart(day):
    return date(day.year if day.month >= seasonStartMonth else day.year - 1, seasonStartMonth, 1)

#How many days ahead a prediction was made: 0 is a run made as its date began, negative is a run made after
def leadDays(forecastDay, issued):
    return (forecastDay - date.fromisoformat(issued[:10])).days

#===== BUILD, LOAD AND SAVE =====
#Filled one value at a time: handing numpy a whole [date, [], None] row makes it try to read the list as another dimension
def rowsToArray(rows):
    storedAccuracy = np.empty((len(rows), accuracyWidth), dtype=object)
    for rowIndex, (rowDate, predictions, noaaReport) in enumerate(rows):
        storedAccuracy[rowIndex, accuracyDate] = rowDate
        storedAccuracy[rowIndex, accuracyPredictions] = predictions
        storedAccuracy[rowIndex, accuracyNoaa] = noaaReport
    return storedAccuracy

#A fresh row for every date: no predictions yet and no NOAA report yet. Each row gets its own list
def emptyRows(firstDay, lastDay):
    return [[firstDay + timedelta(days=offset), [], None] for offset in range((lastDay - firstDay).days + 1)]

#Make sure every date from firstDay to lastDay has a row, adding empty ones at either end. With one row per date and
#no gaps, a date's row is always its number of days after the first row
def ensureDates(storedAccuracy, firstDay, lastDay):
    if not len(storedAccuracy):
        return rowsToArray(emptyRows(firstDay, lastDay))
    arrayStart, arrayEnd = storedAccuracy[0, accuracyDate], storedAccuracy[-1, accuracyDate]
    pieces = []
    if(firstDay < arrayStart):
        pieces.append(rowsToArray(emptyRows(firstDay, arrayStart - timedelta(days=1))))
    pieces.append(storedAccuracy)
    if(lastDay > arrayEnd):
        pieces.append(rowsToArray(emptyRows(arrayEnd + timedelta(days=1), lastDay)))
    return np.concatenate(pieces) if len(pieces) > 1 else storedAccuracy

def rowIndexOf(storedAccuracy, day):
    return (day - storedAccuracy[0, accuracyDate]).days

#The array on disk, or a new one that starts on July 1 of this season. Either way it reaches today
def loadAccuracy(path, today = None):
    today = today or utcToday()
    storedAccuracy = np.load(path, allow_pickle=True) if os.path.isfile(path) else rowsToArray([])
    firstDay = storedAccuracy[0, accuracyDate] if len(storedAccuracy) else seasonStart(today)
    return ensureDates(storedAccuracy, firstDay, today)

def saveAccuracy(path, storedAccuracy):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, storedAccuracy, allow_pickle=True)

#===== ADD ONE RUN'S PREDICTIONS =====
#Each [date, likelihood, amount, amount if snowing] row from one run joins its date's list, never written over an older one.
#It goes in at its place by run time, so the list stays in time order even if an older run is added late, and the same run
#(same time) is never recorded twice
def addPredictions(storedAccuracy, windowPredictions, issued):
    windowDays = [windowRow[0] for windowRow in windowPredictions]
    storedAccuracy = ensureDates(storedAccuracy, min(windowDays), max(windowDays))
    added = 0
    for forecastDay, likelihood, amount, amountIfSnowing in windowPredictions:
        predictions = storedAccuracy[rowIndexOf(storedAccuracy, forecastDay), accuracyPredictions]
        if any(prediction[predictionIssued] == issued for prediction in predictions):
            continue
        place = sum(1 for prediction in predictions if prediction[predictionIssued] < issued)
        predictions.insert(place, [issued, float(likelihood), float(amount), float(amountIfSnowing)])
        added += 1
    print(f'Snowfall accuracy array  {added} prediction(s) added from the run at {issued}, {min(windowDays)} to {max(windowDays)}'
          + (f', {len(windowPredictions) - added} already recorded' if added < len(windowPredictions) else ''))
    return storedAccuracy

#Every prediction made for a date, in the order they were made (an empty list for a date before or after the array)
def predictionsFor(storedAccuracy, forecastDay):
    rowIndex = rowIndexOf(storedAccuracy, forecastDay)
    return storedAccuracy[rowIndex, accuracyPredictions] if 0 <= rowIndex < len(storedAccuracy) else []

#The prediction for a date made by the run at one time, or None if that run did not predict it
def predictionAt(storedAccuracy, forecastDay, issued):
    return next((prediction for prediction in predictionsFor(storedAccuracy, forecastDay) if prediction[predictionIssued] == issued), None)

#The newest prediction for a date, the last one in its list, or None if the date was never predicted
def newestPrediction(row):
    return row[accuracyPredictions][-1] if len(row[accuracyPredictions]) else None

#===== MISSED RUNS =====
#Every UTC day the model ran on at least once, oldest first
def runDays(storedAccuracy):
    return sorted({prediction[predictionIssued][:10] for row in storedAccuracy for prediction in row[accuracyPredictions]})

#The run days that should have predicted a date but left nothing for it. A run on day R covers R - pastDays to R + forecastDays - 1,
#so a date D is due a prediction from every day between D - forecastDays + 1 and D + pastDays, counted only between the model's
#first and last run days. A day the server was off, or a run that skipped the date, shows up here
def missedRunDays(row, firstRunDay, lastRunDay, pastDays, forecastDays):
    if firstRunDay is None:
        return []
    forecastDay = row[accuracyDate]
    earliest = max(forecastDay - timedelta(days = forecastDays - 1), date.fromisoformat(firstRunDay))
    latest = min(forecastDay + timedelta(days = pastDays), date.fromisoformat(lastRunDay))
    covered = {prediction[predictionIssued][:10] for prediction in row[accuracyPredictions]}
    return [(earliest + timedelta(days=offset)).isoformat() for offset in range((latest - earliest).days + 1)
            if (earliest + timedelta(days=offset)).isoformat() not in covered]

#===== NOAA GHCND SNOWFALL =====
#Same station, dataset, datatype and units the data pipeline trained on, so a score here means what the test scores mean
def pullNoaaSnowfall(startDate, endDate):
    noaaToken = os.environ.get('NOAA_TOKEN')
    if not noaaToken:
        raise RuntimeError('no NOAA_TOKEN in the .env file')
    measuredSnowfall = {}
    offset = 1
    while True:
        for attemptedCall in range(5):
            response = requests.get(noaaUrl, headers={'token': noaaToken}, timeout=60, params={
                'datasetid': 'GHCND',
                'stationid': f'GHCND:{stationId}',
                'datatypeid': 'SNOW',
                'startdate': startDate.isoformat(),
                'enddate': endDate.isoformat(),
                'units': 'metric',
                'limit': 1000,
                'offset': offset,
            })
            #NOAA throttles bursts, wait and try again rather than failing the whole run
            if response.status_code in (429, 503):
                time.sleep(2 ** attemptedCall)
                continue
            break
        if(response.status_code != 200):
            raise RuntimeError(f'NOAA returned {response.status_code}')
        results = response.json().get('results', [])
        for record in results:
            measuredSnowfall[date.fromisoformat(record['date'][:10])] = float(record['value'])
        if(len(results) < 1000):
            break
        offset += 1000
    return measuredSnowfall

#Dates old enough to ask NOAA for whose report is still None, oldest first
def noaaWaitingDays(storedAccuracy, today = None):
    lastAsked = (today or utcToday()) - timedelta(days = noaaLagDays)
    return [row[accuracyDate] for row in storedAccuracy if row[accuracyNoaa] is None and row[accuracyDate] <= lastAsked]

#Ask NOAA for every waiting date and fill in the ones it has posted. A date NOAA has not posted stays None and is asked for
#again next run; a report once filled in is never asked for again. If NOAA cannot be reached the array is left as it was
def syncNoaa(storedAccuracy, today = None, pullNoaa = None):
    today = today or utcToday()
    pullNoaa = pullNoaa or pullNoaaSnowfall
    waitingDays = noaaWaitingDays(storedAccuracy, today)
    report = {'asked': len(waitingDays), 'filled': 0, 'error': None, 'at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    try:
        spanStart = waitingDays[0] if waitingDays else None
        while spanStart is not None:
            spanEnd = min(spanStart + timedelta(days = noaaRequestDays - 1), waitingDays[-1])
            posted = pullNoaa(spanStart, spanEnd)
            for day in waitingDays:
                if spanStart <= day <= spanEnd and day in posted:
                    storedAccuracy[rowIndexOf(storedAccuracy, day), accuracyNoaa] = float(posted[day])
                    report['filled'] += 1
            spanStart = next((day for day in waitingDays if day > spanEnd), None)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
    report.update(noaaStatus(storedAccuracy, today))
    print(f'NOAA snowfall  asked for {report["asked"]} date(s), {report["filled"]} posted, reports through {report["through"]}'
          + (f', {report["error"]}' if report['error'] else ''))
    return report

#How far NOAA's reports reach, and how many old enough dates are still waiting on one
def noaaStatus(storedAccuracy, today = None):
    reportedDays = [row[accuracyDate] for row in storedAccuracy if row[accuracyNoaa] is not None]
    waitingDays = noaaWaitingDays(storedAccuracy, today)
    return {'station': stationId, 'lagDays': noaaLagDays,
            'through': max(reportedDays).isoformat() if reportedDays else None,
            'waiting': len(waitingDays), 'waitingFrom': waitingDays[0].isoformat() if waitingDays else None}

#===== THE SEASON SO FAR =====
#One date's share of the season: NOAA's report once it has posted, otherwise the newest prediction, otherwise nothing yet
def seasonValue(row):
    if row[accuracyNoaa] is not None:
        return row[accuracyNoaa], 'noaa'
    newest = newestPrediction(row)
    if newest is not None:
        return newest[predictionAmount], 'model'
    return 0.0, None

#Every date from July 1 through throughDay, summed the same way the website map sums it
def seasonTotal(storedAccuracy, throughDay):
    firstDay = seasonStart(throughDay)
    millimetres, days = {'noaa': 0.0, 'model': 0.0}, {'noaa': [], 'model': [], None: []}
    for row in storedAccuracy:
        if firstDay <= row[accuracyDate] <= throughDay:
            dayMillimetres, source = seasonValue(row)
            if source:
                millimetres[source] += dayMillimetres
            days[source].append(row[accuracyDate].isoformat())
    return {
        'seasonStart': firstDay.isoformat(),
        'through': throughDay.isoformat(),
        'inches': round((millimetres['noaa'] + millimetres['model']) / millimetresPerInch, 2),
        'noaaIn': round(millimetres['noaa'] / millimetresPerInch, 2),
        'noaaDays': len(days['noaa']),
        'modelIn': round(millimetres['model'] / millimetresPerInch, 2),
        'modelDays': days['model'],
        'missingDays': days[None],
    }

#===== SCORING AGAINST NOAA =====
#Which of a date's predictions count toward the scores: only runs made before the date began (a run after it has already
#seen part of the day), and only the first run of each UTC day, so a forced extra run never counts twice
def scoredIndices(row):
    counted, runDays = [], set()
    for predictionIndex, prediction in enumerate(row[accuracyPredictions]):
        runDay = prediction[predictionIssued][:10]
        if leadDays(row[accuracyDate], prediction[predictionIssued]) >= 0 and runDay not in runDays:
            counted.append(predictionIndex)
        runDays.add(runDay)
    return counted

#Every counted prediction of a date NOAA has reported, set beside that report
def scoreRows(storedAccuracy):
    scored = []
    for row in storedAccuracy:
        if row[accuracyNoaa] is None:
            continue
        for predictionIndex in scoredIndices(row):
            prediction = row[accuracyPredictions][predictionIndex]
            scored.append({'date': row[accuracyDate], 'leadDays': leadDays(row[accuracyDate], prediction[predictionIssued]),
                           'likelihood': prediction[predictionLikelihood], 'amount': prediction[predictionAmount], 'noaa': row[accuracyNoaa]})
    return scored

#The same three numbers the training script reports for a group of predictions: mean miss, bias, and how often snow or no snow was called right
def scoreGroup(scored):
    expected = np.array([entry['amount'] for entry in scored], dtype=float)
    measured = np.array([entry['noaa'] for entry in scored], dtype=float)
    chance = np.array([entry['likelihood'] for entry in scored], dtype=float)
    return {
        'n': len(scored),
        'days': len({entry['date'] for entry in scored}),
        'maeIn': round(float(np.abs(expected - measured).mean()) / millimetresPerInch, 2),
        'biasIn': round(float((expected - measured).mean()) / millimetresPerInch, 2),
        'accuracy': round(float(((chance >= 0.5) == (measured > 0)).mean()), 3),
        'zeroMaeIn': round(float(measured.mean()) / millimetresPerInch, 2), #what always forecasting no snow would have missed by
    }

#Every counted prediction, then grouped by lead time so the drop off with lead shows
def scoreSummary(storedAccuracy):
    scored = scoreRows(storedAccuracy)
    byLead = {}
    for entry in scored:
        byLead.setdefault(entry['leadDays'], []).append(entry)
    return {
        'overall': scoreGroup(scored) if scored else None,
        'byLead': [dict(scoreGroup(byLead[lead]), leadDays=lead) for lead in sorted(byLead)],
    }

#===== CARRYING OVER THE OLDER ARRAYS =====
#Before this array a run wrote rollingForecast(label).npy (only the newest prediction per date), forecastArchive(label).npy
#(one prediction per run day) and observedSnowfall(station).npy. Any prediction in an archive left in Rolling-Predictions
#that this array does not hold yet is carried over; the archive kept only each run's day, so the older server's latest
#outlook supplies the full time of its last run. Once the older files have been moved away this does nothing
def foldLegacyArchive(storedAccuracy, directory, modelLabel):
    archivePath = os.path.join(directory, f'forecastArchive({modelLabel}).npy')
    if not os.path.isfile(archivePath):
        return storedAccuracy, 0
    lastIssued = None
    latestPath = os.path.join(directory, f'latestOutlook({modelLabel}).json')
    if os.path.isfile(latestPath):
        with open(latestPath, encoding='utf-8') as latestFile:
            lastIssued = json.load(latestFile).get('issued')
    carried = 0
    for archiveRow in np.load(archivePath, allow_pickle=True):
        forecastDay = archiveRow[0]
        storedAccuracy = ensureDates(storedAccuracy, forecastDay, forecastDay)
        predictions = storedAccuracy[rowIndexOf(storedAccuracy, forecastDay), accuracyPredictions]
        haveRunDays = {prediction[predictionIssued][:10] for prediction in predictions}
        for runDay, likelihood, amount, amountIfSnowing in archiveRow[1]:
            runDay = runDay.isoformat() if hasattr(runDay, 'isoformat') else str(runDay)[:10]
            if runDay in haveRunDays:
                continue
            issued = lastIssued if lastIssued and lastIssued[:10] == runDay else f'{runDay}T00:00:00+00:00'
            predictions.append([issued, float(likelihood), float(amount), float(amountIfSnowing)])
            haveRunDays.add(runDay)
            carried += 1
        predictions.sort(key = lambda prediction: prediction[predictionIssued])
    return storedAccuracy, carried

#Move the older files out of the way, only after their predictions are safely saved in this array. A file of the same name
#already moved earlier is kept, the new one gets the time it was moved added to its name
def moveLegacyArrays(directory, modelLabel):
    moved = []
    for name in (f'forecastArchive({modelLabel}).npy', f'rollingForecast({modelLabel}).npy',
                 f'forecastScores({modelLabel}).npy', f'observedSnowfall({stationId}).npy'):
        legacyPath = os.path.join(directory, name)
        if not os.path.isfile(legacyPath):
            continue
        destination = os.path.join(directory, supersededFolder, name)
        if os.path.exists(destination):
            stem, extension = os.path.splitext(name)
            destination = os.path.join(directory, supersededFolder, f'{stem}-{datetime.now():%Y%m%dT%H%M%S}{extension}')
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.move(legacyPath, destination)
        moved.append(name)
    return moved

#===== RUN ON ITS OWN =====
#python3 SnowfallAccuracy.py prints every model's array: how much it holds, how far NOAA has reached, the season so far,
#and the last two weeks of rows. Add --sync to ask NOAA for every waiting date first
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Prints the snowfall accuracy array for every model in Rolling-Predictions')
    parser.add_argument('--sync', action='store_true', help='ask NOAA for every date still waiting on its report, and save')
    inputs = parser.parse_args()
    rollingDirectory = os.path.join(thisDirectory, 'Rolling-Predictions')
    for name in sorted(os.listdir(rollingDirectory)):
        if not (name.startswith('snowfallAccuracy(') and name.endswith(').npy')):
            continue
        path = os.path.join(rollingDirectory, name)
        storedAccuracy = loadAccuracy(path)
        print(f'\n**** {name} ****')
        if inputs.sync:
            syncNoaa(storedAccuracy)
            saveAccuracy(path, storedAccuracy)
        predictionCount = sum(len(row[accuracyPredictions]) for row in storedAccuracy)
        status = noaaStatus(storedAccuracy)
        season = seasonTotal(storedAccuracy, utcToday() - timedelta(days=1))
        print(f'{len(storedAccuracy)} dates, {storedAccuracy[0, accuracyDate]} to {storedAccuracy[-1, accuracyDate]}, holding {predictionCount} prediction(s)')
        print(f'NOAA reports through {status["through"]}, {status["waiting"]} date(s) old enough and still waiting')
        print(f'Season so far {season["inches"]:.1f} in through {season["through"]}: NOAA {season["noaaIn"]:.1f} in over {season["noaaDays"]} days,'
              f' newest predictions {season["modelIn"]:.1f} in over {len(season["modelDays"])} days, {len(season["missingDays"])} day(s) with neither')
        print(f'{"date":<12} {"predictions":>11} {"newest":>9} {"NOAA":>8}')
        for row in storedAccuracy[-14:]:
            newest = newestPrediction(row)
            print(f'{str(row[accuracyDate]):<12} {len(row[accuracyPredictions]):11d} {"" if newest is None else f"{newest[predictionAmount]:6.1f} mm":>9}'
                  f' {"None" if row[accuracyNoaa] is None else f"{row[accuracyNoaa]:5.1f} mm":>8}')
