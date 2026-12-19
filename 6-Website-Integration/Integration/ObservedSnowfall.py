#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 12/18/26
#Purpose: Pulls the snow that actually fell on the Mount Washington summit, keeps it in a rolling numpy array beside the forecasts, and scores every archived forecast against it once its day has been measured.
#Notes: Two outside records, each used for what it is best at. NOAA's GHCND daily SNOW for station USW00014755 is the exact series the network was trained and tested on, so it is the only record a forecast is scored against; it posts about a week late. The Mount Washington Observatory's preliminary F6 form posts within a few days and is the summit's published season total, so the season snowfall is summed from it. The two do not always split a storm across the same days, which is why they are never mixed inside one score. Built with Claude Code.

#Necessary libraries
import os
import io
import re
import time
import numpy as np
import pandas as pd
import requests
from datetime import date, timedelta
from dotenv import load_dotenv

#===== OUTLINE =====
#Pull NOAA's daily SNOW for the season so far, and the observatory's F6 form for each month of the season
#Merge both into one rolling array, a row per day: [date, NOAA mm, F6 mm], NaN where a record has not posted that day yet
#Sum the season from the measured days, using the network's own forecast only for days nothing has measured yet
#Score every archived forecast whose day NOAA has measured, and keep those scores as their own array

#===== DEFINE FILE PATHS =====
thisDirectory = os.path.dirname(os.path.abspath(__file__))
rollingDirectory = os.path.join(thisDirectory, "Rolling-Predictions") #Same folder the forecasts are kept in
#NOAA GHCND API - Load token from .env instead of hardcoding it in source, the same file the data pipeline reads
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(thisDirectory))), '.env'))

#===== DEFINE THE OUTSIDE RECORDS =====
#The summit station the training labels came from, and its rolling array of measured snowfall
stationId = 'USW00014755'
observedPath = os.path.join(rollingDirectory, f'observedSnowfall({stationId}).npy')
noaaUrl = 'https://www.ncei.noaa.gov/cdo-web/api/v2/data'
f6Url = 'https://mountwashington.org/uploads/pdf/forms/{year}/{month:02d}.pdf'
#A snow season runs July 1 to June 30, the same span the observatory's season total covers
seasonStartMonth = 7
millimetresPerInch = 25.4
#The F6 day rows read DAY MAX MIN AVG NORM DEPART HEAT COOL PRECIP SNOW DEPTH ..., so new snow is the tenth value
f6SnowColumn = 9
monthNames = ['JANUARY', 'FEBRUARY', 'MARCH', 'APRIL', 'MAY', 'JUNE', 'JULY', 'AUGUST', 'SEPTEMBER', 'OCTOBER', 'NOVEMBER', 'DECEMBER']
#Preliminary forms are corrected after the fact, so this month and the one before are pulled again every time
f6RefreshMonths = 2
#Which record the season total takes a day from, first choice first. The observatory's is the summit's published total
#and posts days sooner; switch the order to sum from NOAA instead
seasonSourceOrder = ('f6', 'noaa')

#Rolling observed array, one row per measured day
observedDate = 0
observedNoaaMm = 1
observedF6Mm = 2
observedWidth = 3

#Score array, one row per archived forecast whose day NOAA has measured
scoreDate = 0
scoreIssued = 1
scoreLead = 2
scoreLikelihood = 3
scoreAmount = 4
scoreAmountIfSnowing = 5
scoreObserved = 6
scoreWidth = 7

#===== THE SEASON =====
#July 1 of the season a day belongs to
def seasonStart(day):
    return date(day.year if day.month >= seasonStartMonth else day.year - 1, seasonStartMonth, 1)

#Every (year, month) from the season's start up to and including the given day
def seasonMonths(day):
    year, month = seasonStart(day).year, seasonStartMonth
    months = []
    while (year, month) <= (day.year, day.month):
        months.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months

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

#===== MOUNT WASHINGTON OBSERVATORY F6 FORM =====
#One month's preliminary form, read straight from its PDF. Trace (T) is no measurable snow, the same as NOAA records it
#The days are checked against the form's own SUM row, so a change in the form's layout is caught rather than misread
def readF6Text(pdfText, year, month):
    if not re.search(rf'{monthNames[month - 1]}\s+{year}', pdfText):
        raise ValueError(f'the form is not for {monthNames[month - 1].title()} {year}')
    daySnowInches, formTotal = {}, None
    for line in pdfText.split('\n'):
        values = line.split()
        if len(values) <= f6SnowColumn + 1:
            continue
        if values[0] == 'SUM':
            formTotal = 0.0 if values[f6SnowColumn] == 'T' else float(values[f6SnowColumn])
        elif values[0].isdigit() and 1 <= int(values[0]) <= 31:
            snowValue = values[f6SnowColumn]
            if snowValue == 'T':
                daySnowInches[int(values[0])] = 0.0
            else:
                try:
                    daySnowInches[int(values[0])] = float(snowValue)
                except ValueError:
                    continue #M or a blank, not measured that day
    if daySnowInches and formTotal is not None and abs(sum(daySnowInches.values()) - formTotal) > 0.15:
        raise ValueError(f'days add to {sum(daySnowInches.values()):.1f} in but the form totals {formTotal:.1f} in')
    return {date(year, month, day): round(inches * millimetresPerInch, 2) for day, inches in daySnowInches.items()}

def pullF6Month(year, month):
    import pypdf
    response = requests.get(f6Url.format(year=year, month=month), timeout=60)
    if(response.status_code == 404):
        return {} #This month's form has not been posted yet
    if(response.status_code != 200):
        raise RuntimeError(f'the observatory returned {response.status_code} for {year}-{month:02d}')
    pdfText = '\n'.join(page.extract_text() or '' for page in pypdf.PdfReader(io.BytesIO(response.content)).pages)
    return readF6Text(pdfText, year, month)

#===== ROLLING OBSERVED ARRAY =====
#The path is looked up when called rather than fixed at import, so the integration tests can point it at a temporary copy
def loadObservedSnowfall(path = None):
    path = path or observedPath
    if not os.path.isfile(path):
        return np.empty((0, observedWidth), dtype=object)
    storedObserved = np.load(path, allow_pickle=True)
    return storedObserved.reshape(-1, observedWidth) if storedObserved.ndim == 1 else storedObserved

#Every measured day as {date: (NOAA mm or None, F6 mm or None)}
def observedLookup(storedObserved):
    lookup = {}
    for row in storedObserved:
        noaaMm, f6Mm = row[observedNoaaMm], row[observedF6Mm]
        lookup[pd.Timestamp(row[observedDate]).date()] = (None if noaaMm is None or np.isnan(noaaMm) else float(noaaMm),
                                                          None if f6Mm is None or np.isnan(f6Mm) else float(f6Mm))
    return lookup

#Pull both records and fold them into the array on disk. A new value replaces the old one, since both records get corrected,
#and a record that cannot be reached leaves its earlier values in place. Each source fails on its own without stopping the other
def updateObservedSnowfall(today = None, path = None, pullNoaa = pullNoaaSnowfall, pullF6 = pullF6Month):
    today = today or date.today()
    path = path or observedPath
    lookup = observedLookup(loadObservedSnowfall(path))
    report = {'errors': []}
    try:
        noaaDays = pullNoaa(seasonStart(today), today)
        for day, millimetres in noaaDays.items():
            lookup[day] = (millimetres, lookup.get(day, (None, None))[1])
        report['noaaDays'] = len(noaaDays)
    except Exception as error:
        report['errors'].append(f'NOAA: {type(error).__name__}: {error}')
    allMonths = seasonMonths(today)
    havePulled = {(day.year, day.month) for day, values in lookup.items() if values[1] is not None}
    f6Days = 0
    for monthIndex, (year, month) in enumerate(allMonths):
        if (year, month) in havePulled and monthIndex < len(allMonths) - f6RefreshMonths:
            continue #An older month already on disk, its form will not change
        try:
            for day, millimetres in pullF6(year, month).items():
                lookup[day] = (lookup.get(day, (None, None))[0], millimetres)
                f6Days += 1
        except Exception as error:
            report['errors'].append(f'F6 {year}-{month:02d}: {type(error).__name__}: {error}')
    report['f6Days'] = f6Days
    storedObserved = np.empty((len(lookup), observedWidth), dtype=object)
    for rowIndex, day in enumerate(sorted(lookup)):
        noaaMm, f6Mm = lookup[day]
        storedObserved[rowIndex] = [day, np.nan if noaaMm is None else noaaMm, np.nan if f6Mm is None else f6Mm]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, storedObserved, allow_pickle=True)
    report.update(observedStatus(storedObserved))
    print(f'Observed snowfall  NOAA through {report["noaaThrough"]}, observatory F6 through {report["f6Through"]}'
          + (f', {len(report["errors"])} problem(s): ' + '; '.join(report['errors']) if report['errors'] else ''))
    return storedObserved, report

#The last day each record has reached, and given a season's first day, what each record totals for that season
def observedStatus(storedObserved, seasonFirstDay = None):
    lookup = observedLookup(storedObserved)
    noaaDays = [day for day, values in lookup.items() if values[0] is not None]
    f6Days = [day for day, values in lookup.items() if values[1] is not None]
    status = {'station': stationId,
              'noaaThrough': max(noaaDays).isoformat() if noaaDays else None,
              'f6Through': max(f6Days).isoformat() if f6Days else None}
    if seasonFirstDay is not None:
        status['noaaSeasonIn'] = round(sum(lookup[day][0] for day in noaaDays if day >= seasonFirstDay) / millimetresPerInch, 2) if noaaDays else None
        status['f6SeasonIn'] = round(sum(lookup[day][1] for day in f6Days if day >= seasonFirstDay) / millimetresPerInch, 2) if f6Days else None
    return status

#===== SEASON SNOWFALL =====
#The season so far, measured wherever a record has measured it and the network's forecast only for days nothing has yet.
#`through` is the last day counted; the website adds its own outlook days after that up to its local today
def seasonSnowfall(rollingPredictions, windowStart, storedObserved, rollingDate = 0, rollingAmount = 2):
    lookup = observedLookup(storedObserved)
    predicted = {pd.Timestamp(row[rollingDate]).date(): float(row[rollingAmount]) for row in rollingPredictions}
    firstDay = seasonStart(windowStart - timedelta(days=1))
    measuredDays = [day for day, values in lookup.items() if day >= firstDay and any(value is not None for value in values)]
    lastMeasured = max(measuredDays) if measuredDays else None
    through = max(lastMeasured or windowStart - timedelta(days=1), windowStart - timedelta(days=1))
    sourceIndex = {'noaa': 0, 'f6': 1}
    measuredMm, predictedMm, predictedDays, sourceDays = 0.0, 0.0, [], {'noaa': 0, 'f6': 0}
    day = firstDay
    while day <= through:
        values = lookup.get(day, (None, None))
        source = next((name for name in seasonSourceOrder if values[sourceIndex[name]] is not None), None)
        if source:
            measuredMm += values[sourceIndex[source]]
            sourceDays[source] += 1
        elif day in predicted:
            predictedMm += predicted[day]
            predictedDays.append(day.isoformat())
        day += timedelta(days=1)
    return {
        'inches': round((measuredMm + predictedMm) / millimetresPerInch, 2),
        'through': through.isoformat(),
        'seasonStart': firstDay.isoformat(),
        'measuredIn': round(measuredMm / millimetresPerInch, 2),
        'measuredThrough': lastMeasured.isoformat() if lastMeasured else None,
        'measuredDays': sourceDays,
        'predictedIn': round(predictedMm / millimetresPerInch, 2),
        'predictedDays': predictedDays,
    }

#===== SCORING EVERY ARCHIVED FORECAST =====
#Each forecast in the archive set beside NOAA's measurement of its day, the label the network trained on
def scoreArchive(storedArchive, storedObserved, archiveDate = 0, archiveHistory = 1):
    lookup = observedLookup(storedObserved)
    scoreRows = []
    for row in storedArchive:
        forecastDay = pd.Timestamp(row[archiveDate]).date()
        noaaMm = lookup.get(forecastDay, (None, None))[0]
        if noaaMm is None:
            continue
        for historyRow in row[archiveHistory]:
            issuedOn = pd.Timestamp(historyRow[0]).date()
            scoreRows.append([forecastDay, issuedOn, (forecastDay - issuedOn).days, float(historyRow[1]), float(historyRow[2]), float(historyRow[3]), noaaMm])
    storedScores = np.empty((len(scoreRows), scoreWidth), dtype=object)
    for rowIndex, scoreRow in enumerate(scoreRows):
        storedScores[rowIndex] = scoreRow
    return storedScores

#The same three numbers the training script reports, for one group of scored forecasts: mean miss, bias, and how often snow or no snow was called right
def scoreGroup(scoreRows):
    expected = np.array([row[scoreAmount] for row in scoreRows], dtype=float)
    measured = np.array([row[scoreObserved] for row in scoreRows], dtype=float)
    chance = np.array([row[scoreLikelihood] for row in scoreRows], dtype=float)
    return {
        'n': len(scoreRows),
        'days': len({row[scoreDate] for row in scoreRows}),
        'maeIn': round(float(np.abs(expected - measured).mean()) / millimetresPerInch, 2),
        'biasIn': round(float((expected - measured).mean()) / millimetresPerInch, 2),
        'accuracy': round(float(((chance >= 0.5) == (measured > 0)).mean()), 3),
        'zeroMaeIn': round(float(measured.mean()) / millimetresPerInch, 2), #what always forecasting no snow would have missed by
    }

#Grouped by lead time, so the drop off with lead shows. Runs issued after their day began (negative lead) are not forecasts and are left out
def scoreSummary(storedScores):
    forecastRows = [row for row in storedScores if row[scoreLead] >= 0]
    byLead = {}
    for row in forecastRows:
        byLead.setdefault(int(row[scoreLead]), []).append(row)
    return {
        'overall': scoreGroup(forecastRows) if forecastRows else None,
        'byLead': [dict(scoreGroup(byLead[lead]), leadDays=lead) for lead in sorted(byLead)],
    }

#===== RUN ON ITS OWN =====
#python3 ObservedSnowfall.py pulls both records now and prints the season so far
if __name__ == '__main__':
    storedObserved, report = updateObservedSnowfall()
    lookup = observedLookup(storedObserved)
    for (label, index) in (('NOAA', 0), ('Observatory F6', 1)):
        seasonDays = [values[index] for day, values in lookup.items() if day >= seasonStart(date.today()) and values[index] is not None]
        print(f'{label:<15} {len(seasonDays):3d} days, {sum(seasonDays) / millimetresPerInch:5.1f} in this season')
