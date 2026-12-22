#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 12/22/26
#Purpose: Checks what the public site depends on: that this folder's copies match folder 6, and that a nightly run writes the right files, runs once a day, and survives Open Meteo being down.
#Notes: Stand-ins replace Open Meteo and NOAA, and everything is saved in a temporary folder, so the live record is never touched. Built with Claude Code

#===== HOW TO RUN =====
#   python3 7-Live-Hosting/Integration/Integration-Tests/LiveHostingTest.py

import os
import sys
import json
import filecmp
import tempfile
from datetime import datetime, timedelta, timezone

#===== DEFINE FILE PATHS =====
integrationDirectory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [integrationDirectory, os.path.dirname(integrationDirectory)]
import LiveForecastPipeline as pipeline
import SnowfallAccuracy as accuracy
import RunSummitStake as server
import PublishSummitStake as publisher
import CopyFromWebsiteIntegration as copier

#===== RECORD EVERY CHECK =====
results = []
def check(name, passed, detail = ''):
    results.append((name, bool(passed)))
    print(f'  {"PASS" if passed else "FAIL"}  {name}' + (f'   ({detail})' if detail else ''))
def section(title):
    print(f'\n===== {title} =====')

#===== 1. THE COPIES =====
def checkCopies():
    section('COPIES FROM FOLDER 6')
    modelFile, modelLabel = copier.activeModel()
    for name in copier.copiedFiles + [f'Integration/Model-Checkpoints/{modelFile}']:
        live = os.path.join(copier.liveDirectory, name)
        check(f'{name} matches folder 6', os.path.isfile(live) and filecmp.cmp(live, os.path.join(copier.websiteDirectory, name), shallow=False))
    check('there is a live record for this model', os.path.isfile(pipeline.accuracyPath(modelLabel)))

#===== 2. THE PUBLISHED SITE =====
#The files GitHub Pages shows, written into a temporary folder with stand-ins for Open Meteo and NOAA
def checkPublishedSite(network, metricMeans, metricDeviations, modelInfo):
    section('PUBLISHED SITE')
    utc = timezone.utc
    runCount, weatherUp = [0], [True]
    def standInForecast(*_):
        if not weatherUp[0]:
            raise ConnectionError('no wifi')
        runCount[0] += 1
        today = accuracy.utcToday()
        return {'model': modelInfo, 'issued': datetime.now(utc).isoformat(), 'stale': False, 'days': []}, [[today, 0.6, 12.7, 21.0]]
    def nightlyRun(siteDirectory):
        state = server.ForecastState(network, metricMeans, metricDeviations, modelInfo, 6.0, server.dailyRunHourUtc, False)
        publisher.publish(state, siteDirectory)
        read = lambda name: open(os.path.join(siteDirectory, *name.split('/')), encoding='utf-8').read()
        return state, read('index.html'), json.loads(read('api/outlook')), json.loads(read('api/status'))
    savedRunForecast, savedDirectory, savedPull = pipeline.runForecast, pipeline.rollingDirectory, accuracy.pullNoaaSnowfall
    with tempfile.TemporaryDirectory() as temporaryDirectory:
        siteDirectory = os.path.join(temporaryDirectory, 'site')
        pipeline.rollingDirectory = os.path.join(temporaryDirectory, 'rolling')
        pipeline.runForecast = standInForecast
        accuracy.pullNoaaSnowfall = lambda start, end: {}
        try:
            state, html, outlook, status = nightlyRun(siteDirectory)
            published = sorted(os.path.relpath(os.path.join(root, name), siteDirectory) for root, _, names in os.walk(siteDirectory) for name in names)
            check('the site is three files and nothing else', published == ['api/outlook', 'api/status', 'index.html'], ', '.join(published))
            start = html.index('const MODEL_OUTLOOK = ') + len('const MODEL_OUTLOOK = ')
            check('the published page and api/outlook carry the same forecast', json.loads(html[start:html.index(';\nif (MODEL_OUTLOOK)', start)]) == outlook)
            check('api/status matches the forecast and names the next daily run', status['issued'] == outlook['issued'] and datetime.fromisoformat(status['nextRun']) == server.lastScheduledRun(datetime.now(utc), server.dailyRunHourUtc) + timedelta(days=1), status['nextRun'])
            nightlyRun(siteDirectory)
            check('a second run on the same day makes no second forecast', runCount[0] == 1, f'{runCount[0]} run(s)')
            #Move the saved run back a day and take Open Meteo away, so today has no run and cannot get one
            savedPath = pipeline.latestOutlookPath(modelInfo['label'])
            saved = json.load(open(savedPath, encoding='utf-8'))
            saved['issued'] = (datetime.now(utc) - timedelta(days=1, minutes=1)).isoformat()
            json.dump(saved, open(savedPath, 'w', encoding='utf-8'))
            weatherUp[0] = False
            state, html, outlook, status = nightlyRun(siteDirectory)
            check('without Open Meteo the last forecast is still published, marked stale', outlook['stale'] and status['stale'] and outlook['issued'] == saved['issued'] and any('no wifi' in warning for warning in publisher.warnings(state)))
            weatherUp[0] = True
            check('the next try that night makes the missing forecast', not nightlyRun(siteDirectory)[3]['stale'] and runCount[0] == 2, f'{runCount[0]} run(s)')
        finally:
            pipeline.runForecast, pipeline.rollingDirectory, accuracy.pullNoaaSnowfall = savedRunForecast, savedDirectory, savedPull

#===== WIRING EVERYTHING TOGETHER =====
def main():
    checkCopies()
    checkPublishedSite(*pipeline.loadTrainedModel(pipeline.locateCheckpoint(server.activeModelFile)))
    failed = [name for name, passed in results if not passed]
    print(f'\n**** {len(results) - len(failed)} of {len(results)} checks passed ****')
    for name in failed:
        print(f'  FAILED  {name}')
    sys.exit(1 if failed else 0)

if __name__ == '__main__':
    main()
