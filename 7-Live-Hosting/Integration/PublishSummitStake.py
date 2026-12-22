#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 12/22/26
#Purpose: Runs the day's forecast once and writes the Summit Stake website as plain files, so GitHub Pages can show it to anyone on the internet without a computer at home left on.
#Notes: Uses RunSummitStake.py's own forecast state, so the published site and the local one can never disagree on the model, the schedule or the page. .github/workflows/summit-stake.yml at the top of the repository runs this every night. Built with Claude Code

#===== HOW TO RUN =====
#   cd 7-Live-Hosting/Integration
#   python3 PublishSummitStake.py              what GitHub runs: forecast if this day has no run yet, ask NOAA, write the site
#   python3 PublishSummitStake.py --offline    write the site from the last saved run, nothing is forecast and Rolling-Predictions is left alone
#The site goes into 7-Live-Hosting/Published-Site. To look at it:   python3 -m http.server 8010 --directory ../Published-Site
#Without --offline this adds to the live record, which is GitHub's job. The model is activeModelFile in folder 6's RunSummitStake.py, brought over by CopyFromWebsiteIntegration.py

#Necessary libraries
import os
import sys
import json
import argparse
from datetime import datetime, timezone, timedelta
import LiveForecastPipeline as pipeline
import RunSummitStake as server

#===== OUTLINE =====
#Start up exactly as the server does: if this forecast day already has its run, serve that and only ask NOAA; otherwise run the forecast
#That is what makes it safe to run several times a night: the first run that works makes the day's forecast, the rest only look for NOAA reports
#Then write the same three things the server answers with, at the same addresses, so the page cannot tell the difference
#If Open Meteo cannot be reached the last saved forecast is written, marked stale, and the nightly job tries again later

#===== DEFINE FILE PATHS =====
publishedDirectory = os.path.join(os.path.dirname(server.thisDirectory), "Published-Site") #Rebuilt every run, not kept in git

#===== WRITE THE SITE =====
#Only these three files are ever published, nothing else in the repository
def writeSite(state, siteDirectory):
    compact = lambda payload: json.dumps(payload, separators=(',', ':')).encode('utf-8')
    siteFiles = {'index.html': state.page(), 'api/outlook': compact(state.outlook), 'api/status': compact(state.status())}
    for name, contents in siteFiles.items():
        path = os.path.join(siteDirectory, *name.split('/'))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as siteFile:
            siteFile.write(contents)
    return {name: len(contents) for name, contents in siteFiles.items()}

#===== RUN THE DAY AND PUBLISH IT =====
def publish(state, siteDirectory):
    state.startUp()
    if state.outlook is None:
        raise SystemExit(f'\nNothing to publish: no forecast and no saved run for this model ({state.lastError})')
    #The server retries a failed run in 30 minutes, the nightly job does not, so the page is always told the next daily run
    if not state.offline:
        state.nextRun = server.lastScheduledRun(datetime.now(timezone.utc), state.runHourUtc) + timedelta(days=1)
    return writeSite(state, siteDirectory)

#A line starting ::warning:: is shown on the run's summary page on GitHub
def warnings(state):
    noaaError = ((state.outlook.get('noaa') or {}).get('lastSync') or {}).get('error')
    if state.outlook.get('stale') and not state.offline:
        yield f'No new forecast, the last one is published marked OLD FORECAST. {state.lastError}'
    if noaaError:
        yield f'NOAA was not read, its waiting dates are asked for again next run. {noaaError}'

#===== WIRING EVERYTHING TOGETHER =====
def main():
    parser = argparse.ArgumentParser(description='Runs the forecast once and writes the Summit Stake website as files for GitHub Pages')
    parser.add_argument('--model_file', type=str, default=server.activeModelFile, help='checkpoint in Integration/Model-Checkpoints, or a full path to one')
    parser.add_argument('--output', type=str, default=publishedDirectory, help='folder the site is written into')
    parser.add_argument('--warn_deviations', type=float, default=6.0, help='flag live metrics this far outside the training range')
    parser.add_argument('--offline', action='store_true', help='skip Open Meteo and NOAA and write the last saved run')
    inputs = parser.parse_args()
    network, metricMeans, metricDeviations, modelInfo = pipeline.loadTrainedModel(pipeline.locateCheckpoint(inputs.model_file))
    state = server.ForecastState(network, metricMeans, metricDeviations, modelInfo, inputs.warn_deviations, server.dailyRunHourUtc, inputs.offline)
    written = publish(state, inputs.output)
    for warning in warnings(state):
        print(f'::warning::{warning}')
    print(f'\n**** SITE WRITTEN **** {os.path.abspath(inputs.output)}')
    print('  ' + ', '.join(f'{name} {size:,} bytes' for name, size in written.items()))
    print(f'  Model {modelInfo["file"]}, forecast from {state.outlook["issued"]}')
    sys.stdout.flush()

if __name__ == '__main__':
    main()
