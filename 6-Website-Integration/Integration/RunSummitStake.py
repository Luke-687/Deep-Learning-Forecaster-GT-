#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 12/14/26
#Purpose: Runs the Summit Stake website with live neural network snowfall predictions, for this computer and for every phone and laptop on the same wifi.
#Notes: Python standard library web server, nothing extra to install beyond what 5-Live-Reporting already uses. The page is Front-End/summit-stake.html; the forecast is written straight into it as it is served, and re-run once a day. Built with Claude Code.

#===== HOW TO RUN =====
#   cd 6-Website-Integration/Integration
#   python3 RunSummitStake.py
#Then open the address it prints. "On this computer" is http://localhost:8000; "On your wifi" is the address to give anyone on the same network.
#Stop it with Control-C. The first time, macOS may ask whether Python can accept incoming connections: allow it, or other devices cannot reach the site.

#===== MODEL BEING RUN =====
#To run a different model: put its snowNetwork(label).pt file in Integration/Model-Checkpoints and change this one line,
#or leave it and start with   python3 RunSummitStake.py --model_file "snowNetwork(label).pt"
#The architecture, normalizer, and test scores all travel inside the checkpoint, so nothing else needs editing.
activeModelFile = "snowNetwork(64x32-d20-f7-v2).pt"

#===== DAILY FORECAST RUN =====
#The network predicts whole UTC days, so the forecast runs once a day as a new UTC day begins, when no day in the outlook is part way through
#Hour 0 is 7 PM Eastern in winter (8 PM in summer). Change the hour here, or start with   python3 RunSummitStake.py --run_hour_utc 12
#Restarting the server does not add a second run: if this day's run already happened its saved outlook is served. --run_now forces a fresh one
dailyRunHourUtc = 0

#Necessary libraries
import os
import sys
import json
import socket
import errno
import argparse
import threading
import subprocess
from datetime import datetime, timezone, timedelta
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import LiveForecastPipeline as pipeline
import ObservedSnowfall as observed

#===== OUTLINE =====
#Load the chosen checkpoint once, run the live forecast, then serve two things and nothing else:
#   /              the website, with the latest outlook written into it so the page opens on the model's numbers
#   /api/outlook   the same outlook as json, which the open page re-reads to pick up the daily run
#   /api/status    which model is running, when it last forecast, and the last error if Open Meteo failed
#Each run, and each restart, first pulls the snow that actually fell (NOAA and the observatory's F6 form) so the season total and the docs page's scores use measured days
#A background thread re-runs the forecast once a day; if Open Meteo cannot be reached the last saved outlook is served, marked stale, and the run is retried every 30 minutes until it works

#===== DEFINE FILE PATHS =====
thisDirectory = os.path.dirname(os.path.abspath(__file__))
websiteDirectory = os.path.join(os.path.dirname(thisDirectory), "Front-End")
websitePage = os.path.join(websiteDirectory, "summit-stake.html") #Built by Front-End/src/build.py
websiteSources = os.path.join(websiteDirectory, "src")
#The page holds this exact text where the outlook goes, the front end treats null as no model linked
outlookMarker = "/*__MODEL_OUTLOOK__*/null"
#A failed daily run is tried again this often, so one dropped connection does not leave the site a whole day behind
retryMinutes = 30
#How often the background thread looks at the clock to see whether the run time has come
clockCheckSeconds = 60

#===== DAILY SCHEDULE =====
#The most recent daily run time at or before now, in UTC
def lastScheduledRun(now, runHourUtc):
    scheduledRun = now.replace(hour=runHourUtc, minute=0, second=0, microsecond=0)
    return scheduledRun if scheduledRun <= now else scheduledRun - timedelta(days=1)

#When a saved outlook was issued, so a restart can tell whether this day's run already happened
def issuedTime(outlook):
    try:
        return datetime.fromisoformat(outlook['issued'])
    except (KeyError, TypeError, ValueError):
        return None

#Run times are kept in UTC; print them in this computer's own time
def localTime(moment):
    return moment.astimezone().strftime('%a %b %d, %I:%M %p').replace(' 0', ' ')

#===== FORECAST STATE SHARED BY THE SERVER THREADS =====
class ForecastState:
    def __init__(self, network, metricMeans, metricDeviations, modelInfo, warnDeviations, runHourUtc, offline):
        self.network = network
        self.metricMeans = metricMeans
        self.metricDeviations = metricDeviations
        self.modelInfo = modelInfo
        self.warnDeviations = warnDeviations
        self.runHourUtc = runHourUtc
        self.offline = offline
        #A short cache: it only spares Open Meteo repeat calls inside one run, every daily run fetches fresh weather
        self.openmeteo = pipeline.buildOpenMeteoClient(expireSeconds = 600)
        self.outlook = None
        self.observedReport = None #What the last pull of the measured records reached, and any record that could not be reached
        self.lastError = None
        self.lastRun = None
        self.nextRun = None
        self.startedAt = datetime.now(timezone.utc)
        self.runLock = threading.Lock()
        self.pageLock = threading.Lock()
        self.pageCache = (None, None, None) #(page modified time, outlook issued time, served bytes)

    #Pull the measured snowfall records. A record that cannot be reached never stops the forecast, its earlier days stay on disk
    def updateObservations(self):
        if self.offline:
            return
        try:
            self.observedReport = observed.updateObservedSnowfall()[1]
        except Exception as error:
            self.observedReport = {'errors': [f'{type(error).__name__}: {error}']}
            print(f'Measured snowfall could not be updated, {self.observedReport["errors"][0]}')

    #One forecast run; a failure keeps the previous outlook and records why
    def refresh(self):
        with self.runLock:
            self.updateObservations()
            if self.offline:
                self.outlook = self.outlook or pipeline.loadLatestOutlook(self.modelInfo['label'])
                self.lastError = None if self.outlook else 'offline and no saved outlook for this model yet'
                return self.outlook
            try:
                outlook, windowPredictions = pipeline.runForecast(self.network, self.metricMeans, self.metricDeviations,
                                                                  self.modelInfo, self.openmeteo, self.warnDeviations)
                pipeline.saveForecast(outlook, windowPredictions)
                self.outlook = outlook
                self.lastError = None
            except Exception as error:
                self.lastError = f'{type(error).__name__}: {error}'
                print(f'\nForecast run failed, {self.lastError}')
                if self.outlook is None:
                    self.outlook = pipeline.loadLatestOutlook(self.modelInfo['label'])
                    if self.outlook:
                        print(f'  serving the last saved outlook from {self.outlook["issued"]}, marked stale')
                elif not self.outlook.get('stale'):
                    self.outlook = dict(self.outlook, stale = True)
            self.lastRun = datetime.now(timezone.utc)
            self.scheduleNextRun()
            return self.outlook

    #After a good run the next one is tomorrow's run time; after a failed one, a retry in 30 minutes
    def scheduleNextRun(self):
        now = datetime.now(timezone.utc)
        if self.lastError is None:
            self.nextRun = lastScheduledRun(now, self.runHourUtc) + timedelta(days=1)
        else:
            self.nextRun = now + timedelta(minutes=retryMinutes)

    #On start, serve this day's run if it already happened so a restart never adds a second run in one day; otherwise run now to catch up
    def startUp(self, runNow = False):
        savedOutlook = None if (runNow or self.offline) else pipeline.loadLatestOutlook(self.modelInfo['label'])
        savedIssued = issuedTime(savedOutlook) if savedOutlook else None
        if savedIssued and savedIssued >= lastScheduledRun(datetime.now(timezone.utc), self.runHourUtc):
            #No new forecast, but days may have been measured since it was saved, so pull them and recount before serving
            self.updateObservations()
            savedOutlook = pipeline.loadLatestOutlook(self.modelInfo['label'])
            self.outlook = dict(savedOutlook, stale = False)
            self.lastRun = savedIssued
            self.lastError = None
            self.scheduleNextRun()
            print(f'This forecast day already has its run, from {localTime(savedIssued)}, so that is served (start with --run_now to run a fresh one)')
            return self.outlook
        return self.refresh()

    #The website with the latest outlook written into it, rebuilt only when the page file or the forecast changes
    def page(self):
        pageModified = os.path.getmtime(websitePage)
        issued = self.outlook['issued'] if self.outlook else None
        with self.pageLock:
            cachedModified, cachedIssued, cachedBytes = self.pageCache
            if cachedBytes is not None and cachedModified == pageModified and cachedIssued == issued:
                return cachedBytes
            with open(websitePage, encoding='utf-8') as pageFile:
                html = pageFile.read()
            if html.count(outlookMarker) != 1:
                raise RuntimeError(f'{websitePage} has no model hook, rebuild it with python3 Front-End/src/build.py')
            #json inside a script tag: a literal </ would end the script early, so escape it
            outlookJson = json.dumps(self.outlook, separators=(',', ':')).replace('</', '<\\/') if self.outlook else 'null'
            servedBytes = html.replace(outlookMarker, outlookJson).encode('utf-8')
            self.pageCache = (pageModified, issued, servedBytes)
            return servedBytes

    def status(self):
        return {
            'model': self.modelInfo,
            'issued': self.outlook['issued'] if self.outlook else None,
            'stale': bool(self.outlook and self.outlook.get('stale')),
            'days': len(self.outlook['days']) if self.outlook else 0,
            'sanity': self.outlook.get('sanity') if self.outlook else None,
            'lastRun': self.lastRun.isoformat(timespec='seconds') if self.lastRun else None,
            'lastError': self.lastError,
            'dailyRunUtc': f'{self.runHourUtc:02d}:00',
            'nextRun': self.nextRun.isoformat(timespec='seconds') if self.nextRun else None,
            'offline': self.offline,
            'observed': dict(self.outlook.get('observed') or {}, errors = (self.observedReport or {}).get('errors', [])) if self.outlook else None,
            'runningSince': self.startedAt.isoformat(timespec='seconds'),
        }

#===== BACKGROUND DAILY RUN =====
#Run the forecast once a day so the rolling history keeps growing even when nobody has the page open
#The clock is checked once a minute rather than sleeping a whole day, so a Mac that slept through the run time catches up as soon as it wakes
def runDaily(state, stopEvent):
    while not stopEvent.wait(clockCheckSeconds):
        if state.nextRun is not None and datetime.now(timezone.utc) >= state.nextRun:
            print(f'\n[{datetime.now():%a %H:%M}] daily forecast run')
            state.refresh()
            print(f'  next run {localTime(state.nextRun)}')

#===== THE SERVER =====
#A threaded server with a deeper connection queue: the standard library default of 5 drops connections when a few phones load the page at once
class SummitStakeServer(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True

#===== REQUEST HANDLING =====
#Only the three addresses above are served; anything else is a 404, so the rest of the repository is never reachable over the network
def buildHandler(state):
    class SummitStakeHandler(BaseHTTPRequestHandler):
        server_version = 'SummitStake/1.0'

        def send(self, code, body, contentType, cacheControl = 'no-store'):
            self.send_response(code)
            self.send_header('Content-Type', contentType)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', cacheControl)
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)

        def sendJson(self, payload, code = 200):
            self.send(code, json.dumps(payload, indent=1).encode('utf-8'), 'application/json; charset=utf-8')

        def do_GET(self):
            route = self.path.split('?', 1)[0].split('#', 1)[0]
            try:
                if route in ('/', '/index.html', '/summit-stake.html'):
                    self.send(200, state.page(), 'text/html; charset=utf-8')
                elif route == '/api/outlook':
                    if state.outlook is None:
                        self.sendJson({'error': 'no forecast yet', 'lastError': state.lastError}, 503)
                    else:
                        self.sendJson(state.outlook)
                elif route == '/api/status':
                    self.sendJson(state.status())
                elif route == '/favicon.ico':
                    self.send(204, b'', 'image/x-icon')
                else:
                    self.send(404, b'Not found', 'text/plain; charset=utf-8')
            except Exception as error:
                print(f'  error serving {route}: {type(error).__name__}: {error}')
                self.send(500, f'Server error: {error}'.encode('utf-8'), 'text/plain; charset=utf-8')

        def do_HEAD(self):
            self.do_GET()

        #One tidy line per request instead of the default stderr dump
        def log_message(self, messageFormat, *messageArgs):
            sys.stdout.write(f'  {self.address_string()}  {messageFormat % messageArgs}\n')
    return SummitStakeHandler

#===== FIND THE ADDRESS OTHER DEVICES USE =====
#Connecting a UDP socket sends nothing, it only asks the system which network interface would carry the traffic
def localNetworkAddress():
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(('10.255.255.255', 1))
        return probe.getsockname()[0]
    except OSError:
        return None
    finally:
        probe.close()

#The name Macs and iPhones on the same wifi know this computer by, from System Settings > General > Sharing
def bonjourName():
    try:
        return subprocess.run(['scutil', '--get', 'LocalHostName'], capture_output=True, text=True, timeout=3).stdout.strip() or socket.gethostname().split('.')[0]
    except (OSError, subprocess.SubprocessError):
        return socket.gethostname().split('.')[0]

#Warn when the page is older than its sources, which means a front end edit has not been built yet
def checkWebsiteBuilt():
    if not os.path.isfile(websitePage):
        raise FileNotFoundError(f'{websitePage} is missing, build it with python3 Front-End/src/build.py')
    newestSource = max(os.path.getmtime(os.path.join(root, name)) for root, _, names in os.walk(websiteSources) for name in names)
    if newestSource > os.path.getmtime(websitePage):
        print(f'NOTE  Front-End/src has changes newer than summit-stake.html, rebuild with python3 Front-End/src/build.py')

#===== WIRING EVERYTHING TOGETHER =====
def main():
    inputs = buildingParser().parse_args()
    checkWebsiteBuilt()
    try:
        checkpointPath = pipeline.locateCheckpoint(inputs.model_file)
    except FileNotFoundError as error:
        raise SystemExit(f'\n{error}\nCopy the .pt file into Integration/Model-Checkpoints, or pass its full path with --model_file')
    network, metricMeans, metricDeviations, modelInfo = pipeline.loadTrainedModel(checkpointPath)
    state = ForecastState(network, metricMeans, metricDeviations, modelInfo, inputs.warn_deviations, inputs.run_hour_utc, inputs.offline)
    #Claim the port before the forecast runs, so a port already in use fails straight away instead of after the Open Meteo call
    try:
        server = SummitStakeServer((inputs.host, inputs.port), buildHandler(state))
    except OSError as error:
        if error.errno == errno.EADDRINUSE:
            raise SystemExit(f'\nPort {inputs.port} is already in use, most likely by another copy of this server.'
                             f' Stop it, or pick another port:  python3 RunSummitStake.py --port {inputs.port + 1}')
        raise
    state.startUp(inputs.run_now)
    if state.outlook is None:
        print('\nNo forecast to show yet: the website will open on its demo days until Open Meteo can be reached')
    stopEvent = threading.Event()
    threading.Thread(target=runDaily, args=(state, stopEvent), daemon=True).start()

    networkAddress = localNetworkAddress()
    print('\n**** SUMMIT STAKE IS RUNNING ****')
    print(f'  On this computer   http://localhost:{inputs.port}')
    if inputs.host in ('0.0.0.0', '') and networkAddress:
        print(f'  On your wifi       http://{networkAddress}:{inputs.port}')
        print(f'                     http://{bonjourName()}.local:{inputs.port}  (Macs and iPhones)')
    elif inputs.host in ('0.0.0.0', ''):
        print('  On your wifi       no network found, only this computer can open the site')
    print(f'  Model              {modelInfo["file"]}')
    runTimeHere = lastScheduledRun(datetime.now(timezone.utc), inputs.run_hour_utc).astimezone().strftime('%I:%M %p').lstrip('0')
    if inputs.offline:
        print('  Forecast           offline, serving the last saved outlook with no daily run')
    else:
        print(f'  Forecast           once a day at {inputs.run_hour_utc:02d}:00 UTC ({runTimeHere} here), next run {localTime(state.nextRun)}')
    print('  Stop with Control-C\n')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopping Summit Stake')
    finally:
        stopEvent.set()
        server.server_close()

def buildingParser():
    parser = argparse.ArgumentParser(description='Serves the Summit Stake website with live predictions from a saved snow network, on this computer and the local wifi')
    parser.add_argument('--model_file', type=str, default=activeModelFile, help='checkpoint in Integration/Model-Checkpoints, or a full path to one')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--host', type=str, default='0.0.0.0', help='0.0.0.0 lets other devices on the wifi in, 127.0.0.1 keeps it to this computer')
    parser.add_argument('--run_hour_utc', type=int, default=dailyRunHourUtc, choices=range(24), metavar='0-23', help='UTC hour of the once a day forecast run')
    parser.add_argument('--run_now', action='store_true', help='run a fresh forecast at start even if this day already has its run')
    parser.add_argument('--warn_deviations', type=float, default=6.0, help='flag live metrics this far outside the training range')
    parser.add_argument('--offline', action='store_true', help='skip Open Meteo and serve the last saved outlook')
    return parser

if __name__ == '__main__':
    main()
