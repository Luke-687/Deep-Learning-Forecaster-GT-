#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 12/22/26
#Purpose: Copies the finished website from folder 6 into this folder, which is what the public site runs from. Folder 6 is for building and trying things, nothing there reaches the public site until this is run and pushed.
#Notes: Never copies over the live snowfall accuracy array. Built with Claude Code

#===== HOW TO RUN =====
#   python3 6-Website-Integration/Front-End/src/build.py       only if the front end changed
#   python3 7-Live-Hosting/CopyFromWebsiteIntegration.py
#Then commit and push, and GitHub publishes it. The files listed below are copies: change them in folder 6, not here

#Necessary libraries
import os
import re
import shutil
import filecmp

#===== DEFINE FILE PATHS =====
liveDirectory = os.path.dirname(os.path.abspath(__file__))
websiteDirectory = os.path.join(os.path.dirname(liveDirectory), "6-Website-Integration")
copiedFiles = [
    "Front-End/summit-stake.html",
    "Integration/RunSummitStake.py",           #For its forecast state and activeModelFile, the public site has no server of its own
    "Integration/LiveForecastPipeline.py",
    "Integration/SnowfallAccuracy.py",
    "Integration/SnowNetworkDefinition.py",
]

#===== COPY ONE FILE =====
def copyFile(name):
    source, destination = os.path.join(websiteDirectory, name), os.path.join(liveDirectory, name)
    if os.path.isfile(destination) and filecmp.cmp(source, destination, shallow=False):
        print(f'  same     {name}')
        return
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    print(f'  {"updated" if os.path.isfile(destination) else "new    "}  {name}')
    shutil.copy2(source, destination)

#===== THE MODEL FOLDER 6 IS SET TO RUN =====
def activeModel():
    with open(os.path.join(websiteDirectory, "Integration", "RunSummitStake.py"), encoding='utf-8') as serverFile:
        return re.search(r'^activeModelFile = "(snowNetwork\((.+)\)\.pt)"', serverFile.read(), re.MULTILINE).groups()

#===== THE LIVE RECORD =====
#GitHub adds to this folder's array every night, so it is only ever copied in when there is none yet for this model
def startRecord(modelLabel):
    names = [f'Integration/Rolling-Predictions/{name}' for name in (f'snowfallAccuracy({modelLabel}).npy', f'latestOutlook({modelLabel}).json')]
    if os.path.isfile(os.path.join(liveDirectory, names[0])):
        print(f'  kept     {names[0]}, the live record')
        return
    for name in names:
        if os.path.isfile(os.path.join(websiteDirectory, name)):
            copyFile(name)

#===== WIRING EVERYTHING TOGETHER =====
def main():
    sources = os.path.join(websiteDirectory, "Front-End", "src")
    newestSource = max(os.path.getmtime(os.path.join(root, name)) for root, _, names in os.walk(sources) for name in names)
    if newestSource > os.path.getmtime(os.path.join(websiteDirectory, copiedFiles[0])):
        raise SystemExit('Front-End/src has changes that are not built yet, run python3 6-Website-Integration/Front-End/src/build.py first')
    modelFile, modelLabel = activeModel()
    for name in copiedFiles + [f'Integration/Model-Checkpoints/{modelFile}']:
        copyFile(name)
    startRecord(modelLabel)

if __name__ == '__main__':
    main()
