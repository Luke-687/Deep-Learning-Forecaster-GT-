#Collect the indiviudal numpy arrays pulled from the Open Meteo forecast archive from 2016 to 2026 and organize into single arrays to be read in neural network training
#Data from 2025 and 2026 serves as the set of testing cases, model trained on the nine years prior to predict the snow of those two
#Mirrors OrganizeAllData.py line for line, the only change is the source folder and the Open Meteo label on every file name
import numpy as np
import os
import argparse

#Anchor every path to this file so the script works from any working directory and survives folder moves
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
NETWORK_ROOT = os.path.dirname(THIS_DIR)
PROJECT_DIR = os.path.dirname(os.path.dirname(NETWORK_ROOT))
YEARLY_WEATHER_DIR = os.path.join(PROJECT_DIR, '3-Define-Data-Pipeline', 'OpenMeteo-Model', 'Yearly-Weather-Storage-OpenMeteo')
COMBINED_DATA_DIR = os.path.join(NETWORK_ROOT, 'Training-Testing-Data-OpenMeteo')

def main():
    inputs = buildingParser().parse_args()

    #Range of years to pull training data from
    yearStart = inputs.train_year_start
    yearEnd = inputs.train_year_end
    #Rage of years to pull testing data from
    yearStartTest = inputs.test_year_start
    yearEndTest = inputs.test_year_end

    #Loop through the year level numpy arrays of training and testing weather data to form completed numpy arrays
    allTrainingWeatherData = np.array([], dtype=object)
    for i in range(yearEnd-yearStart):
        year = yearStart+i
        tempWeatherArray = np.load(os.path.join(YEARLY_WEATHER_DIR, f'mtWashingtonOpenMeteoWeather{year}.npy'), allow_pickle=True)
        allTrainingWeatherData = np.concatenate((allTrainingWeatherData, tempWeatherArray))
    allTestingWeatherData = np.array([], dtype=object)
    for j in range(yearEndTest-yearStartTest):
        year = yearStartTest+j
        tempWeatherArray = np.load(os.path.join(YEARLY_WEATHER_DIR, f'mtWashingtonOpenMeteoWeather{year}.npy'), allow_pickle=True)
        allTestingWeatherData = np.concatenate((allTestingWeatherData, tempWeatherArray))

    return allTrainingWeatherData, allTestingWeatherData, yearStart, yearEnd, yearStartTest, yearEndTest

def buildingParser():
    parser = argparse.ArgumentParser(description='Takes input of year data will be accessed from for Open Meteo archive and GHCND API calls')
    parser.add_argument('--train_year_start', type=int, default=2016)
    parser.add_argument('--train_year_end', type=int, default=2025)
    parser.add_argument('--test_year_start', type=int, default=2025)
    parser.add_argument('--test_year_end', type=int, default=2027)
    return parser

#All weather from the forecast archive organized now into a single array, store for training
if __name__ == '__main__':
    trainingData, testingData, trainYearS, trainYearE, testYearS, testYearE = main()
    AllTrainingTestingData = COMBINED_DATA_DIR
    os.makedirs(AllTrainingTestingData, exist_ok=True)
    np.save(os.path.join(AllTrainingTestingData, f'trainingWeatherOpenMeteo({trainYearS}|{trainYearE}).npy'), trainingData, allow_pickle=True)
    np.save(os.path.join(AllTrainingTestingData, f'testingWeatherOpenMeteo({testYearS}|{testYearE}).npy'), testingData, allow_pickle=True)
