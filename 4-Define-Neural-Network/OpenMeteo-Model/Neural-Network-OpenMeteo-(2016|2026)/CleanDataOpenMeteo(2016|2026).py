
import numpy as np
import math

valuesOver = 0
for data in range(1): #Check through a single set of training-testing pairs
    trainingDataTemp = np.load("../Training-Testing-Data-OpenMeteo/trainingWeatherOpenMeteo(2016|2025).npy", allow_pickle=True)
    testingDataTemp = np.load("../Training-Testing-Data-OpenMeteo/testingWeatherOpenMeteo(2025|2027).npy", allow_pickle=True)
    #Check through each value of to remove index 58 and 57 if the length is the old 60 metric version, then resave
    for dayIndex in range(len(trainingDataTemp)):
        for metric in range(len(trainingDataTemp[dayIndex])):
            v = trainingDataTemp[dayIndex][metric]
            if v is None or (isinstance(v, float) and math.isnan(v)):
                trainingDataTemp[dayIndex][metric] = 0
        if(len(trainingDataTemp[dayIndex])==60):
            trainingDataTemp[dayIndex] = np.delete(trainingDataTemp[dayIndex], [57,58])
            valuesOver+=1
            print(f"{trainingDataTemp[dayIndex][0]}")
    for dayIndex in range(len(testingDataTemp)):
        for metric in range(len(testingDataTemp[dayIndex])):
            v = testingDataTemp[dayIndex][metric]
            if v is None or (isinstance(v, float) and math.isnan(v)):
                testingDataTemp[dayIndex][metric] = 0
        if(len(testingDataTemp[dayIndex])==60):
            testingDataTemp[dayIndex] = np.delete(testingDataTemp[dayIndex], [57,58])
            valuesOver+=1
            print(f"{testingDataTemp[dayIndex][0]}")

print(f"\n Values At 60: {valuesOver} \n")


np.save("../Training-Testing-Data-OpenMeteo/cleanTrainingWeatherOpenMeteo(2016|2024).npy", trainingDataTemp, allow_pickle=True)
np.save("../Training-Testing-Data-OpenMeteo/cleanTestingWeatherOpenMeteo(2025|2026).npy", testingDataTemp, allow_pickle=True)
