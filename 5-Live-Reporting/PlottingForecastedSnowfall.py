#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 11/20/26
#Purpose: Actively call to rolling snow predictions stored locally as a numpy array, accumulating the most up to date snowfall predictions for all dates requesting in the most recent call while maintaining history from prior prediction calls. This script leverages pyplot to save barchart figures.
#Notes: Bar charts generated to show the predicted actual snow calculation rather than amount if snowing. Figures saved in Generated Figures folder, outside GitHub repo and locally on creators device.

import matplotlib.pyplot as plt
import numpy as np
import os
import argparse
from datetime import date

thisDirectory = os.path.dirname(os.path.abspath(__file__))
rollingDirectory = os.path.join(thisDirectory, "Rolling-Predictions")
figureDirectory = os.path.join(os.path.dirname(os.path.dirname(thisDirectory)), "Generated-Figures", "Plotted-Neural-Network-Snow-Prediction")

#===== LOAD ROLLING NUMPY ARRAY OF PREDICTIONS =====
def loadPredictions(inputs):
    numpyFilePath = os.path.join(rollingDirectory, f"rollingForecast({inputs.model_specifications}).npy")
    predictions = np.load(numpyFilePath, allow_pickle= True)
    return predictions

#===== SELECT FOR FUTURE DATES WHERE FORECAST MATTERS =====
def sortUpcoming(predictions):
    dateMask = predictions[:, 0] >= date.today()
    if(True in dateMask):
        return predictions[dateMask]
    else:
        raise ValueError("There are no dates forecasted today or in the future. Run LivePredictionsFromForecaster.py to produce the next 14 days of snow forecasts.")      

#===== MODEL SELECTION BASED ON STANDARDIZED ARCHITECTURE AND TRAINING QUALIFIERS =====
def buildParser():
    parser = argparse.ArgumentParser(description = "Provide model specifications to load correct numpy array")
    parser.add_argument("--model_specifications", type = str, default = "128x64-d20-f38-v3")
    return parser

#===== RUN DATA ACCESS AND BUILD FIGURE =====
def main():
    inputs = buildParser().parse_args()
    allPredictions = loadPredictions(inputs)
    upcomingPredictions = sortUpcoming(allPredictions)

    forecastDates = [row[0] for row in upcomingPredictions]
    expectedSnow = [float(row[2]) for row in upcomingPredictions]
    snowChance = [float(row[1]) for row in upcomingPredictions]
    dayLabels = [forecastDate.strftime('%m/%d') for forecastDate in forecastDates]

    figure, axes = plt.subplots(figsize=(max(6, 0.9 * len(upcomingPredictions)), 5))
    bars = axes.bar(dayLabels, expectedSnow, color='tab:blue')

    #Label each bar with its millimetre total and how confident the network is in it
    for bar, snowTotal, chance in zip(bars, expectedSnow, snowChance):
        axes.annotate(f'{snowTotal:.1f} mm\n{chance:.0%}',
                      xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                      xytext=(0, 4), textcoords='offset points',
                      ha='center', va='bottom', fontsize=8)

    axes.set_title(f'Snow Projection, Mt Washington Summit\n{forecastDates[0]} to {forecastDates[-1]}')
    axes.set_xlabel('Forecast day')
    axes.set_ylabel('Expected snowfall (mm)')
    #Headroom so the annotations above the tallest bar are not clipped
    axes.set_ylim(0, max(max(expectedSnow) * 1.25, 1.0))
    axes.grid(axis='y', alpha=0.3)
    axes.set_axisbelow(True)

    #Name the file from the dates actually plotted rather than a hardcoded window
    figureName = f'forecastPlot({inputs.model_specifications})({forecastDates[0]:%m_%d_%y}|{forecastDates[-1]:%m_%d_%y}).png'
    figurePath = os.path.join(figureDirectory, figureName)
    figure.savefig(figurePath, dpi=300, bbox_inches='tight')
    plt.close(figure)
    return upcomingPredictions

if __name__ == "__main__":
    upcomingPredictions = main()
    #Print precise values for days plotted:
    print("\n")
    for day in upcomingPredictions:
         predDate = str(day[0])
         predProb = day[1]
         predAmount = day[2]
         predExpected = day[3]
         print(f"Day: {predDate} | Expected Amount: {predAmount} mm\n")
