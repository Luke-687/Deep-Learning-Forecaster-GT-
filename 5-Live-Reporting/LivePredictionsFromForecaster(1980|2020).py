#===== PROJECT OVERVIEW =====
#Created: Luke O'Callaghan, 11/20/26
#Purpose: Neural network built to optimize around collected weather metric and snowfall data from 1980 to 2020
#Notes: Deep Learning NN built using PyTorch and trained with 40 years of weather data with mixed sources from CDS for levels, CDS and NOAA for surface, and NOAA for historic snowfall
#Model Parameters: PyTorch | 58 Metric Weather Vector Input | 3 Snowfall Measure and Variability Output | 2 Hidden Layers | Softmax Node Acivation | LSME Post Train Test | Estimated 60 KB File