#Creator: Luke O'Callaghan
#Date: 9/1/26
#Notes: Full data pipeline including CDS API and NOAA GHCND calls with formated numpy sample vector storage
#Last Edited: 9/1/26

#Necessary libraries
import cdsapi
import xarray as xr
import numpy as np
import argparse
import requests
import time
import os
import zipfile
import tempfile
from dotenv import load_dotenv
from datetime import date

#CDS API - Pressure and Surface Level Data - 60/62 Input Metrics
weatherClient = cdsapi.Client()

#All CDS-retrieved NetCDF files are stored here instead of the working directory
NCDF_DIR = 'CDS-NCDF-Storage'
os.makedirs(NCDF_DIR, exist_ok=True)

#NOAA GHCND API - Load token from .env instead of hardcoding it in source
load_dotenv()
NOAA_TOKEN = os.environ['NOAA_TOKEN']

#Loop through an inputted year, accessing all months and a key of days in that month
def monthDays(monthIndex, year):
    if((monthIndex == 1) or (monthIndex == 3) or (monthIndex == 5) or (monthIndex == 7) or (monthIndex == 8) or (monthIndex == 10) or (monthIndex == 12)):
        return 31
    elif((monthIndex == 4) or (monthIndex == 6) or (monthIndex == 9) or (monthIndex == 11)):
        return 30
    elif((monthIndex == 2)): #Leap year logic
        if((year%4==0 and not year%100==0) or (year%400==0)):
            return 29
        else:
            return 28
    else:
        return 30

#ERA5 time-series has no TCWV, so it is rebuilt from specific humidity (q) on all 13 pressure levels
#TCWV = (1/g) x integral of q dp, from the top level (50 hPa) down to the ground. Matched real ERA5 TCWV at r = 0.997 for 1999
def columnWaterVapour(specificHumidity, surfacePressure):
    gravity = 9.80665 #m/s^2
    specificHumidity = specificHumidity.sel(valid_time=surfacePressure.valid_time) #Fails loudly if the two requests returned different timestamps
    specificHumidity = specificHumidity.sortby('pressureLevel').transpose('valid_time', 'pressureLevel') #Top of the atmosphere first (50 hPa -> 1000 hPa)
    levelPressure = specificHumidity.pressureLevel.values*100 #hPa to Pa
    q = specificHumidity.values #(time, level) in kg/kg
    ps = surfacePressure.values #(time,) in Pa
    aboveGround = levelPressure[None, :] < ps[:, None] #Levels under the ground (often 1000 hPa) hold extrapolated values, so they are left out
    layerWater = 0.5*(q[:, :-1]+q[:, 1:])*np.diff(levelPressure) #Trapezoid between each pair of neighbouring levels
    column = np.sum(layerWater*aboveGround[:, 1:], axis=1) #Only layers whose lower level is above the ground
    lowestLevel = aboveGround.sum(axis=1)-1 #Index of the lowest level still above the ground
    column += q[np.arange(len(q)), lowestLevel]*(ps-levelPressure[lowestLevel]) #Hold that level's humidity down to the surface
    return xr.DataArray(column/gravity, coords={'valid_time': specificHumidity.valid_time}, dims='valid_time') #kg/m^2, same units as ERA5 TCWV

#Monthly NetCDF storage paths, same names and folder as before
def monthlyNetCDFPaths(yearOI):
    monthlyLevelPaths = {month: os.path.join(NCDF_DIR, f'era5_pl_{yearOI}_{month}.nc') for month in range(1,13)}
    monthlySurfacePaths = {month: os.path.join(NCDF_DIR, f'era5_sl_{yearOI}_{month}.nc') for month in range(1,13)}
    return monthlyLevelPaths, monthlySurfacePaths

#Pull every missing year with 2 CDS requests instead of 24 monthly gridded requests per year, then split it into the monthly NetCDF files
#Every gridded request waits hours in the CDS queue, while the time-series datasets return years of data at one point in seconds
#Time-series cost does not grow with the date range (1 year and 75 years both cost 78/3280 and 6/760), so one request covers all years
def requestCDSYears(yearsInBlock, lat, long):
    sixHourly = [0, 6, 12, 18] #The four daily timestamps the input vector is built from
    blockDates = f'{yearsInBlock[0]}-01-01/{yearsInBlock[-1]}-12-31' #Any already-stored year inside this range is downloaded but not rewritten
    with tempfile.TemporaryDirectory() as blockDownloadDir: #Multi-year downloads only live here until they are split into months
        #PRESSURE LEVEL TIME-SERIES REQUEST - Point extraction, same grid cell (44.25, -71.25) the gridded files resolved to
        startTime = time.time()
        pressureRequest = {
            'variable': ['temperature', 'relative_humidity', 'specific_humidity', 'geopotential', 'u_component_of_wind', 'v_component_of_wind'],
            'location': {'latitude': lat, 'longitude': long},
            'date': [blockDates],
            'data_format': 'netcdf',
        }
        levelsPath = os.path.join(blockDownloadDir, 'levels.nc')
        weatherClient.retrieve('reanalysis-era5-pressure-levels-timeseries', pressureRequest, levelsPath)
        print(f"-----Pressure Level Time-Series Request Done | Time: {(time.time()-startTime)/60:.2f} Minutes-----")
        #SURFACE TIME-SERIES REQUEST - Surface metrics plus surface pressure, which is only used to calculate TCWV
        startTime = time.time()
        surfaceRequest = {
            'variable': ['2m_temperature', '2m_dewpoint_temperature', 'mean_sea_level_pressure', '10m_u_component_of_wind', '10m_v_component_of_wind', 'surface_pressure'],
            'location': {'latitude': lat, 'longitude': long},
            'date': [blockDates],
            'data_format': 'netcdf',
        }
        surfaceZipPath = os.path.join(blockDownloadDir, 'surface.zip')
        weatherClient.retrieve('reanalysis-era5-single-levels-timeseries', surfaceRequest, surfaceZipPath)
        with zipfile.ZipFile(surfaceZipPath) as surfaceZip: #Single level time-series arrive as a zip of NetCDF files
            surfaceZip.extractall(blockDownloadDir)
            surfaceFiles = [os.path.join(blockDownloadDir, name) for name in surfaceZip.namelist()]
        print(f"-----Surface Time-Series Request Done | Time: {(time.time()-startTime)/60:.2f} Minutes-----")
        # **** MATCH THE LAYOUT OF THE GRIDDED MONTHLY FILES ****
        #Both time-series cut to 00/06/12/18 (pressure levels already arrive 6-hourly, surface arrives hourly)
        dsLevelsBlock = xr.load_dataset(levelsPath)
        dsLevelsBlock = dsLevelsBlock.isel(valid_time=dsLevelsBlock.valid_time.dt.hour.isin(sixHourly))
        dsSurfaceBlock = xr.merge([xr.load_dataset(path) for path in surfaceFiles], compat='no_conflicts')
        dsSurfaceBlock = dsSurfaceBlock.isel(valid_time=dsSurfaceBlock.valid_time.dt.hour.isin(sixHourly))
        #TCWV is calculated from all 13 levels, so it has to happen before the levels are cut down to 500/700/850
        dsSurfaceBlock['tcwv'] = columnWaterVapour(dsLevelsBlock.q, dsSurfaceBlock.sp)
        dsSurfaceBlock = dsSurfaceBlock.drop_vars('sp') #Monthly surface files keep the same 6 variables as before
        #Pressure levels: keep 500/700/850 and use the gridded dimension name
        dsLevelsBlock = dsLevelsBlock.rename({'pressureLevel': 'pressure_level'}).sel(pressure_level=[500, 700, 850])
        #Restore the single-cell latitude/longitude dimensions so the .sel(..., method='nearest') reads below still work
        dsLevelsBlock = dsLevelsBlock.expand_dims(['latitude', 'longitude']).transpose('valid_time', 'pressure_level', 'latitude', 'longitude')
        dsSurfaceBlock = dsSurfaceBlock.expand_dims(['latitude', 'longitude']).transpose('valid_time', 'latitude', 'longitude')
    # **** SPLIT INTO MONTHLY NETCDF STORAGE ****
    for year in yearsInBlock:
        monthlyLevelPaths, monthlySurfacePaths = monthlyNetCDFPaths(year)
        for month in range(1,13):
            for dsBlock, monthlyPaths in ((dsLevelsBlock, monthlyLevelPaths), (dsSurfaceBlock, monthlySurfacePaths)):
                dsMonth = dsBlock.isel(valid_time=(dsBlock.valid_time.dt.year == year) & (dsBlock.valid_time.dt.month == month))
                if(dsMonth.sizes['valid_time'] != 4*monthDays(month, year)): #Every day of the month needs all four timestamps
                    raise RuntimeError(f"{year} Month {month} has {dsMonth.sizes['valid_time']}/{4*monthDays(month, year)} timestamps - CDS returned incomplete data")
                dsMonth.drop_encoding().to_netcdf(monthlyPaths[month]) #Network Common Data Form (Binary)

def main():
    #ACCESS PARSER INPUTS
    inputs = buildingParser().parse_args()
    yearOI = inputs.year_of_interest
    yearEnd = inputs.year_end if inputs.year_end is not None else yearOI #Single year unless an end year is given
    yearsOI = list(range(yearOI, yearEnd+1))
    #NECESSARY CONTEXT AND SPECIFICATIONS
    washingtonLat, washingtonLong = 44.2705, -71.30325

    # **** CDS API CALLS ****
    print("\n")
    print(f"------{yearOI}-{yearEnd} CDS API Calls Started------")
    cdsStartTime = time.time() #Wall clock time, perf_counter stops while the Mac sleeps during long queue waits
    #Only request years that do not already have all 24 monthly NetCDF files stored
    yearsToRequest = []
    for year in yearsOI:
        monthlyLevelPaths, monthlySurfacePaths = monthlyNetCDFPaths(year)
        if all(os.path.exists(path) for path in list(monthlyLevelPaths.values()) + list(monthlySurfacePaths.values())):
            print(f"-----All 24 {year} Monthly NetCDF Files Already Stored | Skipping CDS Requests-----")
        else:
            yearsToRequest.append(year)
    #All missing years go in one pair of requests
    if yearsToRequest:
        print(f"-----Requesting {yearsToRequest[0]}-{yearsToRequest[-1]} ({len(yearsToRequest)} Years)-----")
        requestCDSYears(yearsToRequest, washingtonLat, washingtonLong)
    print(f"------{yearOI}-{yearEnd} CDS API Calls Finished | Time: {(time.time()-cdsStartTime)/60:.2f} Minutes------")

    # **** BUILD, CHECK AND SAVE EACH YEAR ****
    for year in yearsOI:
        fullYearOfData = buildYearOfData(year, washingtonLat, washingtonLong)
        saveYearOfData(fullYearOfData, year)

#Read one year of monthly NetCDF files into daily vectors and add GHCND snowfall
def buildYearOfData(yearOI, washingtonLat, washingtonLong):
    #Define presure specifications to direct the data selection loop to only search for instances of certain variables at certain specified levels
    levelsSpec = [('t', 850, 'T_850'), ('t', 700, 'T_700'), ('t', 500, 'T_500'),('r', 700, 'RH_700'), ('q', 700, 'Q_700'), ('z', 500, 'Z_500'), ('u', 850, 'U_850'), ('v', 850, 'V_850'),]
    #Define surface specifications such that data can be tagged during these early stage tests, this will not be necessary in the future
    surfaceSpec = [('t2m', 'T_2m'), ('d2m', 'Td_2m'), ('msl', 'MSLP'),('u10', 'U_10'), ('v10', 'V_10'), ('tcwv', 'TCWV'),]
    monthlyLevelPaths, monthlySurfacePaths = monthlyNetCDFPaths(yearOI)
    #ACCESS DATA FROM EACH MONTH, COMBINE FOR YEARLY DATA
    fullYearOfData = np.array([], dtype=object)
    for month in range(1,13): #Selects for only one month, temp code that will be switched for full year of months (1,13)
        fullMonthOfData = [] #Clear previous daily weather metric and ouput vectors for a month
        # **** READ AND RECORD CDS DATA ****
        dsLevels = xr.open_dataset(monthlyLevelPaths[month])
        dsSurface = xr.open_dataset(monthlySurfacePaths[month])
        #SIMPLIFY TO COLUMN CONTAINING MT.WASHINGTON SUMMIT
        dsWashLevels = dsLevels.sel(latitude = washingtonLat, longitude = washingtonLong, method='nearest')
        dsWashSurface = dsSurface.sel(latitude = washingtonLat, longitude = washingtonLong, method='nearest')
        #APPEND ALL DAILY DATA FOR MONTH
        for day, dsDayLevels in dsWashLevels.groupby(dsWashLevels.valid_time.dt.date):
            dsDaySurface = dsWashSurface.sel(valid_time=dsDayLevels.valid_time)
            #Empty array for each new day
            dailyData = [day]
            #dsDayLevels and dsDaySurface hold all important values for a single day data set
            for timestamp in dsDayLevels.valid_time.values:
                for var, lvl, tag in levelsSpec:
                    fullTagLevels = f'{tag}_t{list(dsDayLevels.valid_time.values).index(timestamp)}'
                    value = float((dsDayLevels[var].sel(pressure_level=lvl, valid_time=timestamp)).values)
                    dailyData.append(value)
                for var, tag in surfaceSpec:
                    fullTagSurface = f'{tag}_t{list(dsDayLevels.valid_time.values).index(timestamp)}'
                    value = float((dsDaySurface[var].sel(valid_time=timestamp)).values)
                    dailyData.append(value)
            fullMonthOfData.append(dailyData)
        #COMBINE SINGLE MONTH CDS DATA WITH FULL YEAR CDS DATA
        monthArray = np.empty(len(fullMonthOfData), dtype=object)
        monthArray[:] = fullMonthOfData
        fullYearOfData = np.concatenate((fullYearOfData, monthArray))

    # **** ACCESS FULL YEAR GHCND DATA ****
    fullDataGHCND= [] #Will eventually feed into the fullYearOfData numpy array
    offset = 1
    print(f"------{yearOI} GHCND Call Started------")
    while True:
        for attemptedCall in range(7): #Attempt to call 5 times
            time.sleep(1)
            resp = requests.get(
                'https://www.ncei.noaa.gov/cdo-web/api/v2/data',
                headers={'token': NOAA_TOKEN},
                    params={
                    'datasetid': 'GHCND',
                    'stationid': 'GHCND:USW00014755',
                    'datatypeid': ['SNOW'],
                    'startdate': f'{yearOI}-01-01',
                    'enddate': f'{yearOI}-12-31', #Access for the single month of data
                    'units': 'metric',
                    'limit': 1000,
                    'offset': offset,
                },
            )
            if(resp.status_code == 429):
                time.sleep(2**attemptedCall) #Scale up the amount of delay if the call continues to fail
                continue
            break
        if(resp.status_code == 429):
            print("GHCND API Calls Failed - Try Again At Another Time")
            print(f"Results From CDS Calls Saved To: mtWashingtonAllWeather{yearOI}.npy")
            return fullYearOfData
        resp.raise_for_status()
        responsePayload = resp.json()
        results = responsePayload.get('results', [])
        if not results:
            break
        fullDataGHCND.extend(results)
        if len(results)<1000:
            break #Final break when fullDataGHCND is entirely filled with essential weather metric and resulting snow data
        offset+=1000
    print(f"------{yearOI} GHCND Call Finished------")
    # **** PARSE AND GROUP GHCND DATA ****
    byDateGHCND = {} #Formated into [date, [tmin, val], [tmax,val], [snow,val]] for each date
    for dataRow in fullDataGHCND: #dataRow has the 3 data points grouped into date
        day = date.fromisoformat(dataRow['date'][:10])
        datatype = dataRow['datatype']
        value = dataRow['value']
        if datatype in ('SNOW'):
            byDateGHCND.setdefault(day,[]).append((datatype, value)) #Tag each data point

    # ***** COMBINE GHCND DATA WITH FULL YEAR CDS DATA ****
    #Loop through every day in the year and check
    dateToIndex = {row[0]: i for i, row in enumerate(fullYearOfData)}
    for day, index in dateToIndex.items():
        #Fix data formating in each daily byDateGHCND
        dayDataDictionary = dict(byDateGHCND.get(day, []))
        dataToAppendGHCND = (dayDataDictionary.get('SNOW'))
        fullYearOfData[index].append(dataToAppendGHCND) #Appends the data from GHCND into the full yearly data logs
    # **** RETURN FINAL DATA RESULTS ****
    return fullYearOfData

#Check and save one year as soon as it is built, so a failure in a later year does not lose earlier ones
def saveYearOfData(results, year):
    if(len(results[0][1:])==57): #If the correct amount of data collected
        print(f"-----{year} Data Collected Successfully-----")
    else:
        print(f"-----Length Of Input Vector Incorrect | Length Is {len(results[0][1:])}/57-----")
    SAVED_WEATHER_DATA_DIR = 'Yearly-Weather-Storage'
    os.makedirs(SAVED_WEATHER_DATA_DIR, exist_ok=True)
    np.save(os.path.join(SAVED_WEATHER_DATA_DIR, f'mtWashingtonAllWeather{year}.npy'), results, allow_pickle=True)

def buildingParser():
    parser = argparse.ArgumentParser(description='Takes input of year(s) data will be accessed from for CDS and GHCND API calls')
    parser.add_argument('--year_of_interest', type=int, default=1950)
    parser.add_argument('--year_end', type=int, default=None, help='Last year to pull, inclusive (e.g. --year_of_interest 1980 --year_end 1999). Leave out to pull one year')
    return parser

if __name__ == '__main__':
    main()