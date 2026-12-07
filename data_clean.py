import pandas as pd

df = pd.read_parquet('fhvhv_tripdata_2026-01.parquet')              #convert .parquet into Pandas dataframe
cols = df.columns.tolist()

df = df[['hvfhs_license_num','request_datetime','pickup_datetime','PULocationID','DOLocationID','trip_miles','trip_time','base_passenger_fare']]
date_cols = ['request_datetime','pickup_datetime']
df[date_cols] = df[date_cols].apply(pd.to_datetime)                 #convert data's dates to Pandas datetime format so it's easier to work with

target_day = pd.to_datetime('2026-01-15')                           #set target day to filter data for
filtered_df = df[                                                   #consolidate all data belonging to the target day into a filtered dataframe
    df[date_cols].apply(lambda col: col.dt.normalize()).eq(target_day).all(axis=1)
]

filtered_df = filtered_df[filtered_df['hvfhs_license_num'] == "HV0003"]         #further filter data for Uber rides only
filtered_df = filtered_df[                                                      #filter out any rides that start/end at the airport (zone 1) or in unknown zones (zones beyond 263)
    filtered_df['PULocationID'].between(2, 263) & 
    filtered_df['DOLocationID'].between(2, 263)
]

filtered_df = filtered_df.sort_values('request_datetime').reset_index(drop=True)    #reset the indices of the filtered dataframe to start at 0 (it used to start at a large number corresponding to the original whole month's data)

print(filtered_df)

#filtered_df.to_parquet("filtered_TLC")