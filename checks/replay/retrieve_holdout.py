"""Fetch APXMIDP, AGPT and ERA5 observations using only the standard library.

Run python retrieve_holdout.py PATH_TO_SITES_CSV from an empty data folder.
The output is a UTC half-hour index with all missing observations retained,
plus one JSON per year per selected point (hourly UTC). In an analysis use
only half-hours with positive volume, keeping negative prices.

Contains BMRS data © Elexon Limited copyright and database right 2026.
ERA5 from the Copernicus Climate Change Service via Open-Meteo.
https://bmrs.elexon.co.uk/market-index-prices
https://bmrs.elexon.co.uk/actual-aggregated-generation-per-type
https://open-meteo.com/en/docs/historical-weather-api
"""
import csv
import datetime as dt
import json
from pathlib import Path
import sys
import time
import urllib.request


def download(url):
    for delay in (3,10,30,60):
        try:
            with urllib.request.urlopen(url, timeout=90) as stream:
                return json.load(stream)
        except (OSError, ValueError):
            if delay == 60:
                raise
            time.sleep(delay)


def elexon(year, dataset):
    if dataset == 'mid':
        prefix = 'elexon'
        endpoint = 'balancing/pricing/market-index'
        columns = ['utc','price_gbp_mwh','volume_mwh']
    elif dataset == 'agpt':
        prefix = 'wind'
        endpoint = 'generation/actual/per-type'
        columns = ['utc','onshore_mw','offshore_mw']
    else:
        raise ValueError(dataset)
    file = Path(f'{prefix}_{year}.csv')
    if file.exists():
        return
    start = dt.date(year,1,1)
    stop = dt.date(year+1,1,1)
    seen = {}
    while start < stop:
        end = min(start+dt.timedelta(days=7), stop)
        data = download(f'https://data.elexon.co.uk/bmrs/api/v1/{endpoint}'
                        f'?from={start}T00:00Z&to={end}T00:00Z')
        for row in data['data']:
            key = row['startTime']
            if not str(start) <= key[:10] < str(end):
                continue
            if dataset == 'mid':
                if row['dataProvider'] != 'APXMIDP':
                    continue
                value = (row['price'],row['volume'])
            else:
                wind = {x['psrType']:x['quantity'] for x in row['data'] if x['psrType'].startswith('Wind')}
                value = (wind.get('Wind Onshore'),wind.get('Wind Offshore'))
            if key in seen and seen[key] != value:
                raise ValueError('Contradictory observations at '+key)
            seen[key] = value
        start = end
    with file.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        t = dt.datetime(year,1,1)
        while t.year==year:
            key = t.strftime('%Y-%m-%dT%H:%M:%SZ')
            writer.writerow([key,*seen.get(key,(None,None))])
            t += dt.timedelta(minutes=30)


def weather(site,year):
    filename = Path(f"era5_{year}_{site['site']}.json")
    if filename.exists():
        return
    data = download('https://archive-api.open-meteo.com/v1/archive'
                    f"?latitude={site['lat']}&longitude={site['lon']}"
                    f'&start_date={year}-01-01&end_date={year}-12-31'
                    '&hourly=wind_speed_100m,wind_direction_100m&wind_speed_unit=ms&models=era5&timezone=UTC')
    start = dt.datetime(year,1,1)
    n = (dt.datetime(year+1,1,1)-start).days*24
    assert data['hourly_units']['wind_speed_100m'] == 'm/s'
    assert data['hourly']['time'] == [(start+dt.timedelta(hours=h)).isoformat(timespec='minutes') for h in range(n)]
    assert all(len(column)==n and None not in column for column in data['hourly'].values())
    filename.write_text(json.dumps(data),encoding='utf8')


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8-sig') as f:
        points = list(csv.DictReader(f))
    assert [row['site'] for row in points] == [f'N{k:02}' for k in range(1,21)]
    for year in (2023,2024):
        elexon(year, 'mid')
        elexon(year, 'agpt')
        for point in points:
            weather(point,year)
