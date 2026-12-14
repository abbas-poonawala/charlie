import os, requests, pandas as pd

BASE='https://api.n2yo.com/rest/v1/satellite'

def fetch_positions(norad_id, seconds=300, observer_lat=19.0760, observer_lng=72.8777, observer_alt=14):
    key=os.getenv('N2YO_API_KEY','').strip()
    if not key:
        raise RuntimeError('N2YO_API_KEY is not configured')
    url=f'{BASE}/positions/{int(norad_id)}/{observer_lat}/{observer_lng}/{observer_alt}/{min(int(seconds),300)}/&apiKey={key}'
    r=requests.get(url,timeout=15); r.raise_for_status(); data=r.json()
    if 'positions' not in data: raise RuntimeError(data.get('error','N2YO returned no positions'))
    rows=data['positions']
    return pd.DataFrame({
      'time':pd.to_datetime([x['timestamp'] for x in rows],unit='s',utc=True),
      'latitude':[x['satlatitude'] for x in rows], 'longitude':[x['satlongitude'] for x in rows],
      'altitude_km':[x['sataltitude'] for x in rows], 'source':['N2YO API']*len(rows)
    }), data.get('info',{})
