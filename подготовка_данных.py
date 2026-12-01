import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def prepare(archive):
    with ZipFile(archive) as source:
        raw = pd.read_csv(source.open('building-permits.csv'), low_memory=False)

    permits = raw.loc[
        raw['PermitClass'].eq('Single Family/Duplex')
        & raw['PermitTypeMapped'].eq('Building')
        & raw['PermitTypeDesc'].eq('New')
        & raw['HousingUnitsAdded'].eq(1)
    ].copy()
    descriptions = permits['Description'].fillna('').str.lower()
    single_family = descriptions.str.contains(
        r'\b(?:(?:single|one)[ -]+family|sfr|sfd)\b', regex=True
    )
    other_housing = descriptions.str.contains(
        r'\b(?:duplex|town[ -]?(?:house|home)s?|row[ -]?(?:house|home)s?'
        r'|(?:a|d)?adu|accessory dwelling)\b', regex=True
    )
    permits = permits.loc[
        single_family & ~other_housing & permits['IssuedDate'].notna()
        & permits['StatusCurrent'].isin(['Completed', 'Issued'])
    ].copy()
    permits['year'] = pd.to_datetime(permits['AppliedDate'], errors='coerce').dt.year
    permits = permits.loc[permits['year'].between(2005, 2017)].copy()

    stats = {'kaggle_rows': len(raw), 'matched_permits': len(permits)}
    stats['duplicate_permits'] = int(permits['PermitNum'].duplicated().sum())
    permits = permits.drop_duplicates('PermitNum')
    stats['missing_cost'] = int(permits['EstProjectCost'].isna().sum())
    stats['at_most_one_dollar'] = int(permits['EstProjectCost'].le(1).sum())
    permits = permits.loc[permits['EstProjectCost'].gt(1)].copy()
    stats['missing_coordinates'] = int(permits[['Latitude', 'Longitude']].isna().any(axis=1).sum())
    permits = permits.dropna(subset=['Latitude', 'Longitude'])
    permits['attached_garage_mentioned'] = permits['Description'].str.contains(
        r'\battached[ -]+garage\b', regex=True, case=False
    ).astype(int)
    permits['latitude'] = permits['Latitude'].round(2)
    permits['longitude'] = permits['Longitude'].round(2)
    permits['year'] = permits['year'].astype(int)
    result = permits.rename(columns={'EstProjectCost': 'cost_usd'})[
        ['year', 'latitude', 'longitude', 'attached_garage_mentioned', 'cost_usd']
    ]
    stats['ready_permits'] = len(result)
    stats['garage_mentions'] = int(result['attached_garage_mentioned'].sum())
    stats['min_median_max_usd'] = [float(result.cost_usd.min()), float(result.cost_usd.median()),
                                float(result.cost_usd.max())]
    stats['by_year'] = result.groupby('year').size().to_dict()
    return result, stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Исходный ZIP-архив с Kaggle')
    args = parser.parse_args()
    data, summary = prepare(args.archive)
    dest = Path(__file__).resolve().parent / 'data'
    dest.mkdir(exist_ok=True)
    data.to_csv(dest / 'дома_сиэтла.csv', index=False)
    (dest / 'отчёт_о_подготовке.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
