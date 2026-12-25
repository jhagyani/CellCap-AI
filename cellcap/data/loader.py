from __future__ import annotations
import numpy as np
import pandas as pd

HOURLY_REQUIRED = ['date','hour','cell_id','dl_prb_pct','ul_prb_pct','active_users','dl_traffic_gb','dl_user_throughput_mbps']
DAILY_REQUIRED = ['date','cell_id']
NUMERIC_HOURLY = HOURLY_REQUIRED[1:2] + HOURLY_REQUIRED[3:]

class WorkbookValidationError(ValueError):
    """Raised when the workbook cannot satisfy the minimum input contract."""

def load_workbook(source):
    try:
        book = pd.ExcelFile(source, engine='openpyxl')
    except Exception as exc:
        raise WorkbookValidationError(f'Unable to open Excel workbook: {exc}') from exc
    missing_sheets = {'Hourly_KPIs','Daily_KPIs'} - set(book.sheet_names)
    if missing_sheets:
        raise WorkbookValidationError('Missing worksheet(s): ' + ', '.join(sorted(missing_sheets)))
    hourly = pd.read_excel(book, sheet_name='Hourly_KPIs')
    daily = pd.read_excel(book, sheet_name='Daily_KPIs')
    missing = [c for c in HOURLY_REQUIRED if c not in hourly.columns]
    if missing:
        raise WorkbookValidationError('Hourly_KPIs missing required columns: ' + ', '.join(missing))
    missing_daily = [c for c in DAILY_REQUIRED if c not in daily.columns]
    if missing_daily:
        raise WorkbookValidationError('Daily_KPIs missing required columns: ' + ', '.join(missing_daily))

    hourly = hourly.copy(); daily = daily.copy()
    hourly['date'] = pd.to_datetime(hourly['date'], errors='coerce').dt.normalize()
    daily['date'] = pd.to_datetime(daily['date'], errors='coerce').dt.normalize()
    for c in NUMERIC_HOURLY:
        hourly[c] = pd.to_numeric(hourly[c], errors='coerce')
    for c in ['prb_util_pct','traffic_gb','active_users']:
        if c in daily: daily[c] = pd.to_numeric(daily[c], errors='coerce')
    hourly['cell_id'] = hourly.cell_id.astype('string').str.strip()
    daily['cell_id'] = daily.cell_id.astype('string').str.strip()

    issues = {'hourly_rows_input': int(len(hourly)), 'daily_rows_input': int(len(daily))}
    invalid_keys = hourly.date.isna() | hourly.cell_id.isna() | hourly.cell_id.eq('') | hourly.hour.isna()
    issues['hourly_rows_invalid_keys'] = int(invalid_keys.sum())
    hourly = hourly.loc[~invalid_keys].copy()
    bad_hour = ~hourly.hour.between(0, 23)
    issues['hours_out_of_range'] = int(bad_hour.sum())
    hourly = hourly.loc[~bad_hour].copy()

    duplicate_mask = hourly.duplicated(['cell_id','date','hour'], keep='first')
    issues['duplicate_cell_date_hour_rows'] = int(duplicate_mask.sum())
    hourly = hourly.loc[~duplicate_mask].copy()

    # Report each KPI issue separately; reject rows with unusable core predictors.
    for c in ['dl_prb_pct','ul_prb_pct']:
        bad = hourly[c].notna() & ~hourly[c].between(0, 100)
        issues[f'{c}_outside_0_100'] = int(bad.sum())
        if c == 'dl_prb_pct':
            hourly = hourly.loc[~bad].copy()
    for c in ['active_users','dl_traffic_gb','dl_user_throughput_mbps']:
        bad = hourly[c].notna() & (hourly[c] < 0)
        issues[f'{c}_negative'] = int(bad.sum())
        if c in ['active_users','dl_traffic_gb']:
            hourly = hourly.loc[~bad].copy()
    issues['rows_missing_core_values'] = int(hourly[['dl_prb_pct','dl_traffic_gb','active_users']].isna().any(axis=1).sum())
    hourly = hourly.dropna(subset=['dl_prb_pct','dl_traffic_gb','active_users']).copy()

    coverage = hourly.groupby(['cell_id','date']).hour.nunique()
    issues['cell_days_with_incomplete_24h'] = int((coverage < 24).sum())
    issues['cell_days_with_complete_24h'] = int((coverage == 24).sum())
    issues['hourly_rows_usable'] = int(len(hourly))
    issues['cells_hourly'] = int(hourly.cell_id.nunique())
    issues['date_min'] = str(hourly.date.min().date()) if len(hourly) else 'N/A'
    issues['date_max'] = str(hourly.date.max().date()) if len(hourly) else 'N/A'
    issue_keys = ['hourly_rows_invalid_keys','hours_out_of_range','duplicate_cell_date_hour_rows',
                  'dl_prb_pct_outside_0_100','ul_prb_pct_outside_0_100',
                  'active_users_negative','dl_traffic_gb_negative','dl_user_throughput_mbps_negative',
                  'rows_missing_core_values','cell_days_with_incomplete_24h']
    issues['quality_status'] = 'Review required' if any(issues.get(k, 0) for k in issue_keys) else 'Passed'

    coverage_df = coverage.rename('hours_present').reset_index()
    coverage_df['coverage_pct'] = (coverage_df.hours_present / 24 * 100).round(1)
    coverage_df['coverage_status'] = np.where(coverage_df.hours_present.eq(24), 'Complete', 'Incomplete')
    issues['coverage_detail'] = coverage_df
    return daily, hourly, issues
